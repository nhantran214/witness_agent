"""Lifecycle manager for a local, loopback-only vLLM OpenAI-compatible server (KTD6, R14).

vLLM runs from its own isolated virtualenv (`.venv-vllm`) because it pins a torch build
that conflicts with the project environment. The API key is passed through the
`VLLM_API_KEY` environment variable, never on the command line.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path
from types import TracebackType
from typing import IO
from urllib.parse import urlparse

import httpx

from witness_rag.contracts.sanitizer import sanitize_text
from witness_rag.llm.adapter import ModelProfile


class VllmServerError(RuntimeError):
    """Raised when the local vLLM server fails to start or violates its security contract."""


class VllmServer:
    """Start/stop `vllm serve` for a `local_vllm` profile and wait until it is ready."""

    def __init__(
        self,
        profile: ModelProfile,
        *,
        vllm_bin: Path,
        log_path: Path,
        startup_timeout_s: float = 900.0,
        stop_timeout_s: float = 60.0,
    ) -> None:
        if profile.tier != "local_vllm":
            raise ValueError(f"Profile {profile.profile_name!r} is not a local vLLM profile")
        self.profile = profile
        # Absolute: vLLM JIT builds run in other working directories (PATH must not be relative).
        self.vllm_bin = vllm_bin.absolute()
        self.log_path = log_path
        self.startup_timeout_s = startup_timeout_s
        self.stop_timeout_s = stop_timeout_s
        self._proc: subprocess.Popen[bytes] | None = None
        self._log: IO[bytes] | None = None
        self._check_port_consistency()

    def _check_port_consistency(self) -> None:
        args = list(self.profile.vllm_launch_args)
        port = urlparse(self.profile.base_url).port
        if "--port" in args and port is not None and int(args[args.index("--port") + 1]) != port:
            raise ValueError(
                f"{self.profile.profile_name}: --port does not match "
                f"base_url {self.profile.base_url}"
            )

    def build_env(self) -> dict[str, str]:
        key = os.environ.get(self.profile.api_key_env)
        if not key:
            raise RuntimeError(
                f"Environment variable {self.profile.api_key_env} must hold the vLLM API key"
            )
        env = dict(os.environ)
        env["VLLM_API_KEY"] = key
        # vLLM shells out to tools installed in its own venv (e.g. ninja for FlashInfer JIT).
        env["PATH"] = os.pathsep.join([str(self.vllm_bin.parent), env.get("PATH", "")])
        return env

    def build_command(self) -> list[str]:
        return [str(self.vllm_bin), "serve", self.profile.model_id, *self.profile.vllm_launch_args]

    def _log_tail(self, n: int = 40) -> str:
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return sanitize_text("\n".join(lines[-n:]))

    def start(self) -> None:
        env = self.build_env()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("ab")
        self._proc = subprocess.Popen(
            self.build_command(),
            env=env,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group so stop() reaches worker processes
        )
        try:
            self._wait_ready(env["VLLM_API_KEY"])
        except BaseException:
            self.stop()
            raise

    def _wait_ready(self, api_key: str) -> None:
        models_url = self.profile.base_url.rstrip("/") + "/models"
        deadline = time.monotonic() + self.startup_timeout_s
        with httpx.Client(timeout=5.0) as http:
            while time.monotonic() < deadline:
                assert self._proc is not None
                if self._proc.poll() is not None:
                    raise VllmServerError(
                        f"vLLM exited with code {self._proc.returncode}:\n{self._log_tail()}"
                    )
                try:
                    resp = http.get(models_url, headers={"Authorization": f"Bearer {api_key}"})
                except httpx.TransportError:
                    time.sleep(2.0)
                    continue
                if resp.status_code == 200:
                    served = {m.get("id") for m in resp.json().get("data", [])}
                    if self.profile.model_id not in served:
                        raise VllmServerError(f"vLLM serves {served}, not {self.profile.model_id}")
                    if http.get(models_url).status_code != 401:
                        raise VllmServerError("vLLM accepted an unauthenticated request")
                    return
                time.sleep(2.0)
        raise VllmServerError(
            f"vLLM not ready after {self.startup_timeout_s:.0f}s:\n{self._log_tail()}"
        )

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=self.stop_timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=30)
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self) -> VllmServer:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()
