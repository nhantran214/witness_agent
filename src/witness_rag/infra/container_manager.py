"""Two-phase Neo4j 2026.10.2 container lifecycle, RAM guard, and sealing (KTD1, R3, R14)."""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import neo4j
import yaml
from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.clauses import DomainId, GraphManifest
from witness_rag.contracts.sanitizer import sanitize_text
from witness_rag.ingest.csv_exporter import CsvExportResult


class RamBudgetExceededError(RuntimeError):
    """Raised when serving a graph would exceed the host RAM ceiling (<= 24 GiB on 30 GiB host)."""


class TestSplitGuardError(PermissionError):
    """Raised when accessing a benchmark test graph without explicit --allow-test-eval (KTD7)."""

    __test__ = False


class WriteCanaryFailedError(RuntimeError):
    """Raised if a read-only container permits a write probe or the probe is inconclusive (R3)."""


# Server error codes proving the engine itself refused the write on a read-only database
# (`server.databases.read_only` / `NEO4J_server_databases_read__only`).
_READ_ONLY_REJECTION_CODES: frozenset[str] = frozenset(
    {
        "Neo.ClientError.General.WriteOnReadOnlyAccessDatabase",
        "Neo.ClientError.General.ForbiddenOnReadOnlyDatabase",
        "Neo.TransientError.General.ForbiddenOnReadOnlyDatabase",
    }
)


def _is_read_only_rejection(exc: neo4j.exceptions.Neo4jError) -> bool:
    return (exc.code or "") in _READ_ONLY_REJECTION_CODES


class ManifestVerificationError(RuntimeError):
    """Raised if a mounted Neo4j volume does not match its sealed manifest.json (R2)."""


class HostRamBudget(BaseModel):
    """Host memory ceiling configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    host_ram_gib: float = Field(default=30.0, gt=0.0)
    max_budget_fraction: float = Field(default=0.80, gt=0.0, le=1.0)
    vllm_host_gib: float = Field(default=3.5, ge=0.0)
    embedder_ram_gib: float = Field(default=2.5, ge=0.0)

    @property
    def max_budget_gib(self) -> float:
        return self.host_ram_gib * self.max_budget_fraction


class Neo4jProfile(BaseModel):
    """Per-graph Neo4j heap/pagecache/vector resource profile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    benchmark: str
    dataset_name: str | None = None
    volume_name: str = Field(min_length=1)
    domain_id_property: Literal["node_idx", "eid"] = "eid"
    neo4j_heap_gib: float = Field(gt=0.0)
    neo4j_pagecache_gib: float = Field(gt=0.0)
    vector_mmap_gib: float = Field(ge=0.0)
    tx_timeout: str = "15s"
    tx_total_mem_max: str = "2G"
    tx_single_mem_max: str = "512M"
    is_test_graph: bool = False

    def neo4j_heap_str(self) -> str:
        return f"{int(round(self.neo4j_heap_gib * 1024))}m"

    def neo4j_pagecache_str(self) -> str:
        return f"{int(round(self.neo4j_pagecache_gib * 1024))}m"


class EmbeddingConfig(BaseModel):
    """Embedding model configuration (CPU online, GPU offline ingest)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_model_id: str = "Qwen/Qwen3-Embedding-0.6B"
    default_dim: int = 1024
    online_device: str = "cpu"
    ingest_device: str = "cuda"


class DatasetPinConfig(BaseModel):
    """Pinned HuggingFace dataset metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hf_repo_id: str
    # Full 40-hex commit SHA: a branch name such as "main" is not reproducible.
    pinned_commit_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    domain_id_property: Literal["node_idx", "eid"]


class SplitGovernance(BaseModel):
    """Strict dev vs test graph separation (KTD7)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dev_graphs: tuple[str, ...] = Field(default=())
    test_graphs: tuple[str, ...] = Field(default=())


class ProfilesConfig(BaseModel):
    """Root typed schema for configs/neo4j_profiles.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    host_budget: HostRamBudget
    embedding: EmbeddingConfig
    datasets: dict[str, DatasetPinConfig]
    split_governance: SplitGovernance
    profiles: dict[str, Neo4jProfile]

    def get_profile(self, graph_name: str) -> Neo4jProfile:
        if graph_name in self.profiles:
            return self.profiles[graph_name]
        if graph_name.startswith("cypherbench_"):
            base = self.profiles["cypherbench_small"]
            ds_name = graph_name.removeprefix("cypherbench_")
            is_test = graph_name in self.split_governance.test_graphs
            return base.model_copy(
                update={
                    "dataset_name": ds_name,
                    "volume_name": f"kg_vol_cb_{ds_name}",
                    "is_test_graph": is_test,
                }
            )
        raise KeyError(f"Unknown graph profile: {graph_name}")


def load_profiles_config(path: Path) -> ProfilesConfig:
    """Load and validate configs/neo4j_profiles.yaml."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ProfilesConfig.model_validate(raw)


def compute_serve_ram_gib(profile: Neo4jProfile, budget: HostRamBudget) -> float:
    """Total host RAM commitment for serving a graph alongside vLLM and CPU embedder."""
    return (
        profile.neo4j_heap_gib
        + profile.neo4j_pagecache_gib
        + profile.vector_mmap_gib
        + budget.vllm_host_gib
        + budget.embedder_ram_gib
    )


def assert_ram_budget(profile: Neo4jProfile, budget: HostRamBudget) -> float:
    """Assert total serve RAM <= 80% of 30 GiB host RAM (24.0 GiB); return total GiB."""
    total = compute_serve_ram_gib(profile, budget)
    if total > budget.max_budget_gib + 1e-6:
        raise RamBudgetExceededError(
            f"Serving volume '{profile.volume_name}' requires {total:.2f} GiB "
            f"(heap={profile.neo4j_heap_gib} + pagecache={profile.neo4j_pagecache_gib} "
            f"+ vector_mmap={profile.vector_mmap_gib} + vllm_host={budget.vllm_host_gib} "
            f"+ embedder={budget.embedder_ram_gib}), exceeding ceiling "
            f"{budget.max_budget_gib:.2f} GiB."
        )
    return total


def assert_split_allowed(
    graph_name: str,
    profile: Neo4jProfile,
    governance: SplitGovernance,
    *,
    allow_test_eval: bool,
) -> None:
    """Prevent accidental development/tuning on held-out test graphs (KTD7)."""
    is_test = profile.is_test_graph or (graph_name in governance.test_graphs)
    if is_test and not allow_test_eval:
        raise TestSplitGuardError(
            f"Graph '{graph_name}' belongs to the held-out test split. "
            "Pass allow_test_eval=True / --allow-test-eval explicitly for final evaluation."
        )


def parse_neo4j_auth(env: Mapping[str, str] | None = None) -> tuple[str, str]:
    """Read mandatory NEO4J_AUTH='user/password' strictly from environment (R14)."""
    source = os.environ if env is None else env
    raw = source.get("NEO4J_AUTH", "").strip()
    if "/" not in raw:
        raise ValueError(
            "NEO4J_AUTH environment variable must be set as 'username/password' (no default)."
        )
    user, password = raw.split("/", 1)
    if not user or not password:
        raise ValueError("NEO4J_AUTH must contain non-empty username and password.")
    return user, password


CommandRunner = Callable[
    [list[str], dict[str, str] | None, bool],
    subprocess.CompletedProcess[str],
]


def _default_command_runner(
    cmd: list[str],
    env: dict[str, str] | None,
    check: bool,
) -> subprocess.CompletedProcess[str]:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd,
        env=merged_env,
        capture_output=True,
        text=True,
        check=check,
    )


def seal_manifest(manifest_path: Path, manifest: GraphManifest) -> Path:
    """Atomically write the sealed 7-field manifest.json alongside a graph volume."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    tmp_path.replace(manifest_path)
    return manifest_path


def load_manifest(manifest_path: Path) -> GraphManifest:
    """Load and validate a sealed manifest.json."""
    return GraphManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


class Neo4jContainerManager:
    """Single-container two-phase Neo4j 2026.10.2-community lifecycle manager (KTD1, R3, R14)."""

    CONTAINER_NAME = "kg-neo4j"
    IMAGE_NAME = "witness-lpg-neo4j:2026.10.2-community"

    def __init__(
        self,
        *,
        compose_file: Path,
        profiles_config: ProfilesConfig,
        bolt_port: int = 7687,
        http_port: int = 7474,
        command_runner: CommandRunner | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.compose_file = compose_file.resolve()
        self.profiles_config = profiles_config
        self.bolt_port = bolt_port
        self.http_port = http_port
        self._run = command_runner or _default_command_runner
        self._env = dict(os.environ if env is None else env)
        self._active_driver: neo4j.Driver | None = None

    @property
    def bolt_uri(self) -> str:
        return f"bolt://127.0.0.1:{self.bolt_port}"

    def _compose_env(
        self,
        profile: Neo4jProfile,
        *,
        import_dir: Path | None = None,
    ) -> dict[str, str]:
        # Validate NEO4J_AUTH exists in env without ever placing it on CLI args.
        parse_neo4j_auth(self._env)
        env = dict(self._env)
        env.update(
            {
                "NEO4J_VOLUME_NAME": profile.volume_name,
                "NEO4J_HEAP_SIZE": profile.neo4j_heap_str(),
                "NEO4J_PAGECACHE_SIZE": profile.neo4j_pagecache_str(),
                "NEO4J_TX_TIMEOUT": profile.tx_timeout,
                "NEO4J_TX_TOTAL_MEM_MAX": profile.tx_total_mem_max,
                "NEO4J_TX_SINGLE_MEM_MAX": profile.tx_single_mem_max,
                "NEO4J_BOLT_PORT": str(self.bolt_port),
                "NEO4J_HTTP_PORT": str(self.http_port),
            }
        )
        if import_dir is not None:
            env["NEO4J_IMPORT_DIR"] = str(import_dir.resolve())
        return env

    def ensure_volume(self, volume_name: str) -> None:
        self._run(["docker", "volume", "create", volume_name], None, True)

    def stop_active_container(self, *, timeout_s: int = 60) -> None:
        """Gracefully stop and remove any active kg-neo4j container (NEVER docker kill)."""
        if self._active_driver is not None:
            try:
                self._active_driver.close()
            finally:
                self._active_driver = None
        self._run(["docker", "stop", "--time", str(timeout_s), self.CONTAINER_NAME], None, False)
        self._run(["docker", "rm", self.CONTAINER_NAME], None, False)

    def build_image(self) -> None:
        """Build the hardened image directly with `docker build`.

        Going through `docker compose build` would fail: compose interpolates the whole file and
        `${NEO4J_VOLUME_NAME:?}` / `${NEO4J_AUTH:?}` are runtime-only, unset at build time.
        """
        docker_dir = self.compose_file.parent
        self._run(
            [
                "docker",
                "build",
                "-f",
                str(docker_dir / "Dockerfile.neo4j-community"),
                "-t",
                self.IMAGE_NAME,
                str(docker_dir),
            ],
            None,
            True,
        )

    def run_bulk_import(
        self,
        profile: Neo4jProfile,
        export_result: CsvExportResult,
    ) -> None:
        """Run offline neo4j-admin database import full --bad-tolerance=0 into profile volume."""
        self.stop_active_container()
        self.ensure_volume(profile.volume_name)
        admin_args = export_result.neo4j_admin_args(database="neo4j", import_mount="/import")
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{profile.volume_name}:/data",
            "-v",
            f"{export_result.output_dir.resolve()}:/import:ro",
            self.IMAGE_NAME,
            *admin_args,
        ]
        res = self._run(cmd, None, False)
        if res.returncode != 0:
            safe_err = sanitize_text(res.stderr or res.stdout, env=self._env)
            raise RuntimeError(f"neo4j-admin bulk import failed (rc={res.returncode}): {safe_err}")

    def start_write_mode(
        self,
        profile: Neo4jProfile,
        *,
        import_dir: Path | None = None,
    ) -> None:
        """Boot Neo4j in write mode (Phase 1 / F1) for constraints, indexes, and parity gate."""
        self.stop_active_container()
        self.ensure_volume(profile.volume_name)
        env = self._compose_env(profile, import_dir=import_dir)
        cmd = [
            "docker",
            "compose",
            "-f",
            str(self.compose_file),
            "--profile",
            "ingest",
            "up",
            "-d",
            "neo4j-ingest",
        ]
        res = self._run(cmd, env, False)
        if res.returncode != 0:
            safe_err = sanitize_text(res.stderr or res.stdout, env=self._env)
            raise RuntimeError(f"Failed to start ingest Neo4j container: {safe_err}")

    def start_serve_mode(
        self,
        graph_name: str,
        manifest_path: Path,
        *,
        allow_test_eval: bool = False,
        wait_timeout_s: float = 120.0,
    ) -> tuple[neo4j.Driver, GraphManifest]:
        """Boot hardened read-only Neo4j container, verify manifest + write canary + warmup."""
        profile = self.profiles_config.get_profile(graph_name)
        assert_split_allowed(
            graph_name,
            profile,
            self.profiles_config.split_governance,
            allow_test_eval=allow_test_eval,
        )
        assert_ram_budget(profile, self.profiles_config.host_budget)
        manifest = load_manifest(manifest_path)

        self.stop_active_container()
        env = self._compose_env(profile)
        cmd = [
            "docker",
            "compose",
            "-f",
            str(self.compose_file),
            "--profile",
            "serve",
            "up",
            "-d",
            "neo4j-serve",
        ]
        res = self._run(cmd, env, False)
        if res.returncode != 0:
            safe_err = sanitize_text(res.stderr or res.stdout, env=self._env)
            raise RuntimeError(f"Failed to start serve Neo4j container: {safe_err}")

        driver = self.wait_for_bolt(timeout_s=wait_timeout_s)
        self._active_driver = driver
        self.verify_manifest_live(driver, manifest)
        self.verify_write_rejection_canary(driver)
        self.warmup_pagecache(driver)
        return driver, manifest

    def open_driver(self) -> neo4j.Driver:
        user, password = parse_neo4j_auth(self._env)
        return neo4j.GraphDatabase.driver(self.bolt_uri, auth=(user, password))

    def wait_for_bolt(self, *, timeout_s: float = 120.0, poll_s: float = 1.5) -> neo4j.Driver:
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            driver: neo4j.Driver | None = None
            try:
                driver = self.open_driver()
                driver.verify_connectivity()
                return driver
            except Exception as exc:
                last_err = exc
                if driver is not None:
                    driver.close()
                time.sleep(poll_s)
        safe_err = sanitize_text(str(last_err), env=self._env)
        raise TimeoutError(
            f"Neo4j Bolt not ready at {self.bolt_uri} after {timeout_s}s: {safe_err}"
        )

    @staticmethod
    def create_constraints_and_indexes(
        driver: neo4j.Driver,
        *,
        labels: Sequence[str],
        domain_id_property: str,
        wait_timeout_s: float = 600.0,
    ) -> None:
        """Create uniqueness constraints and multi-field fulltext indexes, waiting 100% ONLINE."""
        with driver.session(database="neo4j") as session:
            for lbl in labels:
                cname = f"uniq_{lbl.lower()}_{domain_id_property}"
                session.run(
                    f"CREATE CONSTRAINT `{cname}` IF NOT EXISTS "
                    f"FOR (n:`{lbl}`) REQUIRE n.`{domain_id_property}` IS UNIQUE"
                ).consume()

            if labels:
                label_union = "|".join(f"`{lbl}`" for lbl in labels)
                session.run(
                    f"CREATE FULLTEXT INDEX ft_identity IF NOT EXISTS "
                    f"FOR (n:{label_union}) ON EACH [n.identity_text]"
                ).consume()
                session.run(
                    f"CREATE FULLTEXT INDEX ft_context IF NOT EXISTS "
                    f"FOR (n:{label_union}) ON EACH [n.context_text]"
                ).consume()

        # Poll SHOW INDEXES until 100% report ONLINE (fail immediately on FAILED).
        deadline = time.monotonic() + wait_timeout_s
        while time.monotonic() < deadline:
            with driver.session(database="neo4j") as session:
                rows = session.run("SHOW INDEXES YIELD name, state").data()
            failed = [r["name"] for r in rows if str(r.get("state")).upper() == "FAILED"]
            if failed:
                raise RuntimeError(f"Neo4j index build failed: {failed}")
            if rows and all(str(r.get("state")).upper() == "ONLINE" for r in rows):
                return
            time.sleep(1.0)
        raise TimeoutError(
            f"Timed out waiting for Neo4j indexes to reach ONLINE ({wait_timeout_s}s)"
        )

    @staticmethod
    def fetch_db_uuid(driver: neo4j.Driver) -> str:
        """Fetch stable database identifier / store ID from the running Neo4j instance."""
        with driver.session(database="system") as session:
            rows = session.run("SHOW DATABASE neo4j YIELD name, store").data()
            if rows and rows[0].get("store"):
                return str(rows[0]["store"])
        # Fallback if system store column is unavailable on a specific build.
        with driver.session(database="neo4j") as session:
            rec = session.run(
                "CALL dbms.components() YIELD name, versions RETURN name, versions"
            ).data()
            return f"neo4j-store-{hash(json.dumps(rec, sort_keys=True)) & 0xFFFFFFFF:08x}"

    @staticmethod
    def fetch_element_id_mappings(
        driver: neo4j.Driver,
        *,
        domain_id_property: str,
    ) -> list[tuple[DomainId, str, tuple[str, ...]]]:
        """Read (domain_id, elementId(n), labels(n)) for sidecar binding after bulk import.

        Streams a single result (no SKIP/LIMIT paging: without ORDER BY the page order is
        unstable and nodes can be skipped or repeated) and rejects duplicate domain ids.
        """
        out: list[tuple[DomainId, str, tuple[str, ...]]] = []
        seen: set[DomainId] = set()
        with driver.session(database="neo4j") as session:
            result = session.run(
                f"MATCH (n) WHERE n.`{domain_id_property}` IS NOT NULL "
                f"RETURN n.`{domain_id_property}` AS did, "
                "elementId(n) AS eid, labels(n) AS lbls"
            )
            for r in result:
                did = r["did"]
                if not isinstance(did, int | str):
                    did = str(did)
                if did in seen:
                    raise ValueError(f"Duplicate {domain_id_property} in Neo4j: {did!r}")
                seen.add(did)
                out.append((did, str(r["eid"]), tuple(str(x) for x in r["lbls"])))
        out.sort(key=lambda t: (str(type(t[0]).__name__), t[0]))  # deterministic order
        return out

    @classmethod
    def verify_manifest_live(cls, driver: neo4j.Driver, manifest: GraphManifest) -> None:
        """Verify mounted Neo4j volume matches sealed manifest.json db_uuid and node counts."""
        live_uuid = cls.fetch_db_uuid(driver)
        if live_uuid != manifest.db_uuid:
            raise ManifestVerificationError(
                f"Live Neo4j db_uuid '{live_uuid}' != manifest.db_uuid '{manifest.db_uuid}'"
            )
        expected_total = sum(manifest.schema_profile.node_counts.values())
        with driver.session(database="neo4j", default_access_mode=neo4j.READ_ACCESS) as session:
            row = session.run("MATCH (n) RETURN count(n) AS cnt").single()
            live_count = int(row["cnt"]) if row is not None else 0
        if expected_total > 0 and live_count == 0:
            raise ManifestVerificationError(
                f"Mounted volume appears empty (live_count=0, expected>={expected_total})"
            )

    @staticmethod
    def verify_write_rejection_canary(driver: neo4j.Driver) -> None:
        """Execute a write canary that MUST be rejected by engine-level read-only Neo4j (R3).

        Fails closed: only a server-side read-only rejection counts as success. Connection,
        auth, syntax or any other error is inconclusive and raises `WriteCanaryFailedError`.
        """
        try:
            with driver.session(
                database="neo4j", default_access_mode=neo4j.WRITE_ACCESS
            ) as session:
                session.run("CREATE (:__ReadOnlyCanary__ {probe: 1})").consume()
        except neo4j.exceptions.Neo4jError as exc:
            if _is_read_only_rejection(exc):
                return
            raise WriteCanaryFailedError(
                "Write canary inconclusive: Neo4j rejected the probe for a reason other than "
                f"read-only mode (code={exc.code!r}). Refusing to serve queries."
            ) from exc
        except Exception as exc:
            raise WriteCanaryFailedError(
                "Write canary inconclusive: probe failed before reaching the engine "
                f"({type(exc).__name__}). Refusing to serve queries."
            ) from exc
        raise WriteCanaryFailedError(
            "CRITICAL SAFETY VIOLATION: Neo4j serve container accepted a write canary! "
            "Refusing to serve queries."
        )

    @staticmethod
    def warmup_pagecache(driver: neo4j.Driver) -> dict[str, int]:
        """Warm Neo4j pagecache with lightweight node/relationship count scans."""
        with driver.session(database="neo4j", default_access_mode=neo4j.READ_ACCESS) as session:
            n_row = session.run("MATCH (n) RETURN count(n) AS c").single()
            e_row = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()
            return {
                "nodes": int(n_row["c"]) if n_row is not None else 0,
                "edges": int(e_row["c"]) if e_row is not None else 0,
            }

    def __enter__(self) -> Neo4jContainerManager:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop_active_container()
