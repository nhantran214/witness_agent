"""Isolated subprocess/container wrappers for official STaRK & CypherBench baselines (R13, U7).

Design guarantees:
- Zero conflicting dependencies leaked into our core Python 3.13 virtual environment.
- `OfficialStarkRunner`: runs unmodified `snap-stanford/stark` baselines strictly sequentially
  (`prime` -> `mag` -> `amazon`) with explicit cache cleanup (`cleanup_dataset_cache`) to stay
  well below the 185 GiB disk ceiling.
- `OfficialCypherBenchRunner`: runs unmodified `megagonlabs/cypherbench` baselines targeting a
  Neo4j instance configured with `db.query.default_language=CYPHER_5` (or optional
  `megagonlabs/neo4j-with-loader:2.4` Docker container).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from witness_rag.baselines.common import BaselineRunResult
from witness_rag.contracts.clauses import DomainId, OutputMode
from witness_rag.contracts.witness import CompletionStatus

StarkDatasetName = Literal["prime", "mag", "amazon"]
STARK_SEQUENTIAL_ORDER: tuple[StarkDatasetName, ...] = ("prime", "mag", "amazon")
STARK_DISK_CEILING_GIB: float = 185.0

REQUIRED_NEO4J_QUERY_LANGUAGE: str = "CYPHER_5"
DEFAULT_CYPHERBENCH_LOADER_IMAGE: str = "megagonlabs/neo4j-with-loader:2.4"


class OfficialStarkConfig(BaseModel):
    """Configuration for executing unmodified `snap-stanford/stark` in an isolated environment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stark_repo_dir: Path
    python_executable: str = Field(min_length=1)
    baseline_name: str = Field(default="vss", min_length=1)
    cache_dir: Path
    output_dir: Path
    entrypoint_script: str = Field(default="eval.py", min_length=1)
    disk_ceiling_gib: float = Field(default=STARK_DISK_CEILING_GIB, gt=0.0)
    extra_args: tuple[str, ...] = Field(default=())


class OfficialCypherBenchConfig(BaseModel):
    """Configuration for executing unmodified `megagonlabs/cypherbench` with CYPHER_5."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cypherbench_repo_dir: Path
    python_executable: str = Field(min_length=1)
    baseline_name: str = Field(default="cypherbench_official", min_length=1)
    neo4j_bolt_uri: str = Field(default="bolt://127.0.0.1:7687", min_length=1)
    neo4j_query_language: str = Field(default=REQUIRED_NEO4J_QUERY_LANGUAGE)
    use_loader_container: bool = False
    loader_container_image: str = Field(default=DEFAULT_CYPHERBENCH_LOADER_IMAGE, min_length=1)
    output_dir: Path
    entrypoint_module: str = Field(default="cypherbench.eval", min_length=1)
    extra_args: tuple[str, ...] = Field(default=())

    @field_validator("neo4j_query_language")
    @classmethod
    def _require_cypher5(cls, value: str) -> str:
        if value != REQUIRED_NEO4J_QUERY_LANGUAGE:
            raise ValueError(
                f"OfficialCypherBenchRunner requires neo4j_query_language="
                f"'{REQUIRED_NEO4J_QUERY_LANGUAGE}', got {value!r}."
            )
        return value


def _load_records_from_path(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    parsed = json.loads(text)
    if isinstance(parsed, list):
        return [dict(item) for item in parsed if isinstance(item, Mapping)]
    if isinstance(parsed, Mapping):
        records: list[dict[str, Any]] = []
        for qid, val in parsed.items():
            if isinstance(val, Mapping):
                if "pred" in val or "ranked_ids" in val or "scores" in val:
                    rec = dict(val)
                    rec.setdefault("query_id", str(qid))
                    records.append(rec)
                else:
                    records.append({"query_id": str(qid), "scores": dict(val)})
            elif isinstance(val, list):
                records.append({"query_id": str(qid), "ranked_ids": list(val)})
        return records
    raise ValueError(f"Unsupported official prediction file format in {path}")


def _to_int_domain_id(raw: Any) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"Boolean is not a valid STaRK integer domain_id: {raw!r}")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        return int(raw.strip())
    raise ValueError(f"Cannot convert STaRK domain_id to int: {raw!r}")


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file() or path.is_symlink():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                total += fpath.stat().st_size
            except OSError:
                continue
    return total


class OfficialStarkRunner:
    """Isolated wrapper for `snap-stanford/stark` enforcing sequential cache cleanup."""

    def __init__(self, config: OfficialStarkConfig) -> None:
        self.config = config

    def build_stark_command(
        self,
        dataset: StarkDatasetName,
        *,
        output_path: Path,
        extra_args: Sequence[str] = (),
    ) -> list[str]:
        """Construct an isolated subprocess CLI command for a single STaRK graph."""
        if dataset not in STARK_SEQUENTIAL_ORDER:
            raise ValueError(
                f"Unsupported STaRK dataset {dataset!r}. Expected one of {STARK_SEQUENTIAL_ORDER}."
            )
        script_path = self.config.stark_repo_dir / self.config.entrypoint_script
        cmd: list[str] = [
            self.config.python_executable,
            str(script_path),
            "--dataset",
            dataset,
            "--model",
            self.config.baseline_name,
            "--cache_dir",
            str(self.config.cache_dir / dataset),
            "--output_path",
            str(output_path),
        ]
        cmd.extend(self.config.extra_args)
        cmd.extend(extra_args)
        return cmd

    def cleanup_dataset_cache(
        self,
        dataset: StarkDatasetName,
        *,
        cache_dir: Path | None = None,
    ) -> int:
        """Delete cached raw/intermediate files for `dataset` to stay under the 185 GiB ceiling."""
        base_dir = (cache_dir or self.config.cache_dir).resolve()
        target_dir = (base_dir / dataset).resolve()
        # Guard against directory traversal outside `cache_dir`.
        if base_dir not in target_dir.parents:
            raise ValueError(
                f"Refusing to clean path outside cache_dir: target={target_dir}, base={base_dir}"
            )
        if not target_dir.exists():
            return 0
        freed = _dir_size_bytes(target_dir)
        shutil.rmtree(target_dir)
        return freed

    def parse_stark_predictions(
        self,
        raw_source: Sequence[Mapping[str, Any]] | Path,
        *,
        dataset: StarkDatasetName,
        db_snapshot_id: str,
        baseline_name: str | None = None,
    ) -> list[BaselineRunResult]:
        """Parse official STaRK predictions into canonical `BaselineRunResult` objects."""
        records: Sequence[Mapping[str, Any]]
        if isinstance(raw_source, Path):
            records = _load_records_from_path(raw_source)
        else:
            records = raw_source

        eff_baseline = baseline_name or f"stark_official:{self.config.baseline_name}"
        results: list[BaselineRunResult] = []

        for idx, rec in enumerate(records):
            qid = str(rec.get("query_id") or rec.get("id") or rec.get("qid") or f"{dataset}_{idx}")

            ranked_ints: list[DomainId] = []
            seen: set[int] = set()

            raw_scores = rec.get("scores") or rec.get("pred_dict")
            raw_list = (
                rec.get("ranked_ids")
                or rec.get("pred_ids")
                or rec.get("pred")
                or rec.get("predictions")
            )

            if isinstance(raw_scores, Mapping):
                scored_pairs = sorted(
                    ((float(score), _to_int_domain_id(nid)) for nid, score in raw_scores.items()),
                    key=lambda pair: (-pair[0], pair[1]),
                )
                for _, nid_int in scored_pairs:
                    if nid_int not in seen:
                        seen.add(nid_int)
                        ranked_ints.append(nid_int)
            elif isinstance(raw_list, Sequence) and not isinstance(raw_list, str):
                for item in raw_list:
                    if isinstance(item, Mapping):
                        nid_int = _to_int_domain_id(item.get("node_id", item.get("id")))
                    else:
                        nid_int = _to_int_domain_id(item)
                    if nid_int not in seen:
                        seen.add(nid_int)
                        ranked_ints.append(nid_int)

            status = (
                CompletionStatus.VERIFIED_COMPLETE
                if ranked_ints
                else CompletionStatus.EMPTY_VERIFIED
            )
            results.append(
                BaselineRunResult(
                    baseline_name=eff_baseline,
                    query_id=qid,
                    db_snapshot_id=db_snapshot_id,
                    output_mode=OutputMode.RANKED_ENTITIES,
                    completion_status=status,
                    ranked_candidates=tuple(ranked_ints),
                    exact_rows=(),
                    generated_cypher=None,
                    witness_artifact=None,
                    prompt_tokens=max(0, int(rec.get("prompt_tokens", 0))),
                    completion_tokens=max(0, int(rec.get("completion_tokens", 0))),
                    thinking_tokens=max(0, int(rec.get("thinking_tokens", 0))),
                    embedding_tokens=max(0, int(rec.get("embedding_tokens", 0))),
                    db_calls=max(0, int(rec.get("db_calls", 0))),
                    steps_used=max(1, int(rec.get("steps_used", 1))),
                    n_trajectories=max(1, int(rec.get("n_trajectories", 1))),
                    llm_latency_ms=max(0.0, float(rec.get("llm_latency_ms", 0.0))),
                    db_latency_ms=max(0.0, float(rec.get("db_latency_ms", 0.0))),
                    metadata={
                        "dataset": dataset,
                        "official_runner": "snap-stanford/stark",
                        "disk_ceiling_gib": self.config.disk_ceiling_gib,
                    },
                )
            )
        return results

    def run_sequential(
        self,
        datasets: Sequence[StarkDatasetName] = STARK_SEQUENTIAL_ORDER,
        *,
        db_snapshot_ids: Mapping[str, str] | None = None,
        dry_run: bool = False,
        cleanup_after_each: bool = True,
        timeout_s: float = 3600.0,
    ) -> dict[str, list[BaselineRunResult]]:
        """Run official STaRK baselines strictly sequentially (`prime` -> `mag` -> `amazon`)."""
        # Enforce canonical sequential order whenever multiple datasets are requested.
        order_index = {name: i for i, name in enumerate(STARK_SEQUENTIAL_ORDER)}
        for ds in datasets:
            if ds not in order_index:
                raise ValueError(f"Unknown STaRK dataset {ds!r}")
        if [order_index[d] for d in datasets] != sorted(order_index[d] for d in datasets):
            raise ValueError(
                f"STaRK datasets must execute strictly sequentially in order "
                f"{STARK_SEQUENTIAL_ORDER}, got {tuple(datasets)}."
            )

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)

        outputs: dict[str, list[BaselineRunResult]] = {}
        for ds in datasets:
            out_path = self.config.output_dir / f"stark_{ds}_{self.config.baseline_name}.jsonl"
            cmd = self.build_stark_command(ds, output_path=out_path)
            snapshot_id = (db_snapshot_ids or {}).get(ds, f"stark-{ds}")
            if dry_run:
                outputs[ds] = []
            else:
                subprocess.run(
                    cmd,
                    cwd=str(self.config.stark_repo_dir),
                    check=True,
                    timeout=timeout_s,
                    capture_output=True,
                    text=True,
                )
                outputs[ds] = self.parse_stark_predictions(
                    out_path,
                    dataset=ds,
                    db_snapshot_id=snapshot_id,
                )
            if cleanup_after_each:
                self.cleanup_dataset_cache(ds)

        return outputs


class OfficialCypherBenchRunner:
    """Isolated wrapper for `megagonlabs/cypherbench` enforcing `CYPHER_5` query language."""

    def __init__(self, config: OfficialCypherBenchConfig) -> None:
        self.config = config

    def build_neo4j_container_command(
        self,
        *,
        data_dir: Path,
        bolt_port: int = 7687,
        http_port: int = 7474,
        container_name: str = "cypherbench-official-neo4j",
    ) -> list[str]:
        """Build loopback-only Docker run command for `megagonlabs/neo4j-with-loader:2.4`."""
        return [
            "docker",
            "run",
            "--rm",
            "-d",
            "--name",
            container_name,
            "-p",
            f"127.0.0.1:{http_port}:7474",
            "-p",
            f"127.0.0.1:{bolt_port}:7687",
            "-e",
            f"NEO4J_db_query_default__language={self.config.neo4j_query_language}",
            "-v",
            f"{data_dir.resolve()}:/data",
            self.config.loader_container_image,
        ]

    def build_cypherbench_env(self) -> dict[str, str]:
        """Return isolated subprocess environment variables enforcing `CYPHER_5`."""
        return {
            "NEO4J_BOLT_URI": self.config.neo4j_bolt_uri,
            "NEO4J_DB_QUERY_DEFAULT_LANGUAGE": self.config.neo4j_query_language,
            "NEO4J_db_query_default__language": self.config.neo4j_query_language,
        }

    def build_cypherbench_command(
        self,
        graph_name: str,
        *,
        output_path: Path,
        split: str = "test",
        extra_args: Sequence[str] = (),
    ) -> list[str]:
        """Build isolated subprocess CLI command targeting a `CYPHER_5` Neo4j instance."""
        if not graph_name.strip():
            raise ValueError("graph_name must not be empty")
        cmd: list[str] = [
            self.config.python_executable,
            "-m",
            self.config.entrypoint_module,
            "--graph",
            graph_name,
            "--split",
            split,
            "--bolt-uri",
            self.config.neo4j_bolt_uri,
            "--db-query-default-language",
            self.config.neo4j_query_language,
            "--output-path",
            str(output_path),
        ]
        if self.config.use_loader_container:
            cmd.extend(["--loader-image", self.config.loader_container_image])
        cmd.extend(self.config.extra_args)
        cmd.extend(extra_args)
        return cmd

    def parse_cypherbench_predictions(
        self,
        raw_source: Sequence[Mapping[str, Any]] | Path,
        *,
        graph_name: str,
        db_snapshot_id: str,
        baseline_name: str | None = None,
    ) -> list[BaselineRunResult]:
        """Parse official CypherBench JSONL predictions into canonical `BaselineRunResult`s."""
        records: Sequence[Mapping[str, Any]]
        if isinstance(raw_source, Path):
            records = _load_records_from_path(raw_source)
        else:
            records = raw_source

        eff_baseline = baseline_name or f"cypherbench_official:{self.config.baseline_name}"
        results: list[BaselineRunResult] = []

        for idx, rec in enumerate(records):
            qid = str(
                rec.get("qid") or rec.get("query_id") or rec.get("id") or f"{graph_name}_{idx}"
            )
            raw_cypher = (
                rec.get("pred_cypher") or rec.get("generated_cypher") or rec.get("cypher")
            )
            gen_cypher = (
                str(raw_cypher).strip()
                if isinstance(raw_cypher, str) and raw_cypher.strip()
                else None
            )

            raw_rows = (
                rec.get("pred_rows")
                if rec.get("pred_rows") is not None
                else (
                    rec.get("exact_rows")
                    if rec.get("exact_rows") is not None
                    else rec.get("execution_result")
                )
            )
            rows: tuple[dict[str, Any], ...] = ()
            if isinstance(raw_rows, list) and all(isinstance(r, Mapping) for r in raw_rows):
                rows = tuple(dict(r) for r in raw_rows)

            error_msg = str(rec.get("error") or "").strip()
            if error_msg:
                if "timeout" in error_msg.lower():
                    status = CompletionStatus.TIMEOUT_FALLBACK
                else:
                    status = CompletionStatus.EMPTY_FAILED
            elif gen_cypher is None and not rows:
                status = CompletionStatus.EMPTY_FAILED
            elif rows:
                status = CompletionStatus.VERIFIED_COMPLETE
            else:
                status = CompletionStatus.EMPTY_VERIFIED

            results.append(
                BaselineRunResult(
                    baseline_name=eff_baseline,
                    query_id=qid,
                    db_snapshot_id=db_snapshot_id,
                    output_mode=OutputMode.EXACT_TABLE,
                    completion_status=status,
                    ranked_candidates=(),
                    exact_rows=rows,
                    generated_cypher=gen_cypher,
                    witness_artifact=None,
                    prompt_tokens=max(0, int(rec.get("prompt_tokens", 0))),
                    completion_tokens=max(0, int(rec.get("completion_tokens", 0))),
                    thinking_tokens=max(0, int(rec.get("thinking_tokens", 0))),
                    embedding_tokens=max(0, int(rec.get("embedding_tokens", 0))),
                    db_calls=max(0, int(rec.get("db_calls", 1 if gen_cypher else 0))),
                    steps_used=max(1, int(rec.get("steps_used", 1))),
                    n_trajectories=max(1, int(rec.get("n_trajectories", 1))),
                    llm_latency_ms=max(0.0, float(rec.get("llm_latency_ms", 0.0))),
                    db_latency_ms=max(0.0, float(rec.get("db_latency_ms", 0.0))),
                    metadata={
                        "graph_name": graph_name,
                        "neo4j_query_language": self.config.neo4j_query_language,
                        "official_runner": "megagonlabs/cypherbench",
                        "error": error_msg or None,
                    },
                )
            )
        return results

    def run_graph(
        self,
        graph_name: str,
        *,
        db_snapshot_id: str,
        split: str = "test",
        dry_run: bool = False,
        timeout_s: float = 3600.0,
    ) -> list[BaselineRunResult]:
        """Run official CypherBench baseline for a single graph in an isolated subprocess."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.config.output_dir / f"cypherbench_{graph_name}_{split}.jsonl"
        cmd = self.build_cypherbench_command(graph_name, output_path=out_path, split=split)
        if dry_run:
            return []

        env = dict(os.environ)
        env.update(self.build_cypherbench_env())
        subprocess.run(
            cmd,
            cwd=str(self.config.cypherbench_repo_dir),
            env=env,
            check=True,
            timeout=timeout_s,
            capture_output=True,
            text=True,
        )
        return self.parse_cypherbench_predictions(
            out_path,
            graph_name=graph_name,
            db_snapshot_id=db_snapshot_id,
        )
