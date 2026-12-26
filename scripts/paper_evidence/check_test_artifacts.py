"""Run all three checker levels on every artifact of the stored test runs (no LLM, no GPU).

Boots each read-only graph in turn. An artifact whose check hits a database limit is reported as
undecided, never as passed.

Usage: PYTHONPATH=src python scripts/paper_evidence/check_test_artifacts.py OUT.jsonl RUN [RUN ...]
(RUN: a directory under artifacts/runs, e.g. sub_main_stark_q14 sub_main_cb_q14)
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import neo4j

sys.path.insert(0, "scripts")
from check_artifact import _json_like, check_line  # noqa: E402

from witness_rag.infra.container_manager import (  # noqa: E402
    Neo4jContainerManager,
    load_profiles_config,
)


def artifacts(run: str) -> dict[str, list[dict[str, Any]]]:
    """Graph profile -> artifacts that carry evidence."""
    where = {o["query_id"]: o["split"].removesuffix("_test")
             for o in map(json.loads, (Path("artifacts/runs") / run / "outcomes.jsonl").open())}
    by: dict[str, list[dict[str, Any]]] = {}
    for line in (Path("artifacts/runs") / run / "traces.jsonl").open():
        t = json.loads(line)
        a, qid = t["final_artifact"], t["request"]["query_id"]
        if qid in where and (a.get("answer_proof") or a.get("answer_cover")):
            keep = {k: a.get(k) for k in ("evidence_level", "answer_proof", "answer_cover",
                                          "ranked_candidates", "clause_proofs", "completion_status")}
            by.setdefault(where[qid], []).append({"query_id": qid, "final_artifact": keep})
    return by


def main() -> None:
    out = Path(sys.argv[1])
    profiles = load_profiles_config(Path("configs/neo4j_profiles.yaml"))
    total: Counter[tuple[str, str, str]] = Counter()
    with out.open("w") as sink:
        for run in sys.argv[2:]:
            for graph, records in artifacts(run).items():
                with Neo4jContainerManager(compose_file=Path("docker/docker-compose.neo4j.yaml"),
                                           profiles_config=profiles) as manager:
                    driver, _ = manager.start_serve_mode(
                        graph, Path("artifacts") / graph / "manifest.json", allow_test_eval=True)

                    def fetch(cypher: str, params: dict[str, Any],
                              driver: neo4j.Driver = driver) -> Sequence[Mapping[str, Any]]:
                        with driver.session(default_access_mode=neo4j.READ_ACCESS) as session:
                            tx = session.begin_transaction(timeout=30)
                            try:
                                return [_json_like(r.data()) for r in tx.run(cypher, params)]
                            finally:
                                tx.close()

                    def check(record: dict[str, Any]) -> dict[str, Any]:
                        level = record["final_artifact"]["evidence_level"]
                        try:
                            _, bad, _ = check_line(record, fetch)
                            result = "fail" if bad else "pass"
                        except neo4j.exceptions.Neo4jError as exc:
                            bad, result = [str(exc.code)], "undecided"
                        return {"run": run, "graph": graph, "query_id": record["query_id"], "level": level,
                                "status": record["final_artifact"]["completion_status"],
                                "result": result, "why": [b[:300] for b in bad[:3]]}

                    with ThreadPoolExecutor(3) as pool:
                        for row in pool.map(check, records):
                            sink.write(json.dumps(row) + "\n")
                            total[run, row["level"], row["result"]] += 1
                sink.flush()
                print(graph, len(records), dict(total), flush=True)


if __name__ == "__main__":
    main()
