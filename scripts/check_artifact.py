"""Check the evidence of stored answers, without the code or the LLM that produced them.

    python scripts/check_artifact.py traces.jsonl [--query-id ID] [--bolt bolt://host:7687]

Every line of the file is a retrieval trace or a witness artifact. Without --bolt only level 1
runs (each row follows from the recorded nodes and edges). With --bolt it also checks that those
are in the graph (level 2) and that counts, top-k and absence hold there (level 3); the login is
read from NEO4J_AUTH ("user/password"). Exit code 1 if any artifact fails a check.

This shows that the answer follows from the query that ran (tables), or is connected to what the
question names (rankings). It does not show that the question was understood correctly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from witness_rag.contracts.proof import AnswerCover, AnswerProof
from witness_rag.witness.checker import (
    Fetch,
    check_answer,
    check_certificates,
    check_cover,
    check_in_graph,
    check_proof,
    removable_edges,
    restated_cypher,
)


def _json_like(value: Any) -> Any:
    """Driver values as they are stored in artifacts (dates as ISO text)."""
    if isinstance(value, Mapping):
        return {k: _json_like(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_like(v) for v in value]
    return value.iso_format() if hasattr(value, "iso_format") else value


def _graph(uri: str) -> Fetch:
    import neo4j

    user, _, password = os.environ["NEO4J_AUTH"].partition("/")
    driver = neo4j.GraphDatabase.driver(uri, auth=(user, password))

    def fetch(cypher: str, params: dict[str, Any]) -> Sequence[Mapping[str, Any]]:
        with driver.session(default_access_mode=neo4j.READ_ACCESS) as session:
            return [_json_like(r.data()) for r in session.run(cypher, params)]

    return fetch


def check_line(record: dict[str, Any], fetch: Fetch | None) -> tuple[str, list[str], list[str]]:
    """(evidence level, failures, notes) of one stored artifact."""
    artifact = record.get("final_artifact", record)
    level = str(artifact.get("evidence_level"))
    if artifact.get("answer_cover"):
        cover = AnswerCover.model_validate(artifact["answer_cover"])
        bad = [f"level 1: {e}" for e in check_cover(cover)]
        ranked = artifact.get("ranked_candidates") or []
        if not ranked or ranked[0]["element_id"] != cover.answer:
            bad.append("level 1: the cover is not about the first answer")
        if fetch is not None:
            bad += [f"level 2: {e}" for e in check_in_graph(cover, fetch)]
        notes = [f"{c.clause_id}: {c.status}" for c in cover.clauses]
        if extra := removable_edges(cover):
            notes.append(f"not needed for any clause: {', '.join(extra)}")
        return level, bad, notes
    if not artifact.get("answer_proof"):
        return level, [], ["no checkable evidence is recorded"]
    proof = AnswerProof.model_validate(artifact["answer_proof"])
    report = check_proof(proof)
    rows = ((artifact.get("clause_proofs") or {}).get("aggregate_results") or {}).get("rows") or []
    bad = [f"level 1: {e}" for e in (*report.errors, *check_answer(proof, rows))]
    notes = [f"query: {restated_cypher(proof.query)[0]}",
             f"{len(report.proven_rows)} of {report.rows} rows proven"]
    notes += [f"not covered: {g}" for g in report.gaps]
    if report.cut:
        notes.append("the query has a LIMIT without an order: it may have more rows")
    if fetch is not None:
        bad += [f"level 2: {e}" for e in check_in_graph(proof, fetch)]
        bad += [f"level 3: {e}" for e in check_certificates(proof, fetch)]
    elif report.obligations:
        notes.append(f"needs the graph: {', '.join(report.obligations)}")
    return level, bad, notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file")
    parser.add_argument("--query-id")
    parser.add_argument("--bolt")
    args = parser.parse_args()
    fetch = _graph(args.bolt) if args.bolt else None
    levels: Counter[str] = Counter()
    failed = 0
    with open(args.file, encoding="utf-8") as lines:
        for line in lines:
            record = json.loads(line)
            qid = (record.get("request") or {}).get("query_id") or record.get("trace_id")
            if args.query_id and qid != args.query_id:
                continue
            level, bad, notes = check_line(record, fetch)
            levels[level] += 1
            failed += bool(bad)
            if bad or args.query_id:
                print(f"{qid}: {level}", *(f"  FAIL {b}" for b in bad),
                      *(f"  {n}" for n in notes), sep="\n")
    print(f"{sum(levels.values())} artifacts, {failed} fail a check; "
          + ", ".join(f"{k} {n}" for k, n in levels.most_common()))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
