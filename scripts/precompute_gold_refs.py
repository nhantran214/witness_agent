#!/usr/bin/env python3
"""Precompute immutable CypherBench `gold_references.jsonl` via Lark Earley oracle (U8, KTD7).

Supports:
  - `--mock-micro`: deterministic offline precomputation on shared micro-LPG fixtures (no Neo4j).
  - Live read-only Neo4j mode (`--manifest`, `--queries-jsonl`, `--bolt-uri`, `--output`).
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import neo4j

from witness_rag.contracts.sanitizer import sanitize_object
from witness_rag.eval.gold_provenance import (
    GoldReferenceRecord,
    analyze_gold_cypher,
    precompute_gold_reference,
    write_gold_references_jsonl,
)
from witness_rag.infra.container_manager import load_manifest
from witness_rag.ingest.cypherbench_loader import CypherBenchQuestion


class _Neo4jReadExecutor:
    """Thin read-only Neo4j executor satisfying `ReadQueryExecutor`."""

    def __init__(self, driver: neo4j.Driver, *, database: str = "neo4j") -> None:
        self._driver = driver
        self._database = database

    def run_read(
        self, cypher: str, params: Mapping[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        records, _, _ = self._driver.execute_query(
            cypher,
            parameters_=dict(params or {}),
            database_=self._database,
            routing_=neo4j.RoutingControl.READ,
        )
        return [dict(r) for r in records]


def _parse_neo4j_auth() -> tuple[str, str]:
    raw = os.environ.get("NEO4J_AUTH", "")
    if "/" not in raw:
        raise ValueError("NEO4J_AUTH environment variable must be set as 'user/password'.")
    user, password = raw.split("/", 1)
    return (user, password)


def _load_questions_jsonl(path: Path) -> list[CypherBenchQuestion]:
    questions: list[CypherBenchQuestion] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        data = json.loads(line)
        questions.append(
            CypherBenchQuestion(
                qid=str(data.get("qid") or data["query_id"]),
                question=str(data.get("question") or data.get("query") or ""),
                gold_cypher=str(data["gold_cypher"]),
                graph_name=str(data.get("graph_name", "unknown")),
                split=str(data.get("split", "dev")),
            )
        )
    return questions


def precompute_mock_micro_gold_refs(
    output_path: Path,
    *,
    db_snapshot_id: str = "micro-diamond_symmetric-snapshot",
) -> dict[str, Any]:
    """Deterministically precompute monotonic + non-monotonic gold references on micro fixtures."""
    sample_specs: list[tuple[CypherBenchQuestion, list[dict[str, Any]], list[str], list[str]]] = [
        (
            CypherBenchQuestion(
                qid="cb_micro_mono_1",
                question="Which award did Alice reach via projects she leads?",
                gold_cypher=(
                    "MATCH (p:Person {eid: 'a1'})-[:LEADS]->(pr:Project)-[:WON]->(a:Award) "
                    "RETURN DISTINCT a.name AS award_name"
                ),
                graph_name="micro_diamond_symmetric",
                split="dev",
            ),
            [{"award_name": "TargetPrize"}],
            ["a1", "b1", "t1"],
            ["e:a1:LEADS:b1:0", "e:b1:WON:t1:0"],
        ),
        (
            CypherBenchQuestion(
                qid="cb_micro_mono_2",
                question="Which movies did Alice direct?",
                gold_cypher=(
                    "MATCH (p:Person {eid: 'a1'})-[:DIRECTED]->(m:Movie) "
                    "RETURN DISTINCT m.name AS movie_name"
                ),
                graph_name="micro_diamond_symmetric",
                split="dev",
            ),
            [{"movie_name": "Starlight"}],
            ["a1", "m1"],
            ["e:a1:DIRECTED:m1:0"],
        ),
        (
            CypherBenchQuestion(
                qid="cb_micro_nonmono_neg",
                question="Which drugs treat Hypertension without causing SevereToxicity?",
                gold_cypher=(
                    "MATCH (d:Drug)-[:TREATS]->(dis:Disease {eid: 'dis1'}) "
                    "WHERE NOT EXISTS { MATCH (d)-[:CAUSES]->(s:SideEffect {eid: 'se_severe'}) } "
                    "RETURN d.name AS drug_name"
                ),
                graph_name="micro_negation_absence",
                split="dev",
            ),
            [{"drug_name": "SafeCure"}, {"drug_name": "MildCure"}],
            ["d1", "d3", "dis1"],
            [],
        ),
        (
            CypherBenchQuestion(
                qid="cb_micro_nonmono_count",
                question="How many papers were published in TopConf?",
                gold_cypher=(
                    "MATCH (p:Paper)-[:PUBLISHED_IN]->(v:Venue {eid: 'v_top'}) "
                    "RETURN count(p) AS paper_count"
                ),
                graph_name="micro_large_aggregation",
                split="dev",
            ),
            [{"paper_count": 70}],
            ["v_top"],
            [],
        ),
    ]

    records: list[GoldReferenceRecord] = []
    for q, ex_rows, nodes, edges in sample_specs:
        analysis = analyze_gold_cypher(q.gold_cypher)
        records.append(
            GoldReferenceRecord(
                qid=q.qid,
                graph_name=q.graph_name,
                db_snapshot_id=db_snapshot_id,
                gold_cypher=q.gold_cypher,
                ps_cypher=analysis.ps_cypher,
                provenance_cypher=analysis.provenance_cypher,
                uses_distinct=analysis.uses_distinct,
                fine_grained_eligible=analysis.fine_grained_eligible,
                ineligible_reason=analysis.ineligible_reason,
                ex_rows=tuple(ex_rows),
                psjs_node_ids=tuple(sorted(nodes)),
                gold_nodes=tuple(sorted(nodes)) if analysis.fine_grained_eligible else (),
                gold_edges=tuple(sorted(edges)) if analysis.fine_grained_eligible else (),
                gold_referenced_properties=(
                    analysis.referenced_properties if analysis.fine_grained_eligible else ()
                ),
            )
        )

    write_gold_references_jsonl(records, output_path)
    eligible = sum(1 for r in records if r.fine_grained_eligible)
    coverage = eligible / float(len(records)) if records else 0.0
    summary = sanitize_object(
        {
            "mode": "mock_micro",
            "db_snapshot_id": db_snapshot_id,
            "total_queries": len(records),
            "fine_grained_eligible_count": eligible,
            "fine_grained_coverage_pct": round(coverage * 100.0, 2),
            "output_path": str(output_path),
        }
    )
    assert isinstance(summary, dict)
    return summary


def precompute_live_gold_refs(
    *,
    manifest_path: Path,
    queries_jsonl: Path,
    bolt_uri: str,
    output_path: Path,
    database: str = "neo4j",
) -> dict[str, Any]:
    """Precompute `gold_references.jsonl` against a sealed read-only Neo4j instance."""
    manifest = load_manifest(manifest_path)
    questions = _load_questions_jsonl(queries_jsonl)
    auth = _parse_neo4j_auth()
    driver = neo4j.GraphDatabase.driver(bolt_uri, auth=auth)
    try:
        driver.verify_connectivity()
        executor = _Neo4jReadExecutor(driver, database=database)
        records = [
            precompute_gold_reference(
                q,
                executor,
                db_snapshot_id=manifest.db_snapshot_id,
            )
            for q in questions
        ]
    finally:
        driver.close()

    write_gold_references_jsonl(records, output_path)
    eligible = sum(1 for r in records if r.fine_grained_eligible)
    coverage = eligible / float(len(records)) if records else 0.0
    summary = sanitize_object(
        {
            "mode": "live_neo4j",
            "db_snapshot_id": manifest.db_snapshot_id,
            "total_queries": len(records),
            "fine_grained_eligible_count": eligible,
            "fine_grained_coverage_pct": round(coverage * 100.0, 2),
            "output_path": str(output_path),
        }
    )
    assert isinstance(summary, dict)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Precompute immutable CypherBench gold_references.jsonl via Lark Earley oracle."
    )
    parser.add_argument(
        "--mock-micro",
        action="store_true",
        help="Run deterministic micro-fixture precomputation without Neo4j.",
    )
    parser.add_argument("--manifest", type=Path, help="Path to sealed manifest.json.")
    parser.add_argument("--queries-jsonl", type=Path, help="Input CypherBench questions JSONL.")
    parser.add_argument("--bolt-uri", type=str, default="bolt://127.0.0.1:7687")
    parser.add_argument("--database", type=str, default="neo4j")
    parser.add_argument("--db-snapshot-id", type=str, default="micro-diamond_symmetric-snapshot")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for gold_references.jsonl.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.mock_micro:
        summary = precompute_mock_micro_gold_refs(
            args.output,
            db_snapshot_id=args.db_snapshot_id,
        )
    else:
        if args.manifest is None or args.queries_jsonl is None:
            raise ValueError("--manifest and --queries-jsonl are required in live mode.")
        summary = precompute_live_gold_refs(
            manifest_path=args.manifest,
            queries_jsonl=args.queries_jsonl,
            bolt_uri=args.bolt_uri,
            output_path=args.output,
            database=args.database,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
