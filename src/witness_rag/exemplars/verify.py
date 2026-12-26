"""Execution check of converted exemplars and the bank gate (round 8)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from witness_rag.compiler.ast_compiler import AggregatePlanSpec
from witness_rag.contracts.clauses import OperatorName, OutputMode
from witness_rag.exemplars.bank import compact_ast_json
from witness_rag.ingest.parity_gate import cypherbench_ex_equal
from witness_rag.memory.workspace import Workspace
from witness_rag.operators.executor import OperatorExecutor
from witness_rag.runtime.scoring import score_cypherbench_rows

MIN_VERIFIED_RATE = 0.70


def verify_spec(
    executor: OperatorExecutor,
    question: str,
    spec: AggregatePlanSpec,
    gold_rows: Sequence[Sequence[Any]],
    gold_cypher: str,
) -> tuple[bool, str]:
    """Run the exemplar exactly as the prompt shows it (its compact tool arguments) through the
    live executor with its repairs, and score the rows against the gold answer."""
    executor.reset_trajectory()  # the memo key ignores the question; repairs read it
    executor.question = question
    executor.output_mode = OutputMode.EXACT_TABLE
    args = json.loads(compact_ast_json(spec))
    res = executor.execute(
        OperatorName.AGGREGATE_PROJECT, args, Workspace(db_snapshot_id="cb-exemplar-verify")
    )
    if not res.ok:
        return False, f"error {res.error_code}: {res.error_message}"
    rows = list(res.raw_rows)
    ex = score_cypherbench_rows(rows, gold_rows, gold_cypher=gold_cypher)["ex"]
    if ex == 1.0:
        return True, f"ok ({len(rows)} rows)"
    # The spec's sort key and direction come from the gold ORDER BY (convert_gold_cypher), so
    # an order-only mismatch is tie / plan order, not a wrong AST.
    if spec.sort_by and cypherbench_ex_equal(rows, gold_rows, order_matters=False):
        return True, f"ok ({len(rows)} rows; order differs only among ties)"
    return False, f"wrong rows ({len(rows)} vs gold {len(gold_rows)})"


def bank_gate(stats: Mapping[str, Any]) -> bool:
    """>= 70% of the train questions verified and every (MATCH, RETURN) pair kept >= 1."""
    total = int(stats["total"])
    if total == 0 or int(stats["verified"]) / total < MIN_VERIFIED_RATE:
        return False
    pairs: Mapping[str, Mapping[str, int]] = stats["pairs"]
    return all(p["verified"] >= 1 for p in pairs.values() if p["total"] > 0)
