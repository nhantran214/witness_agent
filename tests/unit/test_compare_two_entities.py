"""AGGREGATE_PROJECT `compare`: one property of two named nodes (docs/cb_failure_analysis.md C1).

CypherBench comparison gold: MATCH (n:L {name: A}), (m0:L {name: B}) RETURN
n.p - m0.p | CASE WHEN n.p > m0.p THEN n.name ELSE m0.name END | n.p = m0.p AS answer.
Without it the model wrote MAX/COUNT grouped by name (DEGENERATE_AGGREGATION) until the budget
ran out (dev EX 0/50). Fixture movies: Starlight (2024), Echoes (2022).
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture
from tests.unit.test_agent_orchestrator import _run_aggregate
from witness_rag.compiler.ast_compiler import (
    AggregatePlanSpec,
    AstCypherCompiler,
    CompareSpec,
    TraversalHopSpec,
)
from witness_rag.contracts.clauses import Clause, ClauseMode, ClausePlan, ClauseStatus, ClauseType
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.witness.regime_a import RegimeAPhase1Extractor, close_regime_a_offline


def _compare(op: str, names: tuple[str, str] = ("Starlight", "Echoes")) -> dict[str, Any]:
    return {"root_label": "Movie",
            "compare": {"names": list(names), "prop": "year", "op": op}}


@pytest.mark.parametrize(("op", "answer"), [
    ("DIFFERENCE", 2), ("GREATER", "Starlight"), ("LESS", "Echoes"), ("EQUAL", False),
])
def test_compare_returns_one_answer_row(op: str, answer: Any) -> None:
    res = _run_aggregate(_compare(op))
    assert res.ok, res.error_message
    assert res.raw_rows == ({"answer": answer},)


def test_difference_keeps_the_question_order() -> None:
    res = _run_aggregate(_compare("DIFFERENCE", ("Echoes", "Starlight")))
    assert res.raw_rows == ({"answer": -2},)


def test_compare_repairs_a_leading_article_and_case() -> None:
    res = _run_aggregate(_compare("GREATER", ("the Starlight", "echoes")))
    assert res.ok, res.error_message
    assert res.raw_rows == ({"answer": "Starlight"},)
    assert sum("VALUE_REPAIR" in n for n in res.extra_notes) == 2


def test_compare_with_an_unknown_name_says_which_name() -> None:
    res = _run_aggregate(_compare("GREATER", ("Starlight", "Nonexistent Film")))
    assert not res.raw_rows
    assert any("'Nonexistent Film' matches no Movie" in n for n in res.extra_notes)


def test_compare_compiles_to_one_label_match_without_a_cartesian_product() -> None:
    fx = build_diamond_symmetric_fixture()
    compiler = AstCypherCompiler(SchemaSymbolRegistry.from_manifest(fx.manifest))
    spec = AggregatePlanSpec(
        root_var="n", root_label="Movie",
        compare=CompareSpec(names=("Starlight", "Echoes"), prop="year", op="DIFFERENCE"),
    )
    compiled = compiler.compile_aggregate_project(spec)
    assert compiled.cypher.startswith("MATCH (n:`Movie`) WHERE n.`name` IN [$p_0, $p_1] WITH")
    assert compiled.cypher.endswith("RETURN n_a.`year` - n_b.`year` AS answer")
    assert "), (" not in compiled.cypher  # no disconnected MATCH (CartesianProduct)
    assert compiled.compilation_mode == "REGIME_A_PSJS"
    assert {v for _, _, v in compiled.equality_bindings} == {"Starlight", "Echoes"}
    assert compiled.has_aggregation and compiled.has_value_filter


# The compiled comparison ignores hops, so the witness must too: a hop the model added next to
# `compare` (here with a misspelled type) once crashed a question whose query had run.
@pytest.mark.parametrize("hops", [
    (),
    (TraversalHopSpec(src_var="n", rel_var="r", rel_type=":noSuchRel", dst_var="m"),),
])
def test_compare_witness_is_the_two_compared_nodes(
    hops: tuple[TraversalHopSpec, ...],
) -> None:
    fx = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
    registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
    compiler = AstCypherCompiler(registry)
    plan = ClausePlan(clauses=tuple(
        Clause(clause_id=cid, type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
               target_role="Movie", description=f"The movie {name}",
               status=ClauseStatus.GROUNDED)
        for cid, name in (("c1", "Starlight"), ("c2", "Echoes"))
    ))
    spec = AggregatePlanSpec(
        root_var="n", root_label="Movie", bound_clause_ids=("c1", "c2"), hops=hops,
        compare=CompareSpec(names=("Starlight", "Echoes"), prop="year", op="GREATER"),
    )
    compiled = compiler.compile_aggregate_project(spec)
    payload = RegimeAPhase1Extractor(client, registry, compiler).extract(
        compiled_query=compiled, clause_plan=plan, plan_spec=spec,
    )
    artifact = close_regime_a_offline(
        trace_id="t-compare", db_snapshot_id=fx.manifest.db_snapshot_id,
        clause_plan=plan, phase1=payload,
    )
    agg = artifact.clause_proofs.aggregate_results
    assert agg is not None and list(agg.rows) == [{"answer": "Starlight"}]
    names = {n.projected_props.get("name") for n in artifact.witness_subgraph.nodes}
    assert names == {"Starlight", "Echoes"}
    assert {n.projected_props.get("year") for n in artifact.witness_subgraph.nodes} == {
        2024, 2022,
    }
    assert artifact.minimality_audit.passed is True


def test_compile_first_comparison_is_verified_with_a_two_node_witness() -> None:
    import json as _json

    from tests.unit.test_agent_orchestrator import _compile_first_orchestrator, _tool_call_step
    from witness_rag.contracts.clauses import OutputMode, QueryRequest
    from witness_rag.contracts.witness import CompletionStatus

    cids = ["c1", "c2", "c3", "c4"]
    script = [
        _tool_call_step(
            "AGGREGATE_PROJECT",
            {**_compare("GREATER"), "root_var": "n", "clause_ids": cids}, call_id="t1",
        ),
        _tool_call_step(
            "SUBMIT_WITNESS",
            {"target_handle": "s_1", "claimed_clause_ids": cids}, call_id="t2",
        ),
    ]
    script = _json.loads(_json.dumps(script))
    orch, _ = _compile_first_orchestrator(script)

    def clause(cid: str, ctype: ClauseType, text: str) -> Clause:
        return Clause(clause_id=cid, type=ctype, mode=ClauseMode.HARD, target_role="Movie",
                      description=text)

    plan = ClausePlan(clauses=(
        clause("c1", ClauseType.ANCHOR_ENTITY, "The movie Starlight"),
        clause("c2", ClauseType.ANCHOR_ENTITY, "The movie Echoes"),
        clause("c3", ClauseType.ATTRIBUTE_PREDICATE, "Their release years"),
        clause("c4", ClauseType.AGGREGATION_ORDER, "The one released later"),
    ))
    req = QueryRequest(query_id="q_cmp", query="Which was released later, Starlight or Echoes?",
                       output_mode=OutputMode.EXACT_TABLE)
    res = orch.run(req, clause_plan=plan)
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE, (
        res.trace.error_diagnostics
    )
    agg = res.artifact.clause_proofs.aggregate_results
    assert agg is not None and list(agg.rows) == [{"answer": "Starlight"}]
    assert {n.projected_props.get("name") for n in res.artifact.witness_subgraph.nodes} == {
        "Starlight", "Echoes",
    }
    assert res.steps_used == 2
