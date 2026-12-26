"""Round 6 §10: memory bounds found after the CypherBench test run was OOM-killed (21/12).

- The Regime A witness join multiplied paths in Python (37 GB on a 6-hop chain). Past a
  threshold it now keeps at most `max_witness_nodes` paths per projection on the variables read
  later; every distinct output row keeps a real derivation path.
- The 200k-row read cap is for model ASTs; the mention linker's name index keeps its own LIMIT.
"""

from __future__ import annotations

import pytest

import witness_rag.witness.regime_a as regime_a
from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture
from witness_rag.compiler.ast_compiler import (
    AggregatePlanSpec,
    AstCypherCompiler,
    TraversalHopSpec,
)
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseStatus,
    ClauseType,
    EntityRef,
)
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.mention_linker import NameIndex
from witness_rag.witness.regime_a import Phase1RegimeAPayload, RegimeAPhase1Extractor


def _extract_alice_prizes(max_witness_nodes: int = 50) -> Phase1RegimeAPayload:
    """Alice -LEADS-> {BridgeAlpha, BridgeBeta} -WON-> TargetPrize: two paths, one output row."""
    fx = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
    registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
    compiler = AstCypherCompiler(registry)
    alice = EntityRef(
        label="Person", domain_id="a1", canonical_name="Alice",
        element_id=client.element_id_for("a1"),
    )
    spec = AggregatePlanSpec(
        root_var="p", root_label="Person", root_entity_ref=alice,
        hops=(
            TraversalHopSpec(src_var="p", rel_var="r0", dst_var="b", rel_type="LEADS",
                             dst_label="Project"),
            TraversalHopSpec(src_var="b", rel_var="r1", dst_var="t", rel_type="WON",
                             dst_label="Award"),
        ),
        target_var="t", return_fields=("t.name",), bound_clause_ids=("c1",),
    )
    plan = ClausePlan(clauses=(
        Clause(clause_id="c1", type=ClauseType.STRUCTURAL_REL, mode=ClauseMode.HARD,
               target_role="Award", description="prizes of Alice's projects",
               status=ClauseStatus.GROUNDED, pinned_entities=(alice,)),
    ))
    extractor = RegimeAPhase1Extractor(
        client, registry, compiler, max_witness_nodes=max_witness_nodes
    )
    return extractor.extract(
        compiled_query=compiler.compile_aggregate_project(spec), clause_plan=plan,
        plan_spec=spec,
    )


def _rows(payload: Phase1RegimeAPayload) -> set[str]:
    return {str(sorted(d.output_row.items())) for d in payload.derivations}


def test_join_below_the_threshold_keeps_every_path() -> None:
    payload = _extract_alice_prizes()
    assert len(payload.derivations) == 2
    assert payload.binding_paths_dropped == 0
    assert not payload.bindings_truncated


def test_join_past_the_threshold_keeps_every_output_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full = _extract_alice_prizes()
    monkeypatch.setattr(regime_a, "BINDING_PRUNE_AT", 0)
    bounded = _extract_alice_prizes(max_witness_nodes=1)
    # One path per projection on the variables read later (t): the duplicate path is dropped,
    # the output row and its derivation (a real path) stay.
    assert len(bounded.derivations) == 1
    assert _rows(bounded) == _rows(full)
    assert bounded.exact_rows == full.exact_rows
    assert bounded.binding_paths_dropped == 1
    assert not bounded.bindings_truncated


def test_join_hard_cap_marks_the_witness_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(regime_a, "BINDING_PRUNE_AT", 0)
    monkeypatch.setattr(regime_a, "MAX_BINDINGS", 1)
    payload = _extract_alice_prizes()
    assert len(payload.derivations) == 1
    assert payload.bindings_truncated


def test_name_index_reads_past_the_model_row_cap() -> None:
    fx = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
    NameIndex.from_client(client, client.registry, client.compiler)
    assert client.max_rows_requested
    assert set(client.max_rows_requested) == {500_000}


def test_optimality_rerun_over_neo4j_budget_keeps_the_answer_rows() -> None:
    """The certificate's no-LIMIT re-run may exceed Neo4j's budget; the witness still closes."""
    from typing import Any

    from witness_rag.compiler.sandbox import SandboxViolationError

    fx = build_diamond_symmetric_fixture()

    refused: list[str] = []

    class _BudgetClient(InMemoryMicroGraphClient):
        def execute_compiled(self, compiled: Any, **kw: Any) -> Any:
            if "ORDER BY" in compiled.cypher and "LIMIT" not in compiled.cypher:
                refused.append(compiled.cypher)
                raise SandboxViolationError(
                    layer="RUNTIME_LIMIT", code="TX_MEMORY_LIMIT",
                    message="transaction memory cap exceeded", repair_hint="",
                )
            return super().execute_compiled(compiled, **kw)

    client = _BudgetClient(fx.graph, fx.manifest)
    registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
    compiler = AstCypherCompiler(registry)
    alice = EntityRef(
        label="Person", domain_id="a1", canonical_name="Alice",
        element_id=client.element_id_for("a1"),
    )
    spec = AggregatePlanSpec(
        root_var="p", root_label="Person", root_entity_ref=alice,
        hops=(TraversalHopSpec(src_var="p", rel_var="r0", dst_var="m", rel_type="ACTED_IN",
                               dst_label="Movie"),),
        target_var="m", return_fields=("m.name",), sort_by="m.year", sort_dir="DESC",
        limit=1, bound_clause_ids=("c1",),
    )
    plan = ClausePlan(clauses=(
        Clause(clause_id="c1", type=ClauseType.AGGREGATION_ORDER, mode=ClauseMode.HARD,
               target_role="Movie", description="Alice's latest movie",
               status=ClauseStatus.GROUNDED, pinned_entities=(alice,)),
    ))
    payload = RegimeAPhase1Extractor(client, registry, compiler).extract(
        compiled_query=compiler.compile_aggregate_project(spec), clause_plan=plan,
        plan_spec=spec,
    )
    assert refused, "the no-LIMIT certificate query was not attempted"
    assert len(payload.exact_rows) == 1
    (cert,) = payload.optimality_certificates
    assert cert.total_compared == 1
    assert cert.runner_up_value is None
