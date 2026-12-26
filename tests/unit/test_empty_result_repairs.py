"""EMPTY_VERIFIED failure modes from Phase-A CypherBench traces (iter10), on the diamond fixture.

Live, 25/100 terrorist_attack dev answers were EMPTY_VERIFIED although no gold answer is empty.
Most were tool-layer artefacts, not reasoning errors: entity refs whose ids lost the `Label#`
prefix, stale AST specs replayed over a submitted pool, edge filters on properties the edge
type lacks, and empty claims accepted without any certificate.
"""

from __future__ import annotations

import copy
from typing import Any

from tests.fixtures.budgets import legacy_budget
from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture
from tests.unit.test_agent_orchestrator import (
    _make_diamond_components,
    _run_aggregate,
    _tool_call_step,
)
from witness_rag.agent.orchestrator import WitnessAgentOrchestrator
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseType,
    OutputMode,
    QueryRequest,
)
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import DeterministicMockLLMAdapter
from witness_rag.memory.workspace import Workspace
from witness_rag.operators.executor import OperatorExecutor
from witness_rag.operators.registry import OperatorName


def _prefixed_executor() -> tuple[OperatorExecutor, str]:
    """Diamond fixture whose domain ids carry a `Label#` prefix, as CypherBench eids do."""
    bundle = build_diamond_symmetric_fixture()
    graph = copy.deepcopy(bundle.graph)
    label_of = {n.domain_id: n.labels[0] for n in graph.nodes}
    for node in graph.nodes:
        node.domain_id = f"{node.labels[0]}#{node.domain_id}"
    for edge in graph.edges:
        edge.src_id = f"{label_of[edge.src_id]}#{edge.src_id}"
        edge.dst_id = f"{label_of[edge.dst_id]}#{edge.dst_id}"
    client = InMemoryMicroGraphClient(graph, bundle.manifest)
    executor = OperatorExecutor(client, client.registry, compiler=client.compiler,
                                output_mode=OutputMode.EXACT_TABLE)
    return executor, bundle.manifest.db_snapshot_id


def _plain_executor() -> tuple[OperatorExecutor, str]:
    _, executor, _, snapshot_id = _make_diamond_components(output_mode=OutputMode.EXACT_TABLE)
    return executor, snapshot_id


def _names(executor: OperatorExecutor, ws: Workspace, handle: str) -> list[str]:
    return sorted(e.display_name for e in ws.get_pool(handle).entries)


def _expand_from_ref(ref: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"source_entity_ref": ref, "rel_type": "LEADS", "direction": "OUT",
            "target_label": "Project", **extra}


# --- 1. Entity refs ------------------------------------------------------------------------

def test_typed_expand_restores_the_label_prefix_of_a_ref_id() -> None:
    """Live: observations print `id=Target#Q958391`; the model passed domain_id 'Q958391' and
    TYPED_EXPAND silently returned 0 targets."""
    executor, snap = _prefixed_executor()
    res = executor.execute(
        OperatorName.TYPED_EXPAND,
        _expand_from_ref({"label": "Person", "domain_id": "a1", "element_id": "a1",
                          "canonical_name": "Alice"}),
        Workspace(db_snapshot_id=snap),
    )
    assert res.ok and res.output_handle is not None
    assert _names(executor, res.workspace, res.output_handle) == [
        "BridgeAlpha", "BridgeBeta", "NoiseProj"]
    assert any("ENTITY_REF_REPAIR" in n for n in res.extra_notes)


def test_typed_expand_resolves_an_invented_ref_id_by_its_name() -> None:
    executor, snap = _plain_executor()
    res = executor.execute(
        OperatorName.TYPED_EXPAND,
        _expand_from_ref({"label": "Person", "domain_id": "12345", "canonical_name": "Alice"}),
        Workspace(db_snapshot_id=snap),
    )
    assert res.ok and res.output_handle is not None
    assert _names(executor, res.workspace, res.output_handle) == [
        "BridgeAlpha", "BridgeBeta", "NoiseProj"]


def test_typed_expand_falls_back_to_the_source_handle_for_an_unresolvable_ref() -> None:
    executor, snap = _plain_executor()
    ws = Workspace(db_snapshot_id=snap)
    anchor = executor.execute(
        OperatorName.ANCHOR_SEARCH,
        {"mode": "exact_prop", "labels": ["Person"],
         "prop_filters": [{"prop": "name", "op": "=", "value": "NoiseOne"}]},
        ws,
    )
    assert anchor.ok and anchor.output_handle is not None
    res = executor.execute(
        OperatorName.TYPED_EXPAND,
        _expand_from_ref({"label": "Person", "domain_id": "1"},
                         source_handle=anchor.output_handle),
        anchor.workspace,
    )
    assert res.ok and res.output_handle is not None
    assert _names(executor, res.workspace, res.output_handle) == ["NoiseProj"]


def test_typed_expand_rejects_an_unresolvable_ref_instead_of_returning_nothing() -> None:
    executor, snap = _plain_executor()
    res = executor.execute(
        OperatorName.TYPED_EXPAND,
        _expand_from_ref({"label": "Person", "domain_id": "1"}),
        Workspace(db_snapshot_id=snap),
    )
    assert not res.ok
    assert res.error_code == "ENTITY_REF_NOT_FOUND"


def test_pattern_intersect_restores_prefixed_anchor_refs() -> None:
    executor, snap = _prefixed_executor()
    res = executor.execute(
        OperatorName.PATTERN_INTERSECT,
        {"target_label": "Project", "constraints": [
            {"anchor_entity_ref": {"label": "Person", "domain_id": "a1"},
             "rel_type": "LEADS", "direction": "OUT"},
            {"anchor_entity_ref": {"label": "Award", "domain_id": "t1"},
             "rel_type": "WON", "direction": "IN"},
        ]},
        Workspace(db_snapshot_id=snap),
    )
    assert res.ok and res.output_handle is not None
    assert _names(executor, res.workspace, res.output_handle) == ["BridgeAlpha", "BridgeBeta"]


# --- 2. AGGREGATE_PROJECT inputs -----------------------------------------------------------

def test_aggregate_ignores_a_source_pool_of_another_label() -> None:
    """Live: a Weapon pool passed as source_handle of a TerroristAttack-rooted AST forced the
    root into that pool and returned 0 rows."""
    executor, snap = _plain_executor()
    ws = Workspace(db_snapshot_id=snap)
    anchor = executor.execute(
        OperatorName.ANCHOR_SEARCH,
        {"mode": "exact_prop", "labels": ["Project"],
         "prop_filters": [{"prop": "name", "op": "=", "value": "NoiseProj"}]},
        ws,
    )
    assert anchor.ok and anchor.output_handle is not None
    res = executor.execute(
        OperatorName.AGGREGATE_PROJECT,
        {"root_var": "p", "root_label": "Person", "source_handle": anchor.output_handle,
         "hops": [{"src_var": "p", "rel_var": "r", "dst_var": "proj", "rel_type": "LEADS",
                   "direction": "OUT", "dst_label": "Project",
                   "dst_filters": [{"prop": "name", "op": "=", "value": "NoiseProj"}]}],
         "target_var": "p", "return_fields": ["p.name"]},
        anchor.workspace,
    )
    assert res.ok
    assert sorted(r["p_name"] for r in res.raw_rows) == ["Alice", "NoiseOne"]
    assert any("source_handle" in n for n in res.extra_notes)


def test_aggregate_renames_a_rel_var_that_reuses_a_node_var() -> None:
    """Live: `rel_var` = `dst_var` = 'target1' gave a Cypher type-mismatch error."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "hops": [
            {"src_var": "p", "rel_var": "proj1", "dst_var": "proj1", "rel_type": "LEADS",
             "direction": "OUT", "dst_label": "Project",
             "dst_filters": [{"prop": "name", "op": "=", "value": "BridgeAlpha"}]},
            {"src_var": "p", "rel_var": "proj2", "dst_var": "proj2", "rel_type": "LEADS",
             "direction": "OUT", "dst_label": "Project",
             "dst_filters": [{"prop": "name", "op": "=", "value": "NoiseProj"}]},
        ],
        "target_var": "p", "return_fields": ["p.name"],
    })
    assert res.ok, res.error_message
    assert [r["p_name"] for r in res.raw_rows] == ["Alice"]


def test_root_filter_naming_a_hop_entity_moves_to_that_hop() -> None:
    """Live: root `TerroristAttack.name = 'semi-automatic pistol'` next to an unfiltered hop to
    Weapon; the value names a Weapon, so it belongs on that hop."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "root_filters": [{"prop": "role", "op": "=", "value": "NoiseProj"}],
        "hops": [{"src_var": "p", "rel_var": "r", "dst_var": "proj", "rel_type": "LEADS",
                  "direction": "OUT", "dst_label": "Project"}],
        "target_var": "p", "return_fields": ["p.name"],
    })
    assert res.ok
    assert sorted(r["p_name"] for r in res.raw_rows) == ["Alice", "NoiseOne"]
    assert any("FILTER_REPAIR" in n and "proj" in n for n in res.extra_notes)


# --- 3. PATTERN_INTERSECT edge filters ------------------------------------------------------

def test_pattern_intersect_edge_filter_on_a_node_property_narrows_the_anchor_pool() -> None:
    """Live: `occursIn.name = 'Canada'` (edges have no name) over a fuzzy Country pool gave 0."""
    executor, snap = _plain_executor()
    ws = Workspace(db_snapshot_id=snap)
    people = executor.execute(
        OperatorName.ANCHOR_SEARCH,
        {"mode": "exact_prop", "labels": ["Person"],
         "prop_filters": [{"prop": "name", "op": "IN", "value": ["Alice", "NoiseOne"]}]},
        ws,
    )
    alice = executor.execute(
        OperatorName.ANCHOR_SEARCH,
        {"mode": "exact_prop", "labels": ["Person"],
         "prop_filters": [{"prop": "name", "op": "=", "value": "Alice"}]},
        people.workspace,
    )
    assert people.output_handle and alice.output_handle
    res = executor.execute(
        OperatorName.PATTERN_INTERSECT,
        {"target_label": "Project", "constraints": [
            {"anchor_handle": people.output_handle, "rel_type": "LEADS", "direction": "OUT",
             "edge_filters": [{"prop": "name", "op": "=", "value": "NoiseOne"}]},
            {"anchor_handle": alice.output_handle, "rel_type": "LEADS", "direction": "OUT"},
        ]},
        alice.workspace,
    )
    assert res.ok and res.output_handle is not None
    assert _names(executor, res.workspace, res.output_handle) == ["NoiseProj"]
    assert any("FILTER_REPAIR" in n for n in res.extra_notes)


# --- 4. Submissions ------------------------------------------------------------------------

_PLAN = ClausePlan(clauses=(
    Clause(clause_id="c1", type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
           target_role="person", description="Alice"),
    Clause(clause_id="c2", type=ClauseType.STRUCTURAL_REL, mode=ClauseMode.HARD,
           target_role="project", description="Projects led by Alice"),
))


def _run_script(script: list[dict[str, Any]], query: str) -> Any:
    client, executor, verifier, snapshot_id = _make_diamond_components(
        output_mode=OutputMode.EXACT_TABLE
    )
    orch = WitnessAgentOrchestrator(
        llm_adapter=DeterministicMockLLMAdapter(script=script, model_id="mock-empty"),
        executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id, budget=legacy_budget(max_steps=10),
    )
    return orch.run(
        QueryRequest(query_id="q_empty", query=query, output_mode=OutputMode.EXACT_TABLE),
        clause_plan=_PLAN,
    )


def _phantom_ast(call_id: str) -> dict[str, Any]:
    return _tool_call_step("AGGREGATE_PROJECT", {
        "root_var": "p", "root_label": "Person",
        "root_filters": [{"prop": "name", "op": "=", "value": "Alicia"}],
        "hops": [{"src_var": "p", "rel_var": "r", "dst_var": "proj", "rel_type": "LEADS",
                  "direction": "OUT", "dst_label": "Project"}],
        "target_var": "proj", "return_fields": ["proj.name"], "clause_ids": ["c1", "c2"],
    }, call_id=call_id)


def test_pool_submission_is_not_replaced_by_an_earlier_failed_ast() -> None:
    """Live: the first AST returned 0 rows; the agent then built the right pool by expansion,
    but closing replayed the stale AST spec and reported EMPTY_VERIFIED."""
    res = _run_script([
        _phantom_ast("1"),
        _tool_call_step("ANCHOR_SEARCH", {
            "mode": "exact_prop", "labels": ["Person"], "clause_ids": ["c1"],
            "prop_filters": [{"prop": "name", "op": "=", "value": "Alice"}]}, call_id="2"),
        _tool_call_step("TYPED_EXPAND", {
            "source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT",
            "target_label": "Project", "clause_ids": ["c2"]}, call_id="3"),
        _tool_call_step("SUBMIT_WITNESS", {
            "target_handle": "p_2", "claimed_clause_ids": ["c1", "c2"],
            "answer_fields": ["name"]}, call_id="4"),
    ], "Names of projects led by Alice?")
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    agg = res.artifact.clause_proofs.aggregate_results
    assert agg is not None
    assert sorted(r["name"] for r in agg.rows) == ["BridgeAlpha", "BridgeBeta", "NoiseProj"]


def test_empty_claim_on_a_non_empty_table_submits_the_table() -> None:
    """Live: 'How many people died in ...' returned one row, then SUBMIT_WITNESS set
    empty_verified=true and the answer became empty."""
    res = _run_script([
        _tool_call_step("AGGREGATE_PROJECT", {
            "root_var": "p", "root_label": "Person",
            "root_filters": [{"prop": "name", "op": "=", "value": "Alice"}],
            "hops": [{"src_var": "p", "rel_var": "r", "dst_var": "proj", "rel_type": "LEADS",
                      "direction": "OUT", "dst_label": "Project"}],
            "target_var": "proj", "return_fields": ["proj.name"], "clause_ids": ["c1", "c2"],
        }, call_id="1"),
        _tool_call_step("SUBMIT_WITNESS", {
            "target_handle": "s_1", "claimed_clause_ids": ["c1", "c2"],
            "empty_verified": True}, call_id="2"),
    ], "Names of projects led by Alice?")
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    agg = res.artifact.clause_proofs.aggregate_results
    assert agg is not None and len(agg.rows) == 3


def test_empty_claim_backed_by_a_phantom_filter_is_rejected() -> None:
    """An empty table whose AST filters on a value no node has is not evidence of absence."""
    res = _run_script([
        _phantom_ast("1"),
        _tool_call_step("SUBMIT_WITNESS", {
            "target_handle": "s_1", "claimed_clause_ids": ["c1", "c2"],
            "empty_verified": True}, call_id="2"),
    ], "Names of projects led by Alicia?")
    assert res.verifier_rejections >= 1
    assert any(
        "EMPTY_NOT_CERTIFIED" in (s.observation_summary or "") for s in res.trace.steps
    ) or res.artifact.completion_status != CompletionStatus.EMPTY_VERIFIED


def test_zero_row_ast_with_existing_values_reports_the_conflicting_constraint() -> None:
    """All values exist, yet the conjunction is empty: report which single constraint, when
    dropped, makes the query non-empty, so the model can re-read the question."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "root_filters": [{"prop": "name", "op": "=", "value": "NoiseOne"}],
        "hops": [{"src_var": "p", "rel_var": "r", "dst_var": "proj", "rel_type": "LEADS",
                  "direction": "OUT", "dst_label": "Project",
                  "dst_filters": [{"prop": "name", "op": "=", "value": "BridgeAlpha"}]}],
        "target_var": "p", "return_fields": ["p.name"],
    })
    assert res.ok and res.total_matched == 0
    notes = [n for n in res.extra_notes if "CONFLICT_DIAGNOSIS" in n]
    assert notes and "BridgeAlpha" in notes[0] and "NoiseOne" in notes[0]


def test_zero_count_is_diagnosed_like_zero_rows() -> None:
    """Live: COUNT over a phantom root filter returned [0] with no diagnosis."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "root_filters": [{"prop": "name", "op": "=", "value": "Alicia"}],
        "hops": [{"src_var": "p", "rel_var": "r", "dst_var": "proj", "rel_type": "LEADS",
                  "direction": "OUT", "dst_label": "Project"}],
        "target_var": "proj", "agg_fn": "COUNT", "agg_var": "proj",
        "return_fields": ["agg_value"],
    })
    assert res.ok
    assert any("ZERO_ROW_DIAGNOSIS" in n for n in res.extra_notes)


def test_aggregate_over_nothing_with_a_phantom_filter_is_not_an_answer() -> None:
    """Live: 'How many people died in the 2011 Al Hillah bombing?' -> SUM = 0 because the
    root name was misspelled; a COUNT/SUM over no rows is an empty claim, not an answer."""
    res = _run_script([
        _tool_call_step("AGGREGATE_PROJECT", {
            "root_var": "p", "root_label": "Person",
            "root_filters": [{"prop": "name", "op": "=", "value": "Alicia"}],
            "hops": [{"src_var": "p", "rel_var": "r", "dst_var": "proj", "rel_type": "LEADS",
                      "direction": "OUT", "dst_label": "Project"}],
            "target_var": "proj", "agg_fn": "COUNT", "agg_var": "proj",
            "return_fields": ["agg_value"], "clause_ids": ["c1", "c2"],
        }, call_id="1"),
        _tool_call_step("SUBMIT_WITNESS", {
            "target_handle": "s_1", "claimed_clause_ids": ["c1", "c2"]}, call_id="2"),
    ], "How many projects does Alicia lead?")
    assert res.verifier_rejections >= 1
    assert any("EMPTY_NOT_CERTIFIED" in d for d in res.trace.error_diagnostics)
