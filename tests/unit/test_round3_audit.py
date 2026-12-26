"""Round 3 P1: Regime A minimality audit checks single-derivation minimality per output row.

Regression for a CypherBench dev query ("attacks that used the same weapon as X"): two answer
rows share the weapon node and the country node, so the union of their (minimal) derivations
contains a cycle. The old union-wide cycle heuristic flagged it as a non-minimal witness.
"""

from __future__ import annotations

from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseStatus,
    ClauseType,
)
from witness_rag.contracts.witness import WitnessEdge, WitnessNode, WitnessSubgraph
from witness_rag.witness.minimality_audit import audit_witness_minimality
from witness_rag.witness.regime_a import (
    Phase1RegimeAPayload,
    RowDerivation,
    close_regime_a_offline,
    row_derivation_edge_sets,
)


def _node(eid: str, label: str) -> WitnessNode:
    return WitnessNode(
        element_id=eid, domain_id=eid, labels=(label,), projected_props={"name": eid}
    )


def _edge(eid: str, src: str, tgt: str, rel: str) -> WitnessEdge:
    return WitnessEdge(edge_id=eid, src=src, tgt=tgt, rel_type=rel)


PLAN = ClausePlan(
    clauses=(
        Clause(
            clause_id="c1",
            type=ClauseType.ANCHOR_ENTITY,
            mode=ClauseMode.HARD,
            target_role="TerroristAttack",
            description="The anchor attack is named.",
            status=ClauseStatus.GROUNDED,
        ),
        Clause(
            clause_id="c2",
            type=ClauseType.STRUCTURAL_REL,
            mode=ClauseMode.HARD,
            target_role="TerroristAttack",
            description="Attacks that used the same weapon and occurred in a country.",
            status=ClauseStatus.GROUNDED,
        ),
    )
)

NODES = (
    _node("A", "TerroristAttack"),  # anchor
    _node("W", "Weapon"),
    _node("W2", "Weapon"),
    _node("X1", "TerroristAttack"),
    _node("X2", "TerroristAttack"),
    _node("C", "Country"),  # shared by both answers
)
EDGES = (
    _edge("e_aw", "A", "W", "employs"),
    _edge("e_wx1", "W", "X1", "employs"),
    _edge("e_wx2", "W", "X2", "employs"),
    _edge("e_x1c", "X1", "C", "occursIn"),
    _edge("e_x2c", "X2", "C", "occursIn"),
    # second weapon shared by A and X1: an alternative derivation of row X1
    _edge("e_aw2", "A", "W2", "employs"),
    _edge("e_w2x1", "W2", "X1", "employs"),
)


def _drv(i: int, row: str, edges: tuple[str, ...], nodes: tuple[str, ...]) -> RowDerivation:
    return RowDerivation(
        row_index=i,
        output_row={"name": row},
        node_element_ids=nodes,
        edge_ids=edges,
        clause_ids=("c1", "c2"),
    )


def _payload(with_alternative: bool) -> Phase1RegimeAPayload:
    derivations = [
        _drv(0, "X1", ("e_aw", "e_wx1", "e_x1c"), ("A", "W", "X1", "C")),
        _drv(1, "X2", ("e_aw", "e_wx2", "e_x2c"), ("A", "W", "X2", "C")),
    ]
    if with_alternative:
        # Same row X1 through W2: same size; the closure must keep exactly one of the two.
        derivations.append(_drv(2, "X1", ("e_aw2", "e_w2x1", "e_x1c"), ("A", "W2", "X1", "C")))
    return Phase1RegimeAPayload(
        compiled_psjs_cypher="MATCH ... RETURN DISTINCT same_attack.name",
        uses_distinct=True,
        exact_rows=({"name": "X1"}, {"name": "X2"}),
        columns=("name",),
        derivations=tuple(derivations),
        captured_nodes=NODES,
        captured_edges=EDGES,
        clause_node_map={"c1": ("A",), "c2": ("X1", "X2", "W", "W2", "C")},
        clause_edge_map={"c1": (), "c2": tuple(e.edge_id for e in EDGES)},
        clause_prop_map={"c1": ("name",), "c2": ("name",)},
        trace_node_ids=tuple(n.element_id for n in NODES),
        trace_edge_ids=tuple(e.edge_id for e in EDGES),
    )


def test_rows_sharing_two_nodes_pass_the_audit() -> None:
    art = close_regime_a_offline(
        trace_id="t", db_snapshot_id="s", clause_plan=PLAN, phase1=_payload(False)
    )
    kept = {e.edge_id for e in art.witness_subgraph.edges}
    assert kept == {"e_aw", "e_wx1", "e_wx2", "e_x1c", "e_x2c"}  # union has a cycle W-X1-C-X2
    assert art.minimality_audit.passed is True


def test_union_wide_heuristic_still_flags_the_cycle_without_row_derivations() -> None:
    art = close_regime_a_offline(
        trace_id="t", db_snapshot_id="s", clause_plan=PLAN, phase1=_payload(False)
    )
    report = audit_witness_minimality(
        witness_subgraph=art.witness_subgraph,
        clause_plan=PLAN,
        clause_proofs=art.clause_proofs,
        allow_multiple_derivations=False,
    )
    assert any("[cycle]" in v for v in report.violations)


def test_closure_keeps_one_derivation_per_row_and_passes() -> None:
    payload = _payload(True)
    sets = row_derivation_edge_sets(payload)
    assert len(sets) == 2  # one per distinct row, not per derivation
    art = close_regime_a_offline(trace_id="t", db_snapshot_id="s", clause_plan=PLAN, phase1=payload)
    kept = {e.edge_id for e in art.witness_subgraph.edges}
    assert not ({"e_wx1", "e_w2x1"} <= kept)  # never both derivations of X1
    assert art.minimality_audit.passed is True


def test_edge_outside_every_kept_derivation_is_still_flagged() -> None:
    payload = _payload(True)
    art = close_regime_a_offline(trace_id="t", db_snapshot_id="s", clause_plan=PLAN, phase1=payload)
    kept_ids = {e.edge_id for e in art.witness_subgraph.edges}
    extra = next(e for e in EDGES if e.edge_id in {"e_aw2", "e_w2x1"} - kept_ids)
    kept_nodes = {n.element_id for n in art.witness_subgraph.nodes}
    padded = WitnessSubgraph(
        nodes=art.witness_subgraph.nodes
        + tuple(n for n in NODES if n.element_id in {extra.src, extra.tgt} - kept_nodes),
        edges=art.witness_subgraph.edges + (extra,),
    )
    report = audit_witness_minimality(
        witness_subgraph=padded,
        clause_plan=PLAN,
        clause_proofs=art.clause_proofs,
        row_derivation_edge_sets=row_derivation_edge_sets(payload),
    )
    assert report.passed is False
    assert any("[cycle]" in v and extra.edge_id in v for v in report.violations)
