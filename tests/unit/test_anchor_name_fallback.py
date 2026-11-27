"""ANCHOR_SEARCH(exact_prop) must not dead-end on a name the graph spells differently.

STaRK-PRIME val iter18: 7 trajectories ended EMPTY after exact name searches returned 0 rows
('Citrin deficiency' vs 'citrin deficiency', 'Nitric Oxide Synthase 3' vs NOS3), and the 14B
model repeated the identical call up to 10 times (46 memoized no-ops); one search AND-ed two
`name =` filters ('A2M' and 'PDGFRB'), which no node can satisfy.
"""

from __future__ import annotations

from typing import Any

from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture
from witness_rag.contracts.clauses import OutputMode
from witness_rag.memory.workspace import Workspace
from witness_rag.operators import OperatorExecutor


def _run(prop_filters: list[dict[str, Any]], k: int = 1) -> tuple[Any, Workspace]:
    fx = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
    ex = OperatorExecutor(client, client.registry, compiler=client.compiler,
                          output_mode=OutputMode.RANKED_ENTITIES)
    ws = Workspace(db_snapshot_id=fx.manifest.db_snapshot_id)
    res = ex.execute("ANCHOR_SEARCH", {"mode": "exact_prop", "labels": ["Person"], "k": k,
                                       "prop_filters": prop_filters, "clause_ids": ["c1"]}, ws)
    return res, res.workspace


def _names(res: Any) -> list[str]:
    return [e.display_name for e in res.workspace.get_pool(res.output_handle).entries]


def test_case_variant_name_resolves_to_the_exact_node_and_pins_it() -> None:
    res, ws = _run([{"prop": "name", "op": "=", "value": "alice"}])
    assert res.ok and _names(res) == ["Alice"]
    assert [p.canonical_name for p in ws.witness_ledger.pinned_entities] == ["Alice"]
    assert "alice" in res.observation_text and "name search" in res.observation_text


def test_two_equalities_on_one_property_mean_either_value() -> None:
    res, _ = _run([{"prop": "name", "op": "=", "value": "Alice"},
                   {"prop": "name", "op": "=", "value": "NoiseOne"}], k=5)
    assert sorted(_names(res)) == ["Alice", "NoiseOne"]
    assert "IN" in res.observation_text


def test_exact_match_keeps_the_plain_exact_behaviour() -> None:
    res, ws = _run([{"prop": "name", "op": "=", "value": "Alice"}])
    assert _names(res) == ["Alice"]
    assert "name search" not in res.observation_text
    assert len(ws.witness_ledger.pinned_entities) == 1


def test_unknown_name_returns_closest_names_with_a_note_instead_of_nothing() -> None:
    res, ws = _run([{"prop": "name", "op": "=", "value": "Alice Smith"}], k=1)
    assert res.ok
    assert "Alice" in _names(res), "closest-name candidates expected"
    assert "exactly" in res.observation_text and "closest names" in res.observation_text
