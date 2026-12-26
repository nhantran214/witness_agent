"""Round 8 Task 3: an exemplar is kept only if its tool arguments reproduce the gold rows."""

from __future__ import annotations

from typing import Any

from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture
from witness_rag.compiler.ast_compiler import AggregatePlanSpec, PropertyFilter
from witness_rag.exemplars.verify import bank_gate, verify_spec
from witness_rag.operators.executor import OperatorExecutor

_GOLD_CYPHER = "MATCH (n:Movie {name: 'Starlight'}) RETURN n.year"
_NAMES_CYPHER = "MATCH (n:Movie {name: 'Starlight'}) RETURN n.name"


def _executor(*, v4: bool = True) -> OperatorExecutor:
    fx = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
    ex = OperatorExecutor(client, client.registry, compiler=client.compiler)
    # The live repair flags, except distinct_by_node: its WITH DISTINCT form is beyond the
    # in-memory client (the CLI takes every flag from AgentBudgetConfig defaults).
    ex.ast_repair_v2 = ex.superlative_one = True
    ex.ast_repair_v3 = True
    ex.ast_repair_v4 = v4
    return ex


def _starlight(**extra: Any) -> AggregatePlanSpec:
    return AggregatePlanSpec(
        root_var="n", target_var="n", root_label="Movie",
        root_filters=(PropertyFilter(prop="name", value="Starlight"),), **extra,
    )


def test_verify_spec_true_when_rows_match() -> None:
    ok, note = verify_spec(
        _executor(), "When was Starlight released?",
        _starlight(return_fields=("n.year",)), [[2024]], _GOLD_CYPHER,
    )
    assert ok, note


def test_verify_spec_false_on_wrong_rows() -> None:
    ok, note = verify_spec(
        _executor(), "When was Starlight released?",
        _starlight(return_fields=("n.year",)), [[2022]], _GOLD_CYPHER,
    )
    assert not ok and note


def test_verify_spec_applies_default_repairs() -> None:
    """No return_fields + 'names of' is fixed by ast_repair_v4 (names_return), as live."""
    q = "What is the name of the movie called Starlight?"
    spec = _starlight()
    assert verify_spec(_executor(v4=True), q, spec, [["Starlight"]], _NAMES_CYPHER)[0]
    assert not verify_spec(_executor(v4=False), q, spec, [["Starlight"]], _NAMES_CYPHER)[0]


def test_verify_spec_does_not_reuse_results_across_questions() -> None:
    """The executor memo key ignores the question, but repairs read it: one executor serves
    the whole bank build, so a result cached for one question must not answer another."""
    ex, spec = _executor(), _starlight()
    assert not verify_spec(ex, "Which movie is Starlight?", spec, [["Starlight"]],
                           _NAMES_CYPHER)[0]
    assert verify_spec(ex, "What is the name of the movie called Starlight?", spec,
                       [["Starlight"]], _NAMES_CYPHER)[0]


def _stats(rate: float, *, missing: int = 0) -> dict[str, Any]:
    pairs = {f"m{i}|r{i}": {"total": 10, "verified": 0 if i < missing else 7} for i in range(5)}
    return {"total": 1000, "verified": round(1000 * rate), "pairs": pairs}


def test_bank_gate() -> None:
    assert not bank_gate(_stats(0.69))
    assert bank_gate(_stats(0.70))
    assert not bank_gate(_stats(0.90, missing=1))


def test_verify_spec_accepts_order_only_differences_of_the_gold_sort() -> None:
    """The AST's sort key and direction are copied from the gold ORDER BY, so rows that match
    as a multiset but differ in order differ only among ties / plan order (live: 0/6 of
    basic_(n)-(m0)|n_order_by verified on art, tied creation years)."""
    spec = AggregatePlanSpec(root_var="n", target_var="n", root_label="Movie",
                             return_fields=("n.name",), sort_by="n.year", sort_dir="ASC")
    gold_cypher = "MATCH (n:Movie) RETURN n.name ORDER BY n.year ASC"
    ok, note = verify_spec(_executor(), "List the movies by year.", spec,
                           [["Echoes"], ["Starlight"]], gold_cypher)
    assert ok and "order" in note
    assert not verify_spec(_executor(), "List the movies by year.", spec,
                           [["Echoes"], ["Nope"]], gold_cypher)[0]
