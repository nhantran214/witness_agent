"""Answer shaping: the final EXACT_TABLE keeps only the columns the question asks for.

iter12: 5 verified-but-wrong CypherBench answers carried the sort/filter column next to the
asked one ('the attack ... with the fewest injuries' -> name AND injuries), and 4 budget
fallbacks returned (domain_id, name) pools where 'names and dates' were asked.
"""

from __future__ import annotations

import json
from typing import Any

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import (
    _COMPILE_FIRST_SCRIPT,
    _make_diamond_components,
    _make_two_clause_plan,
    _RecordingAdapter,
)
from witness_rag.agent.answer_shaper import AnswerShaper, parse_shaping_choice
from witness_rag.agent.orchestrator import WitnessAgentOrchestrator
from witness_rag.contracts.trace import OutputMode, QueryRequest
from witness_rag.llm.adapter import DeterministicMockLLMAdapter

_ROWS = (
    {"n0_name": "Starlight", "n0_year": 2024},
    {"n0_name": "Echoes", "n0_year": 2022},
)


def _shaper(*replies: str) -> tuple[AnswerShaper, DeterministicMockLLMAdapter]:
    adapter = DeterministicMockLLMAdapter(script=list(replies), model_id="mock-shape")
    return AnswerShaper(adapter, db_snapshot_id="s"), adapter


def _choice(columns: list[str], distinct: bool = False) -> str:
    return json.dumps({"columns": columns, "distinct": distinct})


def test_parse_choice_keeps_known_columns_in_the_given_order() -> None:
    assert parse_shaping_choice(_choice(["n0_year", "n0_name"]), ("n0_name", "n0_year")) == (
        ("n0_year", "n0_name"), False,
    )
    assert parse_shaping_choice("no json", ("a",)) is None
    assert parse_shaping_choice(_choice(["ghost"]), ("a",)) is None
    assert parse_shaping_choice(_choice([]), ("a",)) is None


def test_sort_only_column_is_dropped() -> None:
    shaper, _ = _shaper(_choice(["n0_name"]))
    out = shaper.shape("Which movie is the most recent?", ("n0_name", "n0_year"), _ROWS)
    assert out.rows == ({"n0_name": "Starlight"}, {"n0_name": "Echoes"})
    assert out.columns == ("n0_name",)
    assert out.note is not None and "n0_year" in out.note


def test_value_question_keeps_only_the_value() -> None:
    shaper, _ = _shaper(_choice(["n0_year"]))
    out = shaper.shape("What is the earliest year of a movie?", ("n0_name", "n0_year"),
                       _ROWS[1:])
    assert out.rows == ({"n0_year": 2022},)


def test_invalid_choice_keeps_the_table_unchanged() -> None:
    shaper, _ = _shaper("I think the name")
    out = shaper.shape("Which movie is the most recent?", ("n0_name", "n0_year"), _ROWS)
    assert out.rows == _ROWS and out.note is None


def test_single_column_table_needs_no_llm_call() -> None:
    shaper, adapter = _shaper(_choice(["x"]))
    rows = ({"g": "male"}, {"g": "male"}, {"g": "female"})
    out = shaper.shape("What are the genders of the directors?", ("g",), rows)
    assert out.rows == rows and adapter.calls == []


def test_unique_values_of_one_column_are_deduplicated_without_llm() -> None:
    shaper, adapter = _shaper(_choice(["x"]))
    rows = ({"g": "male"}, {"g": "male"}, {"g": "female"})
    out = shaper.shape("What are the unique genders of the directors?", ("g",), rows)
    assert out.rows == ({"g": "male"}, {"g": "female"}) and adapter.calls == []


def test_unique_values_of_a_list_property_are_flattened() -> None:
    """Gold: `UNWIND n.locations AS prop RETURN DISTINCT prop`."""
    shaper, _ = _shaper(_choice(["n0_locations"], distinct=True))
    rows = ({"n0_name": "a", "n0_locations": ["X", "Y"]},
            {"n0_name": "b", "n0_locations": ["Y"]})
    out = shaper.shape("What are the unique locations of the attacks?",
                       ("n0_name", "n0_locations"), rows)
    assert out.rows == ({"n0_locations": "X"}, {"n0_locations": "Y"})


def _shaping_orchestrator(script: list[Any]) -> WitnessAgentOrchestrator:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    rec = _RecordingAdapter(DeterministicMockLLMAdapter(script=script, model_id="mock-cf"))
    return WitnessAgentOrchestrator(
        llm_adapter=rec, executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=10, regime_a_compile_first=True,
                                 answer_shaping=True),
    )


def test_orchestrator_shapes_the_verified_table() -> None:
    script = json.loads(json.dumps(_COMPILE_FIRST_SCRIPT))
    fn = script[0]["tool_calls"][0]["function"]
    args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
    args["return_fields"] = ["project.name", "project.status"]
    fn["arguments"] = json.dumps(args)
    orch = _shaping_orchestrator([*script, _choice(["project_name"])])
    req = QueryRequest(query_id="q", query="Which projects does Alice lead?",
                       output_mode=OutputMode.EXACT_TABLE)
    res = orch.run(req, clause_plan=_make_two_clause_plan())
    agg = res.artifact.clause_proofs.aggregate_results
    assert agg is not None
    assert {tuple(r) for r in agg.rows} == {("project_name",)}, agg.rows
    assert any("ANSWER_SHAPING" in d for d in res.trace.error_diagnostics)


def test_pool_rows_lose_the_internal_domain_id_column() -> None:
    orch = _shaping_orchestrator([])
    cols, rows = orch._pool_rows_with_properties(
        ({"domain_id": "a1", "name": "Alice"}, {"domain_id": "n1", "name": "NoiseOne"})
    )
    assert cols == ("name",)
    assert rows == ({"name": "Alice"}, {"name": "NoiseOne"})


def test_unwinding_a_missing_list_adds_no_row() -> None:
    """Cypher `UNWIND null` yields nothing; a node without locations adds no None row."""
    shaper, _ = _shaper(_choice(["n0_locations"], distinct=True))
    rows = ({"n0_name": "a", "n0_locations": ["X"]}, {"n0_name": "b", "n0_locations": None},
            {"n0_name": "c", "n0_locations": []})
    out = shaper.shape("What are the unique locations of the attacks?",
                       ("n0_name", "n0_locations"), rows)
    assert out.rows == ({"n0_locations": "X"},)
