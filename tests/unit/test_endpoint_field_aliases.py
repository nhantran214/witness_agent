"""The far end of a relationship may be named `target_*` or `dst_*` in any tool call.

TYPED_EXPAND calls it `target_label` / `target_filters`, a hop of AGGREGATE_PROJECT `dst_label` /
`dst_filters`. gpt-oss-20b mixes them up in most CypherBench calls (docs/round11_notes.md); the
parser renames the field to the one the operator's schema declares, whatever LLM wrote it.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from witness_rag.agent.orchestrator import AgentBudgetConfig
from witness_rag.llm.parser import ParsedToolCall, ToolCallParseError, ToolCallParser
from witness_rag.operators.registry import OperatorRegistry

_NAME = [{"prop": "name", "op": "=", "value": "Tokyo National Museum"}]


def _parse(name: str, args: dict[str, Any], *, aliases: bool = True) -> ParsedToolCall:
    parser = ToolCallParser(OperatorRegistry(), endpoint_aliases=aliases)
    return parser.parse_tool_call({"name": name, "arguments": args})


def _hop(**kw: Any) -> dict[str, Any]:
    return {"src_var": "n0", "rel_var": "r1", "dst_var": "n1", "rel_type": "displayedAt", **kw}


def _aggregate(hop: dict[str, Any]) -> dict[str, Any]:
    return {"root_label": "Painting", "hops": [hop], "agg_fn": "COUNT"}


def test_hop_with_target_names_equals_the_dst_call() -> None:
    renamed = _parse(
        "AGGREGATE_PROJECT", _aggregate(_hop(target_label="Museum", target_filters=_NAME)))
    canonical = _parse(
        "AGGREGATE_PROJECT", _aggregate(_hop(dst_label="Museum", dst_filters=_NAME)))
    assert renamed.arguments == canonical.arguments
    assert renamed.raw_arguments == canonical.raw_arguments  # history shows the schema's names
    assert renamed.fields_renamed == 2 and canonical.fields_renamed == 0


@pytest.mark.parametrize(
    ("op", "key"), [("AGGREGATE_PROJECT", "plan_spec"), ("SUBMIT_WITNESS", "compiled_plan_spec")]
)
def test_hops_inside_a_nested_plan(op: str, key: str) -> None:
    call = _parse(op, {key: _aggregate(_hop(target_label="Museum", target_filters=_NAME))})
    (hop,) = call.arguments[key]["hops"]
    assert hop["dst_label"] == "Museum"
    assert hop["dst_filters"][0]["value"] == "Tokyo National Museum"


def test_typed_expand_accepts_the_dst_names() -> None:
    call = _parse("TYPED_EXPAND", {"source_handle": "p_1", "rel_type": "displayedAt",
                                   "dst_label": "Museum", "dst_filters": _NAME})
    assert call.arguments["target_label"] == "Museum"
    assert call.arguments["target_filters"][0]["prop"] == "name"


@pytest.mark.parametrize("empty", [None, "", []])
def test_an_empty_duplicate_never_hides_the_value(empty: Any) -> None:
    for hop in (_hop(dst_label=empty, target_label="Museum"),
                _hop(dst_label="Museum", target_label=empty)):
        call = _parse("AGGREGATE_PROJECT", _aggregate(hop))
        assert call.arguments["hops"][0]["dst_label"] == "Museum"


def test_equal_duplicates_are_merged() -> None:
    call = _parse("AGGREGATE_PROJECT",
                  _aggregate(_hop(dst_label="Museum", target_label="Museum")))
    assert call.arguments["hops"][0]["dst_label"] == "Museum"


def test_contradicting_duplicates_are_still_rejected() -> None:
    with pytest.raises(ToolCallParseError, match="target_label"):
        _parse("AGGREGATE_PROJECT", _aggregate(_hop(dst_label="Museum", target_label="Artist")))


def test_other_unknown_or_missing_fields_are_still_rejected() -> None:
    with pytest.raises(ToolCallParseError, match="colour"):
        _parse("AGGREGATE_PROJECT", _aggregate(_hop(target_label="Museum", colour="red")))
    hop = _hop(target_label="Museum")
    del hop["dst_var"]
    with pytest.raises(ToolCallParseError, match="dst_var") as exc:
        _parse("AGGREGATE_PROJECT", _aggregate(hop))
    assert "target_label" not in str(exc.value)  # the repair turn only asks for what is missing


def test_malformed_hops_reach_the_schema_error() -> None:
    for hops in ("n0-r1-n1", [1, "x"], None, {"rel_type": "x"}):
        with pytest.raises(ToolCallParseError) as exc:
            _parse("AGGREGATE_PROJECT", {"root_label": "Painting", "hops": hops})
        assert exc.value.error_code == "SCHEMA_VALIDATION_ERROR"


def test_the_raw_call_is_not_mutated() -> None:
    raw = {"name": "AGGREGATE_PROJECT", "arguments": _aggregate(_hop(target_label="Museum"))}
    before = copy.deepcopy(raw)
    ToolCallParser(OperatorRegistry(), endpoint_aliases=True).parse_tool_call(raw)
    assert raw == before


def test_flag_off_rejects_and_the_agent_default_is_on() -> None:
    with pytest.raises(ToolCallParseError, match="target_label"):
        _parse("AGGREGATE_PROJECT", _aggregate(_hop(target_label="Museum")), aliases=False)
    assert AgentBudgetConfig().endpoint_aliases is True


def test_alias_saves_the_repair_turn_in_a_run() -> None:
    from tests.unit.test_latency_group4 import _HAPPY_TOOL_SCRIPT, _answer, _run

    wrong = copy.deepcopy(_HAPPY_TOOL_SCRIPT[1])
    fn = wrong["tool_calls"][0]["function"]
    args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
    assert fn["name"] == "TYPED_EXPAND"
    args["dst_label"] = args.pop("target_label")
    fn["arguments"] = json.dumps(args)
    script = [_HAPPY_TOOL_SCRIPT[0], wrong, *_HAPPY_TOOL_SCRIPT[1:]]
    off, _ = _run(script)
    on, _ = _run(script, endpoint_aliases=True)
    assert _answer(on) == _answer(off)
    assert any(d.startswith("PARSE_ERROR") for d in off.trace.error_diagnostics)
    assert not any(d.startswith("PARSE_ERROR") for d in on.trace.error_diagnostics)
    assert "FIELDS_RENAMED: 1 field(s)" in on.trace.error_diagnostics
