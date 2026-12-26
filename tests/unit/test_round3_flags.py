"""Round 3 flags (docs/round3_analysis.md).

- anchor_type_repair (Q1): an anchor clause whose only named node has another label gets that
  node pinned through an added SOFT anchor clause; HARD clauses are untouched.
- lean_submit (L1): SUBMIT_WITNESS's rationale / reasoning_summary / plan_revision are absent
  from its tool schema and from its Args line in the system prompt; still accepted when sent.
- submit_early_stop (L1b): same prompt; the streamed SUBMIT_WITNESS call is cut before the first
  of those keys (Regime B only).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import (
    _HAPPY_TOOL_SCRIPT,
    _make_diamond_components,
    _make_two_clause_plan,
)
from tests.unit.test_latency_group2 import _REQ, _answer
from witness_rag.agent.orchestrator import (
    _SUBMIT_EARLY_STOP,
    AgentBudgetConfig,
    WitnessAgentOrchestrator,
)
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseType,
    OperatorName,
)
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import (
    DeterministicMockLLMAdapter,
    OpenAICompatibleLLMAdapter,
    ToolArgEarlyStop,
    build_llm_cache_key,
    early_stop_cut,
    load_models_config,
)
from witness_rag.llm.parser import ToolCallParser
from witness_rag.operators.mention_linker import NameIndex
from witness_rag.operators.registry import OperatorRegistry
from witness_rag.runtime.experiment import PhaseAConfig


def _run_recording(script: list[dict[str, Any]], **budget: Any) -> tuple[Any, list[dict]]:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    inner = DeterministicMockLLMAdapter(script=script, model_id="mock-r3")
    calls: list[dict[str, Any]] = []

    class _Rec:
        model_id = "mock-r3"

        def generate(self, messages: Any, **kwargs: Any) -> Any:
            calls.append({"messages": [dict(m) for m in messages], **kwargs})
            return inner.generate(messages, **kwargs)

    orch = WitnessAgentOrchestrator(
        llm_adapter=_Rec(), executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(**budget),
    )
    return orch.run(_REQ, clause_plan=_make_two_clause_plan()), calls


def _submit_line(system_prompt: str) -> str:
    lines = system_prompt.splitlines()
    return next(ln for ln in lines if ln.strip().startswith("- SUBMIT_WITNESS"))


def _submit_props(call: dict[str, Any]) -> dict[str, Any]:
    tools = call.get("tools") or []
    fn = next(t["function"] for t in tools if t["function"]["name"] == "SUBMIT_WITNESS")
    return fn["parameters"]["properties"]


def test_lean_submit_hides_fields_from_schema_and_prompt() -> None:
    base, base_calls = _run_recording(_HAPPY_TOOL_SCRIPT, terse_submit=True)
    lean, lean_calls = _run_recording(_HAPPY_TOOL_SCRIPT, terse_submit=True, lean_submit=True)
    assert _answer(lean) == _answer(base)
    assert lean.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE

    sys_base = base_calls[0]["messages"][0]["content"]
    sys_lean = lean_calls[0]["messages"][0]["content"]
    assert "rationale" in _submit_line(sys_base) and "plan_revision" in _submit_line(sys_base)
    for hidden in ("rationale", "reasoning_summary", "plan_revision"):
        assert hidden not in _submit_line(sys_lean)
        assert hidden not in _submit_props(lean_calls[0])
    assert "target_handle" in _submit_line(sys_lean)
    assert "no plan_revision" in sys_lean and "no plan_revision" not in sys_base
    # Other operators keep plan_revision.
    expand = next(
        t["function"] for t in lean_calls[0]["tools"] if t["function"]["name"] == "TYPED_EXPAND"
    )
    assert "plan_revision" in expand["parameters"]["properties"]


def test_lean_submit_still_accepts_the_fields_when_sent() -> None:
    call = ToolCallParser(OperatorRegistry()).parse_response(
        content='<tool_call>{"name": "SUBMIT_WITNESS", "arguments": {"target_handle": "p_3", '
        '"rationale": "x", "plan_revision": {"reason": "done"}}}</tool_call>'
    )
    assert call.arguments["rationale"] == "x"


def test_round3_flags_default_off() -> None:
    assert legacy_budget().lean_submit is False
    cfg = PhaseAConfig.model_fields
    assert cfg["lean_submit"].default is False


# ---------------------------------------------------------------------------
# anchor_type_repair (Q1)
# ---------------------------------------------------------------------------
_INDEX = NameIndex.from_rows(
    [
        ("intellectual disability", ("disease",)),
        ("stomach", ("anatomy",)),
        ("zinc", ("drug", "exposure")),
        ("BRCA1", ("gene_protein",)),
    ]
)
_FAKE = SimpleNamespace(_link_names=_INDEX.link)


def _anchor_plan(role: str, desc: str) -> ClausePlan:
    return ClausePlan(
        clauses=(
            Clause(clause_id="c1", type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
                   target_role=role, description=desc),
            Clause(clause_id="c2", type=ClauseType.STRUCTURAL_REL, mode=ClauseMode.HARD,
                   target_role="gene_protein", description="Gene linked to the anchor."),
        )
    )


def _repairs(question: str, role: str, desc: str) -> list[Any]:
    return WitnessAgentOrchestrator._anchor_type_repairs(  # type: ignore[arg-type]
        _FAKE, question, _anchor_plan(role, desc)
    )


def test_repair_pins_the_named_node_of_another_label() -> None:
    q = "Which genes are linked to intellectual disability?"
    assert _repairs(q, "gene_protein", "Genes linked to intellectual disability") == [
        ("intellectual disability", "disease", ("c1",))
    ]


def test_no_repair_when_the_clause_label_matches_or_the_name_is_ambiguous() -> None:
    # Same label: the existing pre_ground_anchors path handles it.
    assert _repairs("Which genes interact with BRCA1?", "gene_protein", "BRCA1 gene") == []
    # Two labels for one name.
    zinc = "Genes responding to zinc"
    assert _repairs("Which genes respond to zinc?", "gene_protein", zinc) == []


def test_no_repair_inside_a_longer_noun_phrase() -> None:
    q = "Which disease causes stomach cramps?"
    assert _repairs(q, "disease", "Disease causing stomach cramps") == []
    q2 = "Which disease affects the upper stomach?"
    assert _repairs(q2, "disease", "Disease affecting the upper stomach") == []


def test_repair_adds_a_soft_anchor_clause_and_its_search() -> None:
    fake = SimpleNamespace(
        _link_names=_INDEX.link,
        _anchor_type_repairs=lambda q, p: WitnessAgentOrchestrator._anchor_type_repairs(
            _FAKE, q, p  # type: ignore[arg-type]
        ),
    )
    plan = _anchor_plan("gene_protein", "Genes linked to intellectual disability")
    new_plan, searches, notes = WitnessAgentOrchestrator._with_anchor_type_repairs(
        fake, "Which genes are linked to intellectual disability?", plan  # type: ignore[arg-type]
    )
    added = new_plan.clauses[-1]
    assert len(new_plan.clauses) == 3 and new_plan.clauses[:2] == plan.clauses  # HARD untouched
    assert (added.clause_id, added.type, added.mode, added.target_role) == (
        "c3", ClauseType.ANCHOR_ENTITY, ClauseMode.SOFT, "disease"
    )
    assert searches == [{
        "query_text": "intellectual disability", "mode": "exact_prop", "labels": ["disease"],
        "prop_filters": [{"prop": "name", "op": "=", "value": "intellectual disability"}],
        "k": 5, "clause_ids": ["c3"],
    }]
    assert notes and notes[0].startswith("ANCHOR_TYPE_REPAIR")
    # The search arguments are valid ANCHOR_SEARCH input.
    OperatorRegistry().validate_call(OperatorName.ANCHOR_SEARCH, searches[0])


def test_anchor_type_repair_defaults_off() -> None:
    assert legacy_budget().anchor_type_repair is False
    assert PhaseAConfig.model_fields["anchor_type_repair"].default is False


# ---------------------------------------------------------------------------
# submit_early_stop (L1b)
# ---------------------------------------------------------------------------
_STOP = ("rationale", "plan_revision", "reasoning_summary")


def test_early_stop_cut_finds_the_first_unused_top_level_key() -> None:
    head = '{"target_handle": "p_5", "claimed_clause_ids": ["c1", "c2"]'
    full = head + ', "rationale": "a, \\"b\\", c", "empty_verified": false}'
    at = early_stop_cut(full, _STOP)
    assert at == len(head)
    assert json.loads(full[:at] + "}") == {
        "target_handle": "p_5", "claimed_clause_ids": ["c1", "c2"]
    }
    # The key must be complete (closing quote and ':') before it counts.
    assert early_stop_cut(head + ', "ratio', _STOP) is None
    assert early_stop_cut(head + ', "rationale"', _STOP) is None
    assert early_stop_cut(head + ', "rationale":', _STOP) == len(head)


def test_early_stop_cut_ignores_nested_quoted_and_first_keys() -> None:
    assert early_stop_cut('{"rationale": "x", "target_handle": "p_1"}', _STOP) is None
    nested = '{"target_handle": "p_1", "spec": {"a": 1, "rationale": "x"}}'
    assert early_stop_cut(nested, _STOP) is None
    quoted = '{"target_handle": "p_1, \\"rationale\\": x", "answer_fields": ["name"]}'
    assert early_stop_cut(quoted, _STOP) is None
    later = '{"target_handle": "p_1", "answer_fields": ["name"], "plan_revision": {}}'
    assert json.loads(later[: early_stop_cut(later, _STOP)] + "}")["answer_fields"] == ["name"]


def _sse(*chunks: dict[str, Any]) -> bytes:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def _tool_chunks(name: str, pieces: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{
        "model": "m", "usage": {"prompt_tokens": 50, "completion_tokens": 1},
        "choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "call_x", "type": "function", "function": {"name": name}}]}}],
    }]
    for i, p in enumerate(pieces, start=2):
        out.append({
            "model": "m", "usage": {"prompt_tokens": 50, "completion_tokens": i},
            "choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": p}}]}}],
        })
    out.append({"model": "m", "usage": {"prompt_tokens": 50, "completion_tokens": 99},
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
    return out


def _stream_adapter(body: bytes, sent: list[dict[str, Any]]) -> OpenAICompatibleLLMAdapter:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    cfg = load_models_config(Path("configs/models.yaml"))
    return OpenAICompatibleLLMAdapter(
        cfg.get_profile("qwen3_14b_awq"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


_TOOLS = [{"type": "function", "function": {"name": "SUBMIT_WITNESS",
                                              "parameters": {"type": "object"}}}]
_EARLY = ToolArgEarlyStop(tool_names=("SUBMIT_WITNESS",), stop_keys=_STOP)


def test_streamed_submit_is_cut_before_the_rationale() -> None:
    pieces = ['{"target_handle": "p_5", ', '"claimed_clause_ids": ["c1"]', ', "rationale', '": "lo',
              'ng text"', ', "plan_revision": {}}']
    sent: list[dict[str, Any]] = []
    adapter = _stream_adapter(_sse(*_tool_chunks("SUBMIT_WITNESS", pieces)), sent)
    resp = adapter.generate([{"role": "user", "content": "q"}], tools=_TOOLS, early_stop=_EARLY)
    assert sent[0]["stream"] is True and sent[0]["stream_options"]["continuous_usage_stats"]
    call = resp.tool_calls[0]
    assert call["function"]["name"] == "SUBMIT_WITNESS"
    assert json.loads(call["function"]["arguments"]) == {
        "target_handle": "p_5", "claimed_clause_ids": ["c1"]
    }
    assert resp.finish_reason == "tool_calls"
    # Usage of the last chunk read (the 4th argument piece), not of the aborted remainder.
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens) == (50, 5)


def test_streamed_other_tool_is_kept_whole_and_bad_json_becomes_text() -> None:
    pieces = ['{"source_handle": "p_1", ', '"rationale": "x"}']
    sent: list[dict[str, Any]] = []
    adapter = _stream_adapter(_sse(*_tool_chunks("TYPED_EXPAND", pieces)), sent)
    resp = adapter.generate([{"role": "user", "content": "q"}], tools=_TOOLS, early_stop=_EARLY)
    assert json.loads(resp.tool_calls[0]["function"]["arguments"]) == {
        "source_handle": "p_1", "rationale": "x"
    }
    assert resp.finish_reason == "tool_calls" and resp.usage.completion_tokens == 99

    bad = _stream_adapter(_sse(*_tool_chunks("SUBMIT_WITNESS", ['{"target_handle": '])), [])
    resp = bad.generate([{"role": "user", "content": "q"}], tools=_TOOLS, early_stop=_EARLY)
    assert resp.tool_calls == () and "<tool_call>" in resp.content


def test_early_stop_changes_the_cache_key_only_when_set() -> None:
    kw: dict[str, Any] = {"model_id": "m", "messages": [{"role": "user", "content": "q"}]}
    assert build_llm_cache_key(**kw) == build_llm_cache_key(**kw, early_stop=None)
    assert build_llm_cache_key(**kw) != build_llm_cache_key(**kw, early_stop=_EARLY)


def test_orchestrator_asks_for_early_stop_only_in_regime_b_with_the_flag() -> None:
    _, off = _run_recording(_HAPPY_TOOL_SCRIPT)
    _, on = _run_recording(_HAPPY_TOOL_SCRIPT, submit_early_stop=True)
    assert all(c.get("early_stop") is None for c in off)
    agent_turns = [c for c in on if c.get("tools")]
    assert agent_turns and all(c["early_stop"] == _SUBMIT_EARLY_STOP for c in agent_turns)
    assert legacy_budget().submit_early_stop is False
    assert PhaseAConfig.model_fields["submit_early_stop"].default is False


def _run_early_stopped(empty_target: bool) -> tuple[Any, list[dict]]:
    """Mock that 'cuts' every SUBMIT when asked to; with `empty_target` the cut call names a
    handle without rows, so the orchestrator must decode the turn again in full."""
    client, executor, verifier, snapshot_id = _make_diamond_components()
    inner = DeterministicMockLLMAdapter(script=_HAPPY_TOOL_SCRIPT, model_id="mock-r3")
    calls: list[dict[str, Any]] = []
    stash: list[Any] = []

    class _Cut:
        model_id = "mock-r3"

        def generate(self, messages: Any, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            if stash and kwargs.get("early_stop") is None:
                return stash.pop()
            resp = inner.generate(messages, **kwargs)
            fn = resp.tool_calls[0]["function"] if resp.tool_calls else {}
            if kwargs.get("early_stop") is None or fn.get("name") != "SUBMIT_WITNESS":
                return resp
            args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else dict(
                fn["arguments"]
            )
            if empty_target:
                stash.append(resp)
                args["target_handle"] = "p_99"
            call = {**resp.tool_calls[0], "function": {**fn, "arguments": json.dumps(args)}}
            return resp.model_copy(update={"tool_calls": (call,), "early_stopped": True})

    orch = WitnessAgentOrchestrator(
        llm_adapter=_Cut(), executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(submit_early_stop=True),
    )
    return orch.run(_REQ, clause_plan=_make_two_clause_plan()), calls


def test_early_stopped_submit_on_a_target_with_rows_is_used_as_is() -> None:
    base, _ = _run_recording(_HAPPY_TOOL_SCRIPT)
    res, calls = _run_early_stopped(empty_target=False)
    assert _answer(res) == _answer(base)
    assert not any("SUBMIT_FULL_DECODE" in d for d in res.trace.error_diagnostics)
    assert all(c.get("early_stop") is not None for c in calls if c.get("tools"))


def test_early_stopped_submit_without_rows_is_decoded_again_in_full() -> None:
    base, _ = _run_recording(_HAPPY_TOOL_SCRIPT)
    res, calls = _run_early_stopped(empty_target=True)
    assert _answer(res) == _answer(base)
    assert any("SUBMIT_FULL_DECODE" in d and "'p_99'" in d for d in res.trace.error_diagnostics)
    agent = [c for c in calls if c.get("tools")]
    assert agent[-1].get("early_stop") is None and agent[-2].get("early_stop") is not None


# ---------------------------------------------------------------------------
# auto_submit_b (L2)
# ---------------------------------------------------------------------------


def _run_auto_b(labels: frozenset[str] | None, **budget: Any) -> tuple[Any, list[dict]]:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    inner = DeterministicMockLLMAdapter(script=_HAPPY_TOOL_SCRIPT, model_id="mock-r3")
    calls: list[dict[str, Any]] = []

    class _Rec:
        model_id = "mock-r3"

        def generate(self, messages: Any, **kwargs: Any) -> Any:
            calls.append({"messages": [dict(m) for m in messages], **kwargs})
            return inner.generate(messages, **kwargs)

    orch = WitnessAgentOrchestrator(
        llm_adapter=_Rec(), executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(**budget),
    )
    orch._answer_labels = lambda *a, **k: labels  # type: ignore[method-assign]
    return orch.run(_REQ, clause_plan=_make_two_clause_plan()), calls


def test_auto_submit_b_closes_on_the_first_verified_answer_pool() -> None:
    base, base_calls = _run_auto_b(frozenset({"Award"}))
    res, calls = _run_auto_b(frozenset({"Award"}), auto_submit_b=True)
    assert _answer(res) == _answer(base)
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert any(d.startswith("AUTO_SUBMIT_B: p_3 after TYPED_EXPAND")
               for d in res.trace.error_diagnostics)
    agent = [c for c in calls if c.get("tools")]
    assert len(agent) == len([c for c in base_calls if c.get("tools")]) - 1


def test_auto_submit_b_rejected_or_off_type_pools_change_nothing() -> None:
    # Person pool p_1 fails the verifier (c2 unmet); with no answer type nothing is tried.
    for labels in (frozenset({"Person"}), None):
        base, base_calls = _run_auto_b(labels)
        res, calls = _run_auto_b(labels, auto_submit_b=True)
        assert _answer(res) == _answer(base)
        assert [c["messages"] for c in calls] == [c["messages"] for c in base_calls]
        assert res.steps_used == base.steps_used
        assert not any("AUTO_SUBMIT_B" in d for d in res.trace.error_diagnostics)
    assert legacy_budget().auto_submit_b is False
    # Default since 2026-12-19; legacy_budget() keeps the pre-flip behaviour for scripted tests.
    assert PhaseAConfig.model_fields["auto_submit_b"].default is True
    assert AgentBudgetConfig().auto_submit_b is True


def test_verifier_dry_run_does_not_use_up_the_rejection_budget() -> None:
    from witness_rag.memory.workspace import Workspace
    from witness_rag.operators.executor import WitnessSubmissionPayload

    _, _, verifier, snapshot_id = _make_diamond_components()
    ws = Workspace(db_snapshot_id=snapshot_id)
    sub = WitnessSubmissionPayload(target_handle="p_9")
    kw = dict(request=_REQ, clause_plan=_make_two_clause_plan(), workspace=ws, submission=sub)
    for _ in range(5):
        fb = verifier.verify(**kw, count_rejection=False)
        assert not fb.accepted and fb.reason_code == "UNKNOWN_TARGET_HANDLE"
    assert verifier.rejections_used == 0
    verifier.verify(**kw)
    assert verifier.rejections_used == 1



# ---------------------------------------------------------------------------
# distinct_by_node (Q4)
# ---------------------------------------------------------------------------


def test_distinct_by_node_keeps_one_row_per_node_not_per_value() -> None:
    from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture
    from witness_rag.compiler.ast_compiler import (
        AggregatePlanSpec,
        AstCypherCompiler,
        TraversalHopSpec,
    )
    from witness_rag.contracts.cues import has_distinct_value_cue
    from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry

    fx = build_diamond_symmetric_fixture()
    comp = AstCypherCompiler(SchemaSymbolRegistry.from_manifest(fx.manifest))
    spec = AggregatePlanSpec(
        root_var="p", root_label="Person",
        hops=(TraversalHopSpec(src_var="p", rel_var="r0", dst_var="j", rel_type="LEADS",
                               dst_label="Project"),),
        target_var="p", return_fields=("j.name",), sort_by="j.name",
    )
    assert spec.distinct_rows == "value"
    assert "RETURN DISTINCT" in comp.compile_aggregate_project(spec).cypher
    node = comp.compile_aggregate_project(spec.model_copy(update={"distinct_rows": "node"}))
    # Distinct over the projected node only (not the root p), then project its name.
    assert "WITH DISTINCT j RETURN " in node.cypher.replace("`", "")
    assert "RETURN DISTINCT" not in node.cypher and "ORDER BY" in node.cypher
    # Aggregations are unchanged.
    agg = spec.model_copy(update={"return_fields": (), "agg_fn": "COUNT", "agg_var": "j",
                                  "sort_by": None})
    assert comp.compile_aggregate_project(agg).cypher == comp.compile_aggregate_project(
        agg.model_copy(update={"distinct_rows": "node"})).cypher
    assert has_distinct_value_cue("What are the unique genders of players ...?")
    assert not has_distinct_value_cue("What are the names of paintings by X?")
    assert legacy_budget().distinct_by_node is False
    # Default since 2026-12-19; legacy_budget() keeps the pre-flip behaviour for scripted tests.
    assert PhaseAConfig.model_fields["distinct_by_node"].default is True
    assert AgentBudgetConfig().distinct_by_node is True
