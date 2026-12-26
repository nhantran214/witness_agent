"""Ablation switches for the paper's component table. Every default is the full system."""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import _make_diamond_components
from tests.unit.test_round3_flags import _HAPPY_TOOL_SCRIPT, _run_auto_b, _run_recording
from tests.unit.test_round4_flags import _hop, _run
from tests.unit.test_tier2_rerank import _CANDS
from witness_rag.agent.orchestrator import AgentBudgetConfig
from witness_rag.contracts.clauses import OperatorName
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.runtime.experiment import PhaseAConfig
from witness_rag.witness.witness_rank import build_listwise_rerank_prompt


def test_defaults_are_the_full_system() -> None:
    full = {"verifier_gate": True, "ast_repair": True, "disabled_operators": (),
            "tier2_view": "witness", "reciprocity_lock": True}
    for name, value in full.items():
        assert getattr(AgentBudgetConfig(), name) == value
        assert PhaseAConfig.model_fields[name].default == value


def _early_submit() -> list[dict[str, Any]]:
    """Submit the first (Person) pool, which leaves clause c2 unmet."""
    submit = _HAPPY_TOOL_SCRIPT[-1]
    first = _HAPPY_TOOL_SCRIPT[0]
    early = json.loads(json.dumps(submit).replace("p_3", "p_1"))
    return [first, early, *_HAPPY_TOOL_SCRIPT[1:]]


def test_without_the_gate_the_first_submission_is_the_answer() -> None:
    gated, gated_calls = _run_recording(_early_submit())
    free, free_calls = _run_recording(_early_submit(), verifier_gate=False)
    assert any(d.startswith("VERIFIER_REJECTED") for d in gated.trace.error_diagnostics)
    assert not any(d.startswith("VERIFIER_REJECTED") for d in free.trace.error_diagnostics)
    assert any(d.startswith("GATE_OFF") for d in free.trace.error_diagnostics)
    assert free.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert len(free_calls) < len(gated_calls)


def test_without_the_gate_there_is_no_early_stop_on_ranked_pools() -> None:
    res, _ = _run_auto_b(frozenset({"Award"}), auto_submit_b=True, verifier_gate=False)
    assert not any("AUTO_SUBMIT_B" in d for d in res.trace.error_diagnostics)


def test_disabled_operators_leave_the_prompt_and_the_tools() -> None:
    _, calls = _run_recording(_HAPPY_TOOL_SCRIPT, disabled_operators=("PATTERN_INTERSECT",))
    turn = next(c for c in calls if c.get("tools"))
    assert "PATTERN_INTERSECT" not in {t["function"]["name"] for t in turn["tools"]}
    assert "PATTERN_INTERSECT" not in turn["messages"][0]["content"]
    with pytest.raises(ValueError, match="SUBMIT_WITNESS"):
        legacy_budget(disabled_operators=("SUBMIT_WITNESS",))


def test_ast_repair_off_runs_the_query_as_written(monkeypatch: pytest.MonkeyPatch) -> None:
    args = {"root_var": "p", "root_label": "Person",
            "hops": [_hop("p", "x", "role", "Role")],
            "target_var": "p", "return_fields": ["p.name", "x.name"]}
    assert _run(args, v2=True).ok
    from witness_rag.operators.executor import OperatorExecutor

    init = OperatorExecutor.__init__

    def off(self: Any, *a: Any, **k: Any) -> None:
        init(self, *a, **k)
        self.ast_repair = False

    monkeypatch.setattr(OperatorExecutor, "__init__", off)
    res = _run(args, v2=True)
    assert not res.ok
    assert res.repair_suggestions or res.repair_hint  # the agent still gets the schema error


def test_node_view_hides_relations_and_clause_evidence() -> None:
    kw: dict[str, Any] = {"query": "q", "candidates": _CANDS, "clause_descriptions": {"c1": "x"}}
    full, _, _ = build_listwise_rerank_prompt(**kw)
    node, _, eids = build_listwise_rerank_prompt(**kw, view="node")
    assert "relations:" in full and "graph evidence" in full
    assert "relations:" not in node and "graph evidence" not in node
    assert eids == ("4:s:d1", "4:s:d2")


def test_trace_view_shows_the_trace_and_no_witness_and_keeps_the_budget() -> None:
    from witness_rag.operators.observation import count_tokens

    prompt, _, _ = build_listwise_rerank_prompt(
        query="q", candidates=_CANDS, view="trace", trace_text="STEP one " * 5000,
        max_prompt_tokens=2000,
    )
    assert "STEP one" in prompt and "relations:" not in prompt
    assert "[1]" in prompt and "[2]" in prompt
    assert count_tokens(prompt) <= 2000


def test_reciprocity_lock_off_matches_both_directions() -> None:
    client, _, _, _ = _make_diamond_components()
    reg = client.registry
    rel, src, dst = next(
        (t.rel_type, t.src_label, t.dst_label) for t in reg.profile.relation_profiles
    )
    reciprocal = [
        t.model_copy(update={"reciprocity": 1.0}) if t.rel_type == rel else t
        for t in reg.profile.relation_profiles
    ]
    reg = type(reg)(reg.profile.model_copy(update={"relation_profiles": tuple(reciprocal)}))
    assert reg.infer_direction(
        rel, src_label=src, dst_label=dst, requested="BOTH"
    ).reciprocity_mode == "FORCE_OUT"
    reg.reciprocity_lock = False
    off = reg.infer_direction(
        rel, src_label=src, dst_label=dst, requested="BOTH"
    )
    assert (off.direction, off.reciprocity_mode) == ("BOTH", "DIRECTED")
    assert OperatorName.PATTERN_INTERSECT.value == "PATTERN_INTERSECT"
