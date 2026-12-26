"""RANKED_ENTITIES answers must be of the node type the question asks for.

STaRK-PRIME val iter19: 42 of the 168 misses returned the wrong node type ('Which drug ...'
answered with gene_protein or anatomy nodes), 30 of them as VERIFIED_COMPLETE: the verifier
checks the clauses, never that the submitted pool holds the asked-for kind of entity.
One constrained LLM call reads the answer type; the closure keeps only candidates of that
type, or relaxes to the trajectory's pools of that type, or searches that type by the
question, and any switch is reported as PARTIAL_RELAXED.
"""

from __future__ import annotations

import json
from typing import Any

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import (
    _anchor_alice_args,
    _make_diamond_components,
    _tool_call_step,
)
from witness_rag.agent.answer_type import parse_answer_labels
from witness_rag.agent.orchestrator import WitnessAgentOrchestrator
from witness_rag.contracts.clauses import Clause, ClauseMode, ClausePlan, ClauseType
from witness_rag.contracts.trace import OutputMode, QueryRequest
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import DeterministicMockLLMAdapter

_QUESTION = "Which projects led by Alice won an award?"


def _plan() -> ClausePlan:
    return ClausePlan(clauses=(
        Clause(clause_id="c1", type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
               target_role="person", description="Person named Alice"),
        Clause(clause_id="c2", type=ClauseType.STRUCTURAL_REL, mode=ClauseMode.HARD,
               target_role="project", description="Projects led by Alice"),
        Clause(clause_id="c3", type=ClauseType.STRUCTURAL_REL, mode=ClauseMode.HARD,
               target_role="project", description="Projects that won an award"),
    ))


def _award_submission_script() -> list[dict[str, Any]]:
    """Alice -> her projects (p_2) -> their awards (p_3); the award pool is submitted."""
    return [
        _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"])),
        _tool_call_step("TYPED_EXPAND", {"source_handle": "p_1", "rel_type": "LEADS",
                                         "direction": "OUT", "target_label": "Project",
                                         "clause_ids": ["c2"]}, call_id="call_2"),
        _tool_call_step("TYPED_EXPAND", {"source_handle": "p_2", "rel_type": "WON",
                                         "direction": "OUT", "target_label": "Award",
                                         "clause_ids": ["c3"]}, call_id="call_3"),
        _tool_call_step("SUBMIT_WITNESS", {"target_handle": "p_3",
                                           "claimed_clause_ids": ["c1", "c2", "c3"]},
                        call_id="call_4"),
    ]


def _answer_type(*labels: str) -> dict[str, Any]:
    return {"content": json.dumps({"answer_labels": list(labels)})}


def _run(script: list[dict[str, Any]], question: str = _QUESTION, **budget: Any) -> Any:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    llm = DeterministicMockLLMAdapter(script=script, model_id="mock-type")
    orch = WitnessAgentOrchestrator(
        llm_adapter=llm, executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=8, **budget),
    )
    res = orch.run(QueryRequest(query_id="q", query=question,
                                output_mode=OutputMode.RANKED_ENTITIES),
                   clause_plan=_plan())
    return res, llm


def _ranked(res: Any) -> list[str]:
    return [c.domain_id for c in res.artifact.ranked_candidates]


def _labels_of(res: Any) -> set[str]:
    return {lbl for c in res.artifact.ranked_candidates for n in c.witness_slice.nodes
            if n.domain_id == c.domain_id for lbl in n.labels}


def test_wrong_type_submission_switches_to_the_pool_of_the_asked_type() -> None:
    res, _ = _run([*_award_submission_script(), _answer_type("Project")],
                  answer_type_guard=True)
    art = res.artifact
    assert art.completion_status == CompletionStatus.PARTIAL_RELAXED
    assert set(_ranked(res)) == {"b1", "b2", "n3"}
    assert art.clause_proofs.unverified_clauses


def test_matching_type_keeps_the_verified_answer() -> None:
    res, _ = _run([*_award_submission_script(), _answer_type("Award")],
                  answer_type_guard=True)
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert _ranked(res) == ["t1"]


def test_no_pool_of_the_asked_type_searches_that_type_by_question() -> None:
    res, _ = _run([*_award_submission_script(), _answer_type("Movie")],
                  question="Which movie named Starlight did Alice lead?",
                  answer_type_guard=True)
    assert res.artifact.completion_status == CompletionStatus.PARTIAL_RELAXED
    assert _ranked(res) and _labels_of(res) == {"Movie"}


def test_answer_type_call_is_counted_in_the_trajectory_tokens() -> None:
    res, llm = _run([*_award_submission_script(), _answer_type("Award")],
                    answer_type_guard=True)
    off, _ = _run(_award_submission_script())
    assert len(llm.calls) == 5
    prompt = llm.calls[-1]["messages"][-1]["content"]
    assert _QUESTION in prompt and all(lbl in prompt for lbl in ("Award", "Movie", "Project"))
    assert res.llm_turns == off.llm_turns + 1


def test_guard_is_off_by_default() -> None:
    res, llm = _run(_award_submission_script())
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert _ranked(res) == ["t1"] and len(llm.calls) == 4


def test_parse_keeps_only_schema_labels() -> None:
    labels = ("Award", "Movie", "Person", "Project")
    assert parse_answer_labels('{"answer_labels": ["Project", "Gene"]}', labels) == ("Project",)
    assert parse_answer_labels('{"answer_labels": ["project"]}', labels) == ("Project",)
    assert parse_answer_labels('{"answer_labels": []}', labels) is None
    assert parse_answer_labels("not json", labels) is None


def test_prompt_names_the_answer_phrase_and_lists_example_nodes_per_type() -> None:
    from witness_rag.agent.answer_type import (
        answer_type_response_format,
        build_answer_type_messages,
    )

    msgs = build_answer_type_messages(
        "Which cellular structures engage with genes affected by aspirin?",
        ("anatomy", "cellular_component", "gene_protein"),
        examples={"cellular_component": ("nucleus", "cytosol"), "anatomy": ("liver",)},
    )
    prompt = msgs[-1]["content"]
    assert "cellular_component (e.g. nucleus, cytosol)" in prompt
    assert "anatomy (e.g. liver)" in prompt and "- gene_protein\n" in prompt + "\n"
    props = answer_type_response_format(("anatomy",))["json_schema"]["schema"]
    assert list(props["properties"]) == ["answer_phrase", "answer_labels"]


def test_resolver_reads_example_names_once_from_the_graph() -> None:
    res, llm = _run([*_award_submission_script(), _answer_type("Award")],
                    answer_type_guard=True)
    prompt = llm.calls[-1]["messages"][-1]["content"]
    assert "Award (e.g." in prompt, prompt
