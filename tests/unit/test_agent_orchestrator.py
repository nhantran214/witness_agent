"""Comprehensive unit tests for Unit 6 (U6): Dual-Tier LLM Adapter, SQLite Cache,
Prompt Prefix Determinism, ToolCallParser, FallbackWitnessSelector, WitnessAgentOrchestrator
(F2 FSM & AE4 edge cases), and the Early 100q Feasibility Gate CLI."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from tests.fixtures.budgets import legacy_budget
from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture
from witness_rag.agent import orchestrator as orchestrator_module
from witness_rag.agent.orchestrator import WitnessAgentOrchestrator
from witness_rag.cache.sqlite_cache import CacheKey, DeterministicSQLiteCache
from witness_rag.compiler.sandbox import SandboxViolationError
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseType,
    OperatorName,
    OutputMode,
    QueryRequest,
)
from witness_rag.contracts.proof import EvidenceLevel
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import (
    CachedListwiseRerankerBackend,
    DeterministicMockLLMAdapter,
    ModelProfile,
    OpenAICompatibleLLMAdapter,
    load_models_config,
)
from witness_rag.llm.parser import PlanRevisionViolationError, ToolCallParseError, ToolCallParser
from witness_rag.llm.prompts import (
    build_static_system_prompt,
    compute_prompt_prefix_hash,
)
from witness_rag.operators.executor import OperatorExecutor
from witness_rag.operators.registry import OperatorRegistry
from witness_rag.witness.verifier import ClauseVerifier

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _tool_call_step(
    op_name: str,
    arguments: dict[str, Any],
    *,
    call_id: str = "call_1",
) -> dict[str, Any]:
    return {
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": op_name,
                    "arguments": json.dumps(arguments, sort_keys=True),
                },
            }
        ],
        "prompt_tokens": 120,
        "completion_tokens": 35,
        "llm_latency_ms": 12.5,
    }


def _anchor_alice_args(
    *,
    clause_ids: list[str] | None = None,
    plan_revision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    args: dict[str, Any] = {
        "mode": "exact_prop",
        "labels": ["Person"],
        "prop_filters": [{"prop": "name", "op": "=", "value": "Alice"}],
    }
    if clause_ids is not None:
        args["clause_ids"] = clause_ids
    if plan_revision is not None:
        args["plan_revision"] = plan_revision
    return args


def _make_diamond_components(
    *,
    output_mode: OutputMode = OutputMode.RANKED_ENTITIES,
    max_rejections: int = 2,
) -> tuple[
    InMemoryMicroGraphClient,
    OperatorExecutor,
    ClauseVerifier,
    str,
]:
    bundle = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(bundle.graph, bundle.manifest)
    executor = OperatorExecutor(
        client,
        client.registry,
        compiler=client.compiler,
        output_mode=output_mode,
    )
    verifier = ClauseVerifier(client.registry, max_rejections=max_rejections)
    return client, executor, verifier, bundle.manifest.db_snapshot_id


def _make_two_clause_plan() -> ClausePlan:
    return ClausePlan(
        clauses=(
            Clause(
                clause_id="c1",
                type=ClauseType.ANCHOR_ENTITY,
                mode=ClauseMode.HARD,
                target_role="person",
                description="Person named Alice",
            ),
            Clause(
                clause_id="c2",
                type=ClauseType.STRUCTURAL_REL,
                mode=ClauseMode.HARD,
                target_role="award",
                description="Award won via project led by Alice",
            ),
        )
    )


# ---------------------------------------------------------------------------
# 1. Configs & Dual-Tier Adapter Security Tests
# ---------------------------------------------------------------------------


def test_models_yaml_loads_dual_tier_without_hardcoded_secrets() -> None:
    cfg = load_models_config(REPO_ROOT / "configs" / "models.yaml")
    assert "gpt-4o" in cfg.profiles
    assert "gpt-4.1" in cfg.profiles
    assert "qwen3_14b_awq" in cfg.profiles
    assert "gpt_oss_20b_mxfp4" in cfg.profiles

    gpt4o = cfg.get_profile("gpt-4o")
    assert gpt4o.tier == "commercial"
    assert gpt4o.api_key_env == "OPENAI_API_KEY"

    qwen = cfg.get_profile("qwen3_14b_awq")
    assert qwen.tier == "local_vllm"
    assert qwen.base_url == "http://127.0.0.1:8010/v1"
    assert qwen.api_key_env == "VLLM_API_KEY"
    assert qwen.enable_prefix_caching is True
    assert qwen.guided_decoding_backend == "xgrammar"
    assert qwen.max_concurrent_trajectories in (1, 2)

    raw_text = (REPO_ROOT / "configs" / "models.yaml").read_text(encoding="utf-8")
    assert "sk-" not in raw_text


def test_local_vllm_profile_rejects_non_loopback_base_url() -> None:
    with pytest.raises(ValidationError, match="127.0.0.1"):
        ModelProfile(
            profile_name="bad_local",
            tier="local_vllm",
            provider="vllm",
            model_id="Qwen/Qwen3-14B-AWQ",
            base_url="http://0.0.0.0:8000/v1",
            api_key_env="VLLM_API_KEY",
        )


def test_openai_compatible_adapter_sends_xgrammar_and_caches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_API_KEY", "sk-testlocal9999")
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(
            {
                "auth": request.headers.get("Authorization"),
                "body": body,
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-14B-AWQ",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc_1",
                                    "type": "function",
                                    "function": {
                                        "name": "ANCHOR_SEARCH",
                                        "arguments": json.dumps(_anchor_alice_args()),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 25,
                },
            },
        )

    profile = ModelProfile(
        profile_name="qwen_test",
        tier="local_vllm",
        provider="vllm",
        model_id="Qwen/Qwen3-14B-AWQ",
        base_url="http://127.0.0.1:8000/v1",
        api_key_env="VLLM_API_KEY",
        guided_decoding_backend="xgrammar",
    )
    cache = DeterministicSQLiteCache(tmp_path / "llm_cache.sqlite")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatibleLLMAdapter(profile, cache=cache, http_client=client)
    try:
        msgs = [{"role": "system", "content": "static"}, {"role": "user", "content": "hi"}]
        r1 = adapter.generate(msgs, seed=42, trajectory_idx=0, db_snapshot_id="snap_1")
        r2 = adapter.generate(msgs, seed=42, trajectory_idx=0, db_snapshot_id="snap_1")
        assert len(captured_requests) == 1
        assert captured_requests[0]["auth"] == "Bearer sk-testlocal9999"
        assert captured_requests[0]["body"]["guided_decoding_backend"] == "xgrammar"
        assert r1.usage.cache_hit is False
        assert r2.usage.cache_hit is True
        assert r2.tool_calls == r1.tool_calls

        # Ensure raw API key was NEVER written to SQLite cache!
        db_bytes = (tmp_path / "llm_cache.sqlite").read_bytes()
        assert b"sk-testlocal9999" not in db_bytes
    finally:
        adapter.close()
        cache.close()


# ---------------------------------------------------------------------------
# 2. Happy Path Orchestrator End-to-End Test
# ---------------------------------------------------------------------------


def test_orchestrator_happy_path_verified_complete_and_minimal() -> None:
    client, executor, verifier, snapshot_id = _make_diamond_components(
        output_mode=OutputMode.RANKED_ENTITIES
    )
    script = [
        _tool_call_step(
            "ANCHOR_SEARCH",
            _anchor_alice_args(clause_ids=["c1"]),
            call_id="call_1",
        ),
        _tool_call_step(
            "TYPED_EXPAND",
            {
                "source_handle": "p_1",
                "rel_type": "LEADS",
                "direction": "OUT",
                "target_label": "Project",
                "clause_ids": ["c2"],
            },
            call_id="call_2",
        ),
        _tool_call_step(
            "TYPED_EXPAND",
            {
                "source_handle": "p_2",
                "rel_type": "WON",
                "direction": "OUT",
                "target_label": "Award",
                "clause_ids": ["c2"],
            },
            call_id="call_3",
        ),
        _tool_call_step(
            "SUBMIT_WITNESS",
            {
                "target_handle": "p_3",
                "claimed_clause_ids": ["c1", "c2"],
            },
            call_id="call_4",
        ),
    ]
    llm = DeterministicMockLLMAdapter(script=script, model_id="mock-happy")
    orch = WitnessAgentOrchestrator(
        llm_adapter=llm,
        executor=executor,
        verifier=verifier,
        schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=10),
    )
    req = QueryRequest(
        query_id="q_happy",
        query="Which award did projects led by Alice win?",
        output_mode=OutputMode.RANKED_ENTITIES,
    )
    res = orch.run(req, clause_plan=_make_two_clause_plan())

    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert res.steps_used == 4
    assert res.verifier_rejections == 0
    assert res.parse_failures == 0
    assert res.audit_report is not None
    assert res.audit_report.passed is True
    # Diamond pruning: 2 redundant bridges b1/b2 + noise n3 collapsed to 1 minimal branch!
    witness_domain_ids = {n.domain_id for n in res.artifact.witness_subgraph.nodes}
    assert "t1" in witness_domain_ids
    assert "a1" in witness_domain_ids
    assert "n3" not in witness_domain_ids
    assert len(witness_domain_ids & {"b1", "b2"}) == 1
    assert len(res.trace.steps) == 4
    assert res.trace.final_artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE


# ---------------------------------------------------------------------------
# 3. AE4: Premature SUBMIT_WITNESS Rejected -> Agent Repairs -> Succeeds
# ---------------------------------------------------------------------------


def test_ae4_premature_submit_rejected_then_repaired_and_verified() -> None:
    client, executor, verifier, snapshot_id = _make_diamond_components(
        output_mode=OutputMode.RANKED_ENTITIES
    )
    script = [
        # Step 1: Ground only c1 (Alice)
        _tool_call_step(
            "ANCHOR_SEARCH",
            _anchor_alice_args(clause_ids=["c1"]),
            call_id="call_1",
        ),
        # Step 2: Premature SUBMIT_WITNESS missing HARD clause c2 -> REJECTED!
        _tool_call_step(
            "SUBMIT_WITNESS",
            {
                "target_handle": "p_1",
                "claimed_clause_ids": ["c1"],
            },
            call_id="call_2",
        ),
        # Step 3-4: Agent repairs by expanding LEADS -> WON for c2
        _tool_call_step(
            "TYPED_EXPAND",
            {
                "source_handle": "p_1",
                "rel_type": "LEADS",
                "direction": "OUT",
                "target_label": "Project",
                "clause_ids": ["c2"],
            },
            call_id="call_3",
        ),
        _tool_call_step(
            "TYPED_EXPAND",
            {
                "source_handle": "p_2",
                "rel_type": "WON",
                "direction": "OUT",
                "target_label": "Award",
                "clause_ids": ["c2"],
            },
            call_id="call_4",
        ),
        # Step 5: Valid SUBMIT_WITNESS -> ACCEPTED!
        _tool_call_step(
            "SUBMIT_WITNESS",
            {
                "target_handle": "p_3",
                "claimed_clause_ids": ["c1", "c2"],
            },
            call_id="call_5",
        ),
    ]
    llm = DeterministicMockLLMAdapter(script=script, model_id="mock-repair")
    orch = WitnessAgentOrchestrator(
        llm_adapter=llm,
        executor=executor,
        verifier=verifier,
        schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(),
    )
    req = QueryRequest(
        query_id="q_repair",
        query="Awards won via Alice's projects?",
        output_mode=OutputMode.RANKED_ENTITIES,
    )
    res = orch.run(req, clause_plan=_make_two_clause_plan())

    assert res.verifier_rejections == 1
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert res.steps_used == 5
    assert res.audit_report is not None and res.audit_report.passed is True
    assert any("VERIFIER_REJECTED" in d for d in res.trace.error_diagnostics)


# ---------------------------------------------------------------------------
# 4. AE4: Inline plan_revision Costs 0 Extra Steps & Rejects HARD -> SOFT
# ---------------------------------------------------------------------------


def test_ae4_inline_plan_revision_costs_zero_extra_steps() -> None:
    client, executor, verifier, snapshot_id = _make_diamond_components(
        output_mode=OutputMode.RANKED_ENTITIES
    )
    initial_plan = ClausePlan(
        clauses=(
            Clause(
                clause_id="c1",
                type=ClauseType.ANCHOR_ENTITY,
                mode=ClauseMode.HARD,
                target_role="person",
                description="Person named Alice",
            ),
        )
    )
    script = [
        _tool_call_step(
            "ANCHOR_SEARCH",
            _anchor_alice_args(
                clause_ids=["c1"],
                plan_revision={
                    "add_clauses": [
                        {
                            "clause_id": "c2",
                            "type": "STRUCTURAL_REL",
                            "mode": "HARD",
                            "target_role": "award",
                            "description": "Award won by project led by Alice",
                        }
                    ],
                    "rationale": "Add discovered structural relation clause",
                },
            ),
            call_id="call_1",
        ),
        _tool_call_step(
            "TYPED_EXPAND",
            {
                "source_handle": "p_1",
                "rel_type": "LEADS",
                "direction": "OUT",
                "target_label": "Project",
                "clause_ids": ["c2"],
            },
            call_id="call_2",
        ),
        _tool_call_step(
            "TYPED_EXPAND",
            {
                "source_handle": "p_2",
                "rel_type": "WON",
                "direction": "OUT",
                "target_label": "Award",
                "clause_ids": ["c2"],
            },
            call_id="call_3",
        ),
        _tool_call_step(
            "SUBMIT_WITNESS",
            {
                "target_handle": "p_3",
                "claimed_clause_ids": ["c1", "c2"],
            },
            call_id="call_4",
        ),
    ]
    llm = DeterministicMockLLMAdapter(script=script, model_id="mock-plan-rev")
    orch = WitnessAgentOrchestrator(
        llm_adapter=llm,
        executor=executor,
        verifier=verifier,
        schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(),
    )
    req = QueryRequest(
        query_id="q_plan_rev",
        query="Awards won via Alice's projects?",
        output_mode=OutputMode.RANKED_ENTITIES,
    )
    res = orch.run(req, clause_plan=initial_plan)

    # Exactly 4 steps total: inline plan_revision added c2 at 0 extra step budget!
    assert res.steps_used == 4
    assert res.plan_revisions_used == 1
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert res.trace.final_plan.get_clause("c2").mode == ClauseMode.HARD
    assert res.trace.steps[0].plan_revision is not None


def test_ae4_plan_revision_hard_to_soft_downgrade_rejected() -> None:
    client, executor, verifier, snapshot_id = _make_diamond_components(
        output_mode=OutputMode.RANKED_ENTITIES
    )
    plan = _make_two_clause_plan()

    # Direct parser check
    parser = ToolCallParser(OperatorRegistry())
    parsed = parser.parse_response(
        tool_calls=(
            {
                "id": "c_downgrade",
                "type": "function",
                "function": {
                    "name": "ANCHOR_SEARCH",
                    "arguments": json.dumps(
                        _anchor_alice_args(
                            plan_revision={
                                "update_clauses": [
                                    {
                                        "clause_id": "c2",
                                        "type": "STRUCTURAL_REL",
                                        "mode": "SOFT",
                                        "target_role": "award",
                                        "description": "Downgraded to soft!",
                                    }
                                ],
                                "rationale": "Try to weaken c2",
                            }
                        )
                    ),
                },
            },
        ),
        content="",
    )
    assert parsed.plan_revision is not None
    with pytest.raises(PlanRevisionViolationError):
        parser.apply_plan_revision(plan, parsed.plan_revision)

    # Orchestrator rejects downgrade in-loop and keeps c2 strictly HARD!
    script = [
        _tool_call_step(
            "ANCHOR_SEARCH",
            _anchor_alice_args(
                clause_ids=["c1"],
                plan_revision={
                    "update_clauses": [
                        {
                            "clause_id": "c2",
                            "type": "STRUCTURAL_REL",
                            "mode": "SOFT",
                            "target_role": "award",
                            "description": "Illegal downgrade",
                        }
                    ],
                    "rationale": "Skip hard check",
                },
            ),
            call_id="call_bad_rev",
        ),
        # Follow up with clean sequence after receiving PLAN_REVISION_REJECTED feedback
        _tool_call_step(
            "ANCHOR_SEARCH",
            _anchor_alice_args(clause_ids=["c1"]),
            call_id="call_2",
        ),
        _tool_call_step(
            "TYPED_EXPAND",
            {
                "source_handle": "p_1",
                "rel_type": "LEADS",
                "direction": "OUT",
                "target_label": "Project",
                "clause_ids": ["c2"],
            },
            call_id="call_3",
        ),
        _tool_call_step(
            "TYPED_EXPAND",
            {
                "source_handle": "p_2",
                "rel_type": "WON",
                "direction": "OUT",
                "target_label": "Award",
                "clause_ids": ["c2"],
            },
            call_id="call_4",
        ),
        _tool_call_step(
            "SUBMIT_WITNESS",
            {
                "target_handle": "p_3",
                "claimed_clause_ids": ["c1", "c2"],
            },
            call_id="call_5",
        ),
    ]
    llm = DeterministicMockLLMAdapter(script=script, model_id="mock-downgrade")
    orch = WitnessAgentOrchestrator(
        llm_adapter=llm,
        executor=executor,
        verifier=verifier,
        schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(),
    )
    req = QueryRequest(
        query_id="q_downgrade",
        query="Awards won via Alice's projects?",
        output_mode=OutputMode.RANKED_ENTITIES,
    )
    res = orch.run(req, clause_plan=plan)

    assert res.plan_revisions_used == 0
    assert any("PLAN_REVISION_FORBIDDEN_DOWNGRADE" in d for d in res.trace.error_diagnostics)
    assert res.trace.final_plan.get_clause("c2").mode == ClauseMode.HARD
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE


def test_r8_submit_witness_output_mode_override_rejected_by_parser() -> None:
    parser = ToolCallParser(OperatorRegistry())
    with pytest.raises(ToolCallParseError) as exc_info:
        parser.parse_response(
            tool_calls=(
                {
                    "id": "call_r8",
                    "type": "function",
                    "function": {
                        "name": "SUBMIT_WITNESS",
                        "arguments": json.dumps(
                            {
                                "target_handle": "p_1",
                                "output_mode": "EXACT_TABLE",
                            }
                        ),
                    },
                },
            ),
            content="",
        )
    assert exc_info.value.error_code == "FORBIDDEN_OUTPUT_MODE_ON_SUBMIT"


# ---------------------------------------------------------------------------
# 5. AE4: Budget Exhaustion, Parse Failure, and Timeout Fallback
# ---------------------------------------------------------------------------


def test_ae4_budget_exhaustion_invokes_fallback_with_unverified_clauses() -> None:
    client, executor, verifier, snapshot_id = _make_diamond_components(
        output_mode=OutputMode.RANKED_ENTITIES
    )
    script = [
        _tool_call_step(
            "ANCHOR_SEARCH",
            _anchor_alice_args(clause_ids=["c1"]),
            call_id="call_1",
        ),
        _tool_call_step(
            "INSPECT_NODES",
            {"handle": "p_1", "limit": 5},
            call_id="call_2",
        ),
    ]
    llm = DeterministicMockLLMAdapter(script=script, model_id="mock-exhaust")
    orch = WitnessAgentOrchestrator(
        llm_adapter=llm,
        executor=executor,
        verifier=verifier,
        schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=2),
    )
    req = QueryRequest(
        query_id="q_exhaust",
        query="Awards won via Alice's projects?",
        output_mode=OutputMode.RANKED_ENTITIES,
    )
    res = orch.run(req, clause_plan=_make_two_clause_plan())

    assert res.steps_used == 2
    assert res.artifact.completion_status == CompletionStatus.PARTIAL_BUDGET_EXHAUSTED
    assert "c2" in res.artifact.clause_proofs.unverified_clauses
    assert "c1" not in res.artifact.clause_proofs.unverified_clauses
    assert res.audit_report is not None and res.audit_report.passed is True


def test_ae4_three_consecutive_malformed_json_terminates_with_parse_failure() -> None:
    client, executor, verifier, snapshot_id = _make_diamond_components(
        output_mode=OutputMode.RANKED_ENTITIES
    )
    bad_step = {
        "content": "{not valid json at all",
        "tool_calls": [
            {
                "id": "bad_call",
                "type": "function",
                "function": {
                    "name": "ANCHOR_SEARCH",
                    "arguments": "{broken_json: [",
                },
            }
        ],
    }
    llm = DeterministicMockLLMAdapter(
        script=[bad_step, bad_step, bad_step],
        model_id="mock-bad-json",
    )
    orch = WitnessAgentOrchestrator(
        llm_adapter=llm,
        executor=executor,
        verifier=verifier,
        schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=6, max_parse_retries=2),
    )
    req = QueryRequest(
        query_id="q_parse_fail",
        query="Find Alice's awards",
        output_mode=OutputMode.RANKED_ENTITIES,
    )
    res = orch.run(req, clause_plan=_make_two_clause_plan())

    assert res.parse_failures == 3
    assert res.steps_used == 0
    assert res.artifact.completion_status == CompletionStatus.LLM_PARSE_FAILURE
    assert res.audit_report is not None


class _AlwaysTimeoutNeo4jClient:
    """Stub GraphQueryClient raising SandboxViolationError TX_TIMEOUT on every query."""

    def _raise_timeout(self) -> Any:
        raise SandboxViolationError(
            layer="RUNTIME_LIMIT",
            code="TX_TIMEOUT",
            message="Simulated Neo4j transaction timeout (2000ms exceeded).",
            repair_hint="Narrow anchors or filters before retrying.",
        )

    def execute_compiled(
        self,
        compiled: Any,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        _ = (compiled, timeout_s)
        return self._raise_timeout()

    def execute_read_safe(
        self,
        cypher: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        retry: bool = True,
    ) -> Any:
        _ = (cypher, params, timeout_s, retry)
        return self._raise_timeout()

    def hydrate_nodes_by_element_ids(
        self,
        element_ids: Any,
        *,
        fields: Any = None,
        timeout_s: float | None = None,
    ) -> Any:
        _ = (element_ids, fields, timeout_s)
        return self._raise_timeout()


def test_ae4_all_timeout_neo4j_terminates_cleanly_with_timeout_fallback() -> None:
    base_client, _, verifier, snapshot_id = _make_diamond_components(
        output_mode=OutputMode.RANKED_ENTITIES
    )
    timeout_executor = OperatorExecutor(
        _AlwaysTimeoutNeo4jClient(),
        base_client.registry,
        compiler=base_client.compiler,
        output_mode=OutputMode.RANKED_ENTITIES,
    )
    script = [
        _tool_call_step(
            "ANCHOR_SEARCH",
            _anchor_alice_args(clause_ids=["c1"]),
            call_id="call_t1",
        ),
        _tool_call_step(
            "ANCHOR_SEARCH",
            _anchor_alice_args(clause_ids=["c1"]),
            call_id="call_t2",
        ),
    ]
    llm = DeterministicMockLLMAdapter(script=script, model_id="mock-timeout")
    orch = WitnessAgentOrchestrator(
        llm_adapter=llm,
        executor=timeout_executor,
        verifier=verifier,
        schema_registry=base_client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=2),
    )
    req = QueryRequest(
        query_id="q_timeout",
        query="Awards won via Alice?",
        output_mode=OutputMode.RANKED_ENTITIES,
    )
    res = orch.run(req, clause_plan=_make_two_clause_plan())

    assert res.artifact.completion_status == CompletionStatus.TIMEOUT_FALLBACK
    assert any("TX_TIMEOUT" in d for d in res.trace.error_diagnostics)
    assert res.audit_report is not None


# ---------------------------------------------------------------------------
# 6. Tier-2 CachedListwiseRerankerBackend Integration Test
# ---------------------------------------------------------------------------


def test_tier2_cached_listwise_reranker_accounts_tokens_and_records_verdict() -> None:
    client, executor, verifier, snapshot_id = _make_diamond_components(
        output_mode=OutputMode.RANKED_ENTITIES
    )
    script = [
        _tool_call_step(
            "ANCHOR_SEARCH",
            _anchor_alice_args(clause_ids=["c1"]),
            call_id="c1",
        ),
        _tool_call_step(
            "TYPED_EXPAND",
            {
                "source_handle": "p_1",
                "rel_type": "LEADS",
                "direction": "OUT",
                "target_label": "Project",
                "clause_ids": ["c2"],
            },
            call_id="c2",
        ),
        _tool_call_step(
            "SUBMIT_WITNESS",
            {"target_handle": "p_2", "claimed_clause_ids": ["c1", "c2"]},
            call_id="c3",
        ),
    ]
    agent_llm = DeterministicMockLLMAdapter(script=script, model_id="mock-agent")
    b2_eid = client.eid_by_domain_id["b2"]
    b1_eid = client.eid_by_domain_id["b1"]
    n3_eid = client.eid_by_domain_id["n3"]
    rerank_llm = DeterministicMockLLMAdapter(
        script=[
            {
                "content": json.dumps(
                    {
                        "ranked_element_ids": [b2_eid, b1_eid, n3_eid],
                        "rationales": {b2_eid: "Prefer BridgeBeta"},
                    }
                ),
                "prompt_tokens": 90,
                "completion_tokens": 20,
                "llm_latency_ms": 15.0,
            }
        ],
        model_id="mock-reranker",
    )
    tier2 = CachedListwiseRerankerBackend(
        rerank_llm,
        db_snapshot_id=snapshot_id,
        seed=42,
        trajectory_idx=0,
    )
    orch = WitnessAgentOrchestrator(
        llm_adapter=agent_llm,
        executor=executor,
        verifier=verifier,
        schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=6, witness_rerank_mode="llm_listwise"),
        tier2_reranker=tier2,
    )
    req = QueryRequest(
        query_id="q_rerank",
        query="Projects led by Alice",
        output_mode=OutputMode.RANKED_ENTITIES,
    )
    res = orch.run(req, clause_plan=_make_two_clause_plan())

    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert res.trace.witness_rank_tier2 is not None
    assert res.trace.witness_rank_tier2.ranked_element_ids[0] == b2_eid
    assert res.artifact.ranked_candidates[0].domain_id == "b2"
    # Reranker tokens (90 prompt + 20 completion) included in total accounting!
    assert res.total_prompt_tokens == 120 * 3 + 90
    assert res.total_completion_tokens == 35 * 3 + 20


# ---------------------------------------------------------------------------
# 7. Cache Isolation, Prefix Determinism & R14 Sanitization Tests
# ---------------------------------------------------------------------------


def test_static_system_prompt_is_byte_for_byte_identical_across_queries() -> None:
    bundle = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(bundle.graph, bundle.manifest)
    op_reg_full = OperatorRegistry()
    op_reg_subset = OperatorRegistry(
        enabled_operators=(
            OperatorName.ANCHOR_SEARCH,
            OperatorName.TYPED_EXPAND,
            OperatorName.SUBMIT_WITNESS,
        )
    )

    p1 = build_static_system_prompt(client.registry, op_reg_full)
    p2 = build_static_system_prompt(client.registry, op_reg_full)
    assert p1 == p2
    assert "<untrusted_graph_data>" in p1

    h1 = compute_prompt_prefix_hash(p1, [op.value for op in op_reg_full.enabled_operators])
    h2 = compute_prompt_prefix_hash(p2, [op.value for op in op_reg_full.enabled_operators])
    assert h1 == h2

    # Different enabled operator subset -> different prompt and different prefix hash!
    p_sub = build_static_system_prompt(client.registry, op_reg_subset)
    h_sub = compute_prompt_prefix_hash(
        p_sub, [op.value for op in op_reg_subset.enabled_operators]
    )
    assert p_sub != p1
    assert h_sub != h1
    assert "AGGREGATE_PROJECT" not in p_sub


def test_sqlite_cache_modes_isolation_and_r14_sanitization(tmp_path: Path) -> None:
    db_path = tmp_path / "cache.sqlite"
    cache = DeterministicSQLiteCache(db_path)
    try:
        key_t0 = CacheKey(
            model_id="Qwen/Qwen3-14B-AWQ",
            prompt_hash="prompt_hash_full_ops",
            params_hash="params_v1",
            seed=42,
            trajectory_idx=0,
            db_snapshot_id="snap_v1",
        )
        key_t1 = CacheKey(
            model_id="Qwen/Qwen3-14B-AWQ",
            prompt_hash="prompt_hash_full_ops",
            params_hash="params_v1",
            seed=42,
            trajectory_idx=1,
            db_snapshot_id="snap_v1",
        )
        key_subset = CacheKey(
            model_id="Qwen/Qwen3-14B-AWQ",
            prompt_hash="prompt_hash_ablation_ops",
            params_hash="params_v1",
            seed=42,
            trajectory_idx=0,
            db_snapshot_id="snap_v1",
        )

        # Write entry containing secret-looking strings (R14 MUST sanitize before persistence!)
        cache.put(
            key_t0,
            response={
                "content": "Authorized with Bearer sk-secret123",
                "tool_calls": [],
                "OPENAI_API_KEY": "sk-secret123",
            },
            metadata={
                "authorization": "Bearer sk-secret123",
                "note": "OPENAI_API_KEY=sk-secret123",
            },
            mode="read_write",
        )

        # read_write hits key_t0
        rec = cache.get(key_t0, mode="read_write")
        assert rec is not None
        # Secrets are completely redacted both in returned record and raw SQLite file!
        assert "sk-secret123" not in json.dumps(rec.response)
        assert "sk-secret123" not in json.dumps(rec.metadata)
        assert b"sk-secret123" not in db_path.read_bytes()

        # record_only MUST skip cache read (returns None) while still recording writes!
        assert cache.get(key_t0, mode="record_only") is None
        cache.put(
            key_t1,
            response={"content": "traj_1_recorded", "tool_calls": []},
            metadata={"mode": "record_only"},
            mode="record_only",
        )
        rec_t1 = cache.get(key_t1, mode="read_only")
        assert rec_t1 is not None
        assert rec_t1.response["content"] == "traj_1_recorded"

        # trajectory_idx and enabled_operators (via prompt_hash) NEVER collide!
        assert key_t0.digest() != key_t1.digest()
        assert key_t0.digest() != key_subset.digest()
        assert cache.get(key_subset, mode="read_write") is None
    finally:
        cache.close()


# ---------------------------------------------------------------------------
# 8. Feasibility 100q CLI Smoke Test
# ---------------------------------------------------------------------------


def test_feasibility_100q_cli_mock_smoke_passes_all_gates(tmp_path: Path) -> None:
    import run_feasibility_100q

    report_path = tmp_path / "feasibility_report.json"
    exit_code = run_feasibility_100q.main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "experiments" / "feasibility_100q.yaml"),
            "--models-config",
            str(REPO_ROOT / "configs" / "models.yaml"),
            "--mock-smoke",
            "--output",
            str(report_path),
        ]
    )
    assert exit_code == 0
    assert report_path.exists()

    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["mode"] == "mock_smoke"
    assert data["total_queries"] == 100
    assert data["split_counts"] == {
        "cypherbench_terrorist_attack_dev": 50,
        "stark_prime_val": 50,
    }
    assert data["tool_parse_rate"] >= 0.98
    assert data["oom_count"] == 0
    assert data["minimality_pass_rate"] == 1.0
    assert data["completion_status_counts"] == {"VERIFIED_COMPLETE": 100}
    assert data["gate_passed"] is True
    assert data["gate_failures"] == []


class _RecordingAdapter:
    """Wraps a scripted adapter and records the messages of every LLM call."""

    def __init__(self, inner: DeterministicMockLLMAdapter) -> None:
        self.inner = inner
        self.calls: list[list[dict[str, Any]]] = []
        self.kwargs: list[dict[str, Any]] = []

    @property
    def model_id(self) -> str:
        return self.inner.model_id

    def generate(self, messages: Any, **kwargs: Any) -> Any:
        self.calls.append([dict(m) for m in messages])
        self.kwargs.append(dict(kwargs))
        return self.inner.generate(messages, **kwargs)


def test_context_window_elides_oldest_observations_but_keeps_task_and_latest_state() -> None:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    script = [
        _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"]), call_id="c1"),
        _tool_call_step(
            "TYPED_EXPAND",
            {"source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT",
             "target_label": "Project", "clause_ids": ["c2"]},
            call_id="c2",
        ),
        _tool_call_step(
            "TYPED_EXPAND",
            {"source_handle": "p_2", "rel_type": "WON", "direction": "OUT",
             "target_label": "Award", "clause_ids": ["c2"]},
            call_id="c3",
        ),
        _tool_call_step(
            "SUBMIT_WITNESS", {"target_handle": "p_3", "claimed_clause_ids": ["c1", "c2"]},
            call_id="c4",
        ),
    ]
    rec = _RecordingAdapter(DeterministicMockLLMAdapter(script=script, model_id="mock-ctx"))
    counter = len  # 1 token per character keeps the arithmetic obvious
    probe = WitnessAgentOrchestrator(
        llm_adapter=rec, executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=10),
    )
    req = QueryRequest(query_id="q_ctx", query="Which award did projects led by Alice win?",
                       output_mode=OutputMode.RANKED_ENTITIES)
    probe.run(req, clause_plan=_make_two_clause_plan())
    def _msg_len(m: dict[str, Any]) -> int:
        extra = len(json.dumps(m["tool_calls"])) if m.get("tool_calls") else 0
        return len(str(m.get("content") or "")) + extra

    full_last = sum(_msg_len(m) for m in rec.calls[-1])
    first_two = sum(_msg_len(m) for m in rec.calls[-1][:2])

    # Budget covers tool schemas + task prefix, but not the full observation history.
    from witness_rag.operators.registry import OperatorRegistry

    tools_len = len(
        json.dumps(OperatorRegistry(enabled_operators=req.enabled_operators).get_tool_schemas())
    )
    # Tool-call turns and the latest observation are never elided, so the budget only
    # removes room that eliding older observations can win back.
    budget = tools_len + full_last - 300
    assert budget > tools_len + first_two
    client, executor, verifier, snapshot_id = _make_diamond_components()
    rec2 = _RecordingAdapter(DeterministicMockLLMAdapter(script=script, model_id="mock-ctx"))
    orch = WitnessAgentOrchestrator(
        llm_adapter=rec2, executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=10, max_prompt_tokens=budget),
        token_counter=counter,
    )
    res = orch.run(req, clause_plan=_make_two_clause_plan())
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    # Every LLM request is counted, independent of whether its step was recorded.
    assert res.llm_turns == len(rec2.calls) == 4

    last = rec2.calls[-1]
    assert tools_len + sum(_msg_len(m) for m in last) <= budget
    assert last[0] == rec.calls[-1][0] and last[1] == rec.calls[-1][1]  # system + task intact
    assert last[-1] == rec.calls[-1][-1]  # latest observation (with STATE_DIGEST) intact
    assert any("elided" in str(m.get("content")) for m in last)


def test_context_window_too_small_falls_back_instead_of_overflowing() -> None:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    script = [_tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"]))] * 5
    rec = _RecordingAdapter(DeterministicMockLLMAdapter(script=script, model_id="mock-tiny"))
    orch = WitnessAgentOrchestrator(
        llm_adapter=rec, executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=10, max_prompt_tokens=50), token_counter=len,
    )
    req = QueryRequest(query_id="q_tiny", query="Alice?", output_mode=OutputMode.RANKED_ENTITIES)
    res = orch.run(req, clause_plan=_make_two_clause_plan())
    assert rec.calls == []  # never sends a request that cannot fit
    assert res.artifact.completion_status in (
        CompletionStatus.PARTIAL_BUDGET_EXHAUSTED, CompletionStatus.EMPTY_FAILED
    )


# ---------------------------------------------------------------------------
# LLM ClausePlan decomposition (PLAN_CLAUSES state)
# ---------------------------------------------------------------------------

_HAPPY_TOOL_SCRIPT = [
    _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"]), call_id="t1"),
    _tool_call_step(
        "TYPED_EXPAND",
        {"source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT",
         "target_label": "Project", "clause_ids": ["c2"]},
        call_id="t2",
    ),
    _tool_call_step(
        "TYPED_EXPAND",
        {"source_handle": "p_2", "rel_type": "WON", "direction": "OUT",
         "target_label": "Award", "clause_ids": ["c2"]},
        call_id="t3",
    ),
    _tool_call_step(
        "SUBMIT_WITNESS", {"target_handle": "p_3", "claimed_clause_ids": ["c1", "c2"]},
        call_id="t4",
    ),
]


def _planned_orchestrator(script: list[Any]) -> tuple[WitnessAgentOrchestrator, _RecordingAdapter]:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    rec = _RecordingAdapter(DeterministicMockLLMAdapter(script=script, model_id="mock-plan"))
    orch = WitnessAgentOrchestrator(
        llm_adapter=rec, executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=10, clause_planning="llm"),
    )
    return orch, rec


_REQ_PLAN = QueryRequest(
    query_id="q_plan", query="Which award did projects led by Alice win?",
    output_mode=OutputMode.RANKED_ENTITIES,
)


def test_llm_clause_planning_decomposes_before_the_tool_loop() -> None:
    plan_json = json.dumps({"clauses": [
        {"clause_id": "c1", "type": "ANCHOR_ENTITY", "mode": "HARD",
         "target_role": "person", "description": "Person named Alice"},
        {"clause_id": "c2", "type": "STRUCTURAL_REL", "mode": "HARD",
         "target_role": "award", "description": "Award won by a project Alice leads"},
    ]})
    orch, rec = _planned_orchestrator([plan_json, *_HAPPY_TOOL_SCRIPT])
    res = orch.run(_REQ_PLAN)

    assert [c.clause_id for c in res.trace.initial_plan.clauses] == ["c1", "c2"]
    assert res.trace.initial_plan.clauses[1].type == ClauseType.STRUCTURAL_REL
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert res.steps_used == 4  # planning is not an operator step
    assert res.llm_turns == 5
    planning_call = rec.calls[0]
    assert "ClausePlan" in planning_call[-1]["content"]
    # The tool loop then shows the decomposed plan to the agent.
    assert "[c2]" in rec.calls[1][1]["content"]


def test_llm_clause_planning_renumbers_duplicate_ids() -> None:
    plan_json = json.dumps({"clauses": [
        {"clause_id": "c1", "type": "ANCHOR_ENTITY", "mode": "HARD",
         "target_role": "person", "description": "Alice"},
        {"clause_id": "c1", "type": "STRUCTURAL_REL", "mode": "HARD",
         "target_role": "award", "description": "award"},
    ]})
    orch, _ = _planned_orchestrator([plan_json, *_HAPPY_TOOL_SCRIPT])
    res = orch.run(_REQ_PLAN)
    assert [c.clause_id for c in res.trace.initial_plan.clauses] == ["c1", "c2"]


def test_llm_clause_planning_failure_falls_back_to_default_plan() -> None:
    orch, _ = _planned_orchestrator(["not json at all", *_HAPPY_TOOL_SCRIPT])
    res = orch.run(_REQ_PLAN)
    assert [c.clause_id for c in res.trace.initial_plan.clauses] == ["c1"]
    assert any("CLAUSE_PLANNING_FAILED" in d for d in res.trace.error_diagnostics)
    assert res.llm_turns == 5


def test_caller_supplied_plan_skips_llm_planning() -> None:
    orch, rec = _planned_orchestrator(list(_HAPPY_TOOL_SCRIPT))
    res = orch.run(_REQ_PLAN, clause_plan=_make_two_clause_plan())
    assert res.llm_turns == 4 and len(rec.calls) == 4
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE


def test_parser_accepts_double_encoded_arguments() -> None:
    """vLLM's hermes parser sometimes returns `arguments` as a JSON string of a JSON string."""
    parser = ToolCallParser(OperatorRegistry())
    inner = json.dumps(_anchor_alice_args(clause_ids=["c1"]))
    parsed = parser.parse_response(
        tool_calls=(
            {"id": "x", "type": "function",
             "function": {"name": "ANCHOR_SEARCH", "arguments": json.dumps(inner)}},
        ),
        content="",
    )
    assert parsed.operator.value == "ANCHOR_SEARCH"
    assert parsed.arguments["mode"] == "exact_prop"


def test_redundant_or_invalid_plan_revision_never_blocks_the_operator() -> None:
    """Qwen3-14B re-declares existing clause c1 in plan_revision on every call; rejecting the
    whole call burned every step. The revision is ignored with a warning, the operator runs."""
    redeclare = {
        "reason": "restating plan",
        "add_clauses": [{"clause_id": "c1", "type": "ANCHOR_ENTITY", "mode": "HARD",
                         "target_role": "person", "description": "Person named Alice"}],
    }
    script = [
        _tool_call_step(
            "ANCHOR_SEARCH",
            _anchor_alice_args(clause_ids=["c1"], plan_revision=redeclare),
            call_id="1",
        ),
        _tool_call_step("TYPED_EXPAND", {"source_handle": "p_1", "rel_type": "LEADS",
                                         "direction": "OUT", "target_label": "Project",
                                         "clause_ids": ["c2"], "plan_revision": redeclare},
                        call_id="2"),
        _tool_call_step("TYPED_EXPAND", {"source_handle": "p_2", "rel_type": "WON",
                                         "direction": "OUT", "target_label": "Award",
                                         "clause_ids": ["c2"], "plan_revision": redeclare},
                        call_id="3"),
        _tool_call_step("SUBMIT_WITNESS", {"target_handle": "p_3",
                                           "claimed_clause_ids": ["c1", "c2"],
                                           "plan_revision": redeclare}, call_id="4"),
    ]
    client, executor, verifier, snapshot_id = _make_diamond_components()
    orch = WitnessAgentOrchestrator(
        llm_adapter=DeterministicMockLLMAdapter(script=script, model_id="mock-redeclare"),
        executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id, budget=legacy_budget(max_steps=10),
    )
    res = orch.run(
        QueryRequest(query_id="q_re", query="Which award did projects led by Alice win?",
                     output_mode=OutputMode.RANKED_ENTITIES),
        clause_plan=_make_two_clause_plan(),
    )
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert res.steps_used == 4
    assert res.plan_revisions_used == 0  # no-op revisions do not consume the revision budget
    assert [c.clause_id for c in res.trace.final_plan.clauses] == ["c1", "c2"]


def test_context_budget_counts_tool_call_arguments() -> None:
    """Assistant turns carry their payload in `tool_calls`, not `content`; ignoring it let
    prompts exceed the serving window (HTTP 400)."""
    from witness_rag.agent.orchestrator import _fit_messages_to_budget

    big_args = json.dumps({"query_text": "x" * 400})
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "ANCHOR_SEARCH", "arguments": big_args}}]},
        {"role": "user", "content": "obs"},
    ]
    assert not _fit_messages_to_budget(messages, budget_tokens=100, fixed_tokens=0, count=len)
    assert _fit_messages_to_budget(messages, budget_tokens=1000, fixed_tokens=0, count=len)


def test_planning_prompt_and_anchor_search_guidance() -> None:
    """Phase-A traces: descriptive features were planned as HARD ATTRIBUTE_PREDICATEs (never
    groundable) and ANCHOR_SEARCH modes were called without their required arguments."""
    from witness_rag.agent.clause_planner import build_planning_prompt
    from witness_rag.operators.registry import OPERATOR_DESCRIPTIONS

    prompt = build_planning_prompt(_REQ_PLAN)
    assert "SEMANTIC_TEXT" in prompt and "descriptive" in prompt and "SOFT" in prompt
    assert "relevance" in prompt  # AGGREGATION_ORDER is not for relevance ranking
    desc = OPERATOR_DESCRIPTIONS[OperatorName.ANCHOR_SEARCH]
    assert "query_text" in desc and "prop_filters" in desc and "exact_prop" in desc


_QWEN_MISNESTED = (
    '<tool_call>\n{"name": "ANCHOR_SEARCH", "arguments": {"plan_revision": {"reason": "r", '
    '"add_clauses": [{"clause_id": "c1", "type": "ANCHOR_ENTITY", "mode": "HARD", '
    '"target_role": "gene_protein", "description": "APOA1"}]}}, "query_text": "APOA1", '
    '"mode": "exact_prop", "labels": ["Person"], '
    '"prop_filters": [{"prop": "name", "op": "=", "value": "Alice"}], "k": 1, '
    '"clause_ids": ["c1"]}}\n</tool_call>'
)


def test_parser_recovers_tool_call_left_in_content_with_premature_arguments_close() -> None:
    """Observed Qwen3-14B output (verbatim shape): `arguments` is closed right after
    `plan_revision`, the remaining keys follow at the top level and an extra `}` trails.
    vLLM's hermes parser gives up and returns the text as content."""
    parser = ToolCallParser(OperatorRegistry())
    parsed = parser.parse_response(tool_calls=(), content=_QWEN_MISNESTED)
    assert parsed.operator.value == "ANCHOR_SEARCH"
    assert parsed.arguments["mode"] == "exact_prop"
    assert parsed.arguments["prop_filters"][0]["value"] == "Alice"
    assert parsed.arguments["clause_ids"] == ["c1"]
    assert parsed.plan_revision is not None

    well_formed = (
        '<tool_call>\n{"name": "ANCHOR_SEARCH", "arguments": {"query_text": "x"}}\n</tool_call>'
    )
    assert parser.parse_response(tool_calls=(), content=well_formed).arguments["query_text"] == "x"


def test_plan_revision_is_the_last_tool_parameter() -> None:
    """Listing plan_revision first made the model emit it on every call (and mis-nest it)."""
    for tool in OperatorRegistry().get_tool_schemas():
        props = list(tool["function"]["parameters"]["properties"])
        assert props[-1] == "plan_revision", (tool["function"]["name"], props)
        plan_rev = tool["function"]["parameters"]["properties"]["plan_revision"]
        assert "Omit" in plan_rev["description"]


def test_exact_table_pool_submission_projects_requested_answer_fields() -> None:
    """EXACT_TABLE rows from a submitted pool used fixed columns (domain_id, name), so EX could
    never match gold queries like `RETURN n.name` or `RETURN n.name, n.year`."""
    client, executor, verifier, snapshot_id = _make_diamond_components(
        output_mode=OutputMode.EXACT_TABLE
    )
    script = [
        _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"]), call_id="1"),
        _tool_call_step(
            "TYPED_EXPAND",
            {"source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT",
             "target_label": "Project", "clause_ids": ["c2"]},
            call_id="2",
        ),
        _tool_call_step(
            "SUBMIT_WITNESS",
            {"target_handle": "p_2", "claimed_clause_ids": ["c1", "c2"],
             "answer_fields": ["name", "not_a_property"]},
            call_id="3",
        ),
    ]
    plan = ClausePlan(clauses=(
        Clause(clause_id="c1", type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
               target_role="person", description="Alice"),
        Clause(clause_id="c2", type=ClauseType.STRUCTURAL_REL, mode=ClauseMode.HARD,
               target_role="project", description="Projects led by Alice"),
    ))
    orch = WitnessAgentOrchestrator(
        llm_adapter=DeterministicMockLLMAdapter(script=script, model_id="mock-proj"),
        executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id, budget=legacy_budget(max_steps=10),
    )
    res = orch.run(
        QueryRequest(query_id="q_proj", query="Names of projects led by Alice?",
                     output_mode=OutputMode.EXACT_TABLE),
        clause_plan=plan,
    )
    agg = res.artifact.clause_proofs.aggregate_results
    assert agg is not None
    assert agg.columns == ("name",)  # unknown property dropped
    assert agg.rows and all(set(r) == {"name"} for r in agg.rows)
    assert all(isinstance(r["name"], str) and r["name"] for r in agg.rows)


def test_every_operator_accepts_clause_ids() -> None:
    """The model tags every call with clause_ids; rejecting it on e.g. INSPECT_NODES wasted
    turns on SCHEMA_VALIDATION_ERROR."""
    from witness_rag.operators.registry import OPERATOR_INPUT_MODELS

    for op, model in OPERATOR_INPUT_MODELS.items():
        assert "clause_ids" in model.model_fields, op


def test_planning_prompt_excludes_output_projection_clauses() -> None:
    from witness_rag.agent.clause_planner import build_planning_prompt

    prompt = build_planning_prompt(_REQ_PLAN)
    assert "return" in prompt.lower() and "not a clause" in prompt.lower()


def test_relation_typo_that_is_a_property_gets_a_property_hint() -> None:
    """`country_of_citizenship` is a LIST_STR property, not a relationship type."""
    from witness_rag.contracts.clauses import GraphManifest
    from witness_rag.ingest.csv_exporter import NormalizedEdge, NormalizedGraph, NormalizedNode
    from witness_rag.ingest.schema_profiler import compute_schema_hash, profile_normalized_graph
    from witness_rag.neo4j.schema_registry import SchemaRepairError, SchemaSymbolRegistry

    graph = NormalizedGraph(
        name="g", benchmark="cypherbench", domain_id_property="eid", dataset_commit_sha="x",
        nodes=[
            NormalizedNode(domain_id="t1", labels=("Terrorist",),
                           properties={"name": "A", "country_of_citizenship": ["X"]}),
            NormalizedNode(domain_id="a1", labels=("Attack",), properties={"name": "B"}),
        ],
        edges=[NormalizedEdge(src_id="a1", dst_id="t1", rel_type="perpetratedBy")],
    )
    profile = profile_normalized_graph(graph)
    reg = SchemaSymbolRegistry.from_manifest(GraphManifest(
        db_snapshot_id="s", db_uuid="u", schema_hash=compute_schema_hash(profile),
        embedding_model_id="m", embedding_dim=4, dataset_commit_sha="c",
        schema_profile=profile, domain_id_property="eid",
    ))
    with pytest.raises(SchemaRepairError) as exc_info:
        reg.resolve_rel("country_of_citizenship")
    msg = str(exc_info.value)
    assert "property" in msg and "Terrorist" in msg and "answer_fields" in msg


def test_table_submission_coverage_includes_source_pool_lineage() -> None:
    """AGGREGATE_PROJECT(source_handle=p_2) is seeded by p_2, so the anchor pinned at p_1
    constrains the table; Clause-to-AST coverage must see the whole lineage (observed live:
    every such chain was rejected with CLAUSE_TO_AST_COVERAGE_FAILED for the anchor clause).
    """
    script = [
        _HAPPY_TOOL_SCRIPT[0],
        _HAPPY_TOOL_SCRIPT[1],
        _tool_call_step(
            "AGGREGATE_PROJECT",
            {"source_handle": "p_2", "root_label": "Project", "return_fields": ["name"],
             "clause_ids": ["c2"]},
            call_id="t3",
        ),
        _tool_call_step(
            "SUBMIT_WITNESS", {"target_handle": "s_1", "claimed_clause_ids": ["c1", "c2"]},
            call_id="t4",
        ),
    ]
    orch, _ = _planned_orchestrator(script)
    req = QueryRequest(
        query_id="q_table", query="Which projects does Alice lead?",
        output_mode=OutputMode.EXACT_TABLE,
    )
    res = orch.run(req, clause_plan=_make_two_clause_plan())
    assert not any("CLAUSE_TO_AST_COVERAGE_FAILED" in d for d in res.trace.error_diagnostics), (
        res.trace.error_diagnostics
    )
    # Coverage passes; the next gate is the designed spot-check for element-id-seeded tables
    # (this script never sends spot_check_ack_hash).
    assert "SPOT_CHECK_REQUIRED" in res.trace.error_diagnostics[0]


def test_hard_clause_bound_only_off_lineage_is_not_evidence() -> None:
    """A clause grounded on a sibling branch does not constrain the submitted handle.

    Observed live: c3 'employs shotgun' was bound to p_3/p_4, the agent submitted p_2 (every
    attack in Norway) and the verifier accepted it because c3 was GROUNDED somewhere.
    """
    script = [
        _HAPPY_TOOL_SCRIPT[0],
        _tool_call_step(
            "TYPED_EXPAND",
            {"source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT",
             "target_label": "Project"},
            call_id="t2",
        ),
        _tool_call_step(
            "TYPED_EXPAND",
            {"source_handle": "p_2", "rel_type": "WON", "direction": "OUT",
             "target_label": "Award", "clause_ids": ["c2"]},
            call_id="t3",
        ),
        _tool_call_step(
            "SUBMIT_WITNESS", {"target_handle": "p_2", "claimed_clause_ids": ["c1", "c2"]},
            call_id="t4",
        ),
    ]
    orch, _ = _planned_orchestrator(script)
    res = orch.run(_REQ_PLAN, clause_plan=_make_two_clause_plan())
    assert res.artifact.completion_status != CompletionStatus.VERIFIED_COMPLETE
    rejection = next(d for d in res.trace.error_diagnostics if "VERIFIER_REJECTED" in d)
    assert "MISSING_HARD_CLAUSES" in rejection and "'c2'" in rejection


def test_exact_table_rejects_ambiguous_anchor_pool() -> None:
    """EXACT_TABLE answers name one entity per ANCHOR_ENTITY clause; a fuzzy top-k anchor pool
    (observed live: 25 'Ukraine' search hits fed into PATTERN_INTERSECT) leaks other entities'
    rows into the table, so the anchor clause is not evidenced until the pool is narrowed.
    """
    broad_anchor = {
        "mode": "exact_prop", "labels": ["Person"],
        "prop_filters": [{"prop": "name", "op": "IS_NOT_NULL"}], "clause_ids": ["c1"],
    }
    script = [
        _tool_call_step("ANCHOR_SEARCH", broad_anchor, call_id="t1"),
        _tool_call_step(
            "TYPED_EXPAND",
            {"source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT",
             "target_label": "Project", "clause_ids": ["c2"]},
            call_id="t2",
        ),
        _tool_call_step(
            "SUBMIT_WITNESS", {"target_handle": "p_2", "claimed_clause_ids": ["c1", "c2"]},
            call_id="t3",
        ),
    ]
    orch, _ = _planned_orchestrator(script)
    req = QueryRequest(
        query_id="q_amb", query="Which projects does Alice lead?",
        output_mode=OutputMode.EXACT_TABLE,
    )
    res = orch.run(req, clause_plan=_make_two_clause_plan())
    assert res.artifact.completion_status != CompletionStatus.VERIFIED_COMPLETE
    rejection = next(d for d in res.trace.error_diagnostics if "VERIFIER_REJECTED" in d)
    assert "MISSING_HARD_CLAUSES" in rejection and "'c1'" in rejection


def _compile_first_orchestrator(
    script: list[Any],
) -> tuple[WitnessAgentOrchestrator, _RecordingAdapter]:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    rec = _RecordingAdapter(DeterministicMockLLMAdapter(script=script, model_id="mock-cf"))
    orch = WitnessAgentOrchestrator(
        llm_adapter=rec, executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=10, regime_a_compile_first=True),
    )
    return orch, rec


_COMPILE_FIRST_SCRIPT = [
    _tool_call_step(
        "AGGREGATE_PROJECT",
        {"root_var": "person", "root_label": "Person",
         "root_filters": [{"prop": "name", "op": "=", "value": "Alice"}],
         "hops": [{"src_var": "person", "rel_var": "r", "dst_var": "project",
                   "rel_type": "LEADS", "direction": "OUT", "dst_label": "Project"}],
         "target_var": "project", "return_fields": ["project.name"],
         "clause_ids": ["c1", "c2"]},
        call_id="t1",
    ),
    _tool_call_step(
        "SUBMIT_WITNESS", {"target_handle": "s_1", "claimed_clause_ids": ["c1", "c2"]},
        call_id="t2",
    ),
]

_REQ_TABLE = QueryRequest(
    query_id="q_cf", query="Which projects does Alice lead?",
    output_mode=OutputMode.EXACT_TABLE,
)


def test_regime_a_compile_first_forces_one_aggregate_project_then_submits() -> None:
    """EXACT_TABLE: the first tool turn is constrained to AGGREGATE_PROJECT (whole question as
    one AST), so a correct table is verified in 2 steps instead of a 5-8 step chain."""
    orch, rec = _compile_first_orchestrator(list(_COMPILE_FIRST_SCRIPT))
    res = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())

    assert rec.kwargs[0]["tool_choice"] == {
        "type": "function", "function": {"name": "AGGREGATE_PROJECT"},
    }
    assert rec.kwargs[1].get("tool_choice") is None  # only the first turn is constrained
    assert "COMPILE-FIRST" in rec.calls[0][1]["content"]
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE, (
        res.trace.error_diagnostics
    )
    assert res.steps_used == 2


def test_compile_first_does_not_apply_to_ranked_entities() -> None:
    orch, rec = _compile_first_orchestrator(list(_HAPPY_TOOL_SCRIPT))
    orch.run(_REQ_PLAN, clause_plan=_make_two_clause_plan())
    assert all(kw.get("tool_choice") is None for kw in rec.kwargs)
    assert "COMPILE-FIRST" not in rec.calls[0][1]["content"]


@pytest.mark.parametrize("builder", ["build_answer_proof", "match_question"])
def test_a_failing_witness_label_never_costs_a_table_answer(
    builder: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    orch, _ = _compile_first_orchestrator(list(_COMPILE_FIRST_SCRIPT))
    expected = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan()).artifact
    assert expected.evidence_level == EvidenceLevel.PROVEN
    assert expected.question_match is not None

    def broken(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("database went away")

    monkeypatch.setattr(orchestrator_module, builder, broken)
    orch, _ = _compile_first_orchestrator(list(_COMPILE_FIRST_SCRIPT))
    res = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert res.artifact.clause_proofs == expected.clause_proofs
    assert res.artifact.question_match is None
    assert any("WITNESS_LABEL_ERROR: RuntimeError" in e for e in res.trace.error_diagnostics)


def test_a_failing_witness_label_never_costs_a_ranked_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("database went away")

    monkeypatch.setattr(orchestrator_module, "build_answer_cover", broken)
    orch, _ = _compile_first_orchestrator(list(_HAPPY_TOOL_SCRIPT))
    res = orch.run(_REQ_PLAN, clause_plan=_make_two_clause_plan())
    assert res.artifact.ranked_candidates
    assert res.artifact.answer_cover is None
    assert any("WITNESS_LABEL_ERROR: RuntimeError" in e for e in res.trace.error_diagnostics)


def test_compile_first_ignores_hallucinated_source_handle() -> None:
    """The schema-constrained first turn has no pools yet; models still fill `source_handle`
    (observed live: 's_0' -> UNKNOWN_HANDLE on 21/100 queries). It is dropped."""
    script = list(_COMPILE_FIRST_SCRIPT)
    first = json.loads(json.dumps(script[0]))
    fn = first["tool_calls"][0]["function"]
    args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
    args["source_handle"] = "s_0"
    fn["arguments"] = json.dumps(args)
    orch, _ = _compile_first_orchestrator([first, script[1]])
    res = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())
    assert res.trace.steps[0].error_code is None, res.trace.steps[0].observation_summary
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE


def _run_aggregate(args: dict[str, Any]) -> Any:
    from witness_rag.memory.workspace import Workspace

    _, executor, _, snapshot_id = _make_diamond_components(output_mode=OutputMode.EXACT_TABLE)
    executor.output_mode = OutputMode.EXACT_TABLE
    return executor.execute(
        OperatorName.AGGREGATE_PROJECT, args, Workspace(db_snapshot_id=snapshot_id),
        clause_plan=_make_two_clause_plan(), max_steps=10,
    )


def _leads_query(name: str, *, root_label: str = "Person") -> dict[str, Any]:
    eq = [{"prop": "name", "op": "=", "value": name}]
    return {
        "root_var": "person", "root_label": root_label, "root_filters": eq,
        "hops": [{"src_var": "person", "rel_var": "r", "dst_var": "project",
                  "rel_type": "LEADS", "direction": "OUT", "dst_label": "Project",
                  "dst_filters": eq}],
        "target_var": "project", "return_fields": ["project.name"],
    }


def test_aggregate_resolves_name_filter_duplicated_on_both_ends_by_data() -> None:
    """Observed live: a schema-constrained AGGREGATE_PROJECT copies one name onto the root AND
    a hop. Which end it names is decided by probing the data, keeping only the matching end."""
    root_named = _run_aggregate(_leads_query("Alice"))
    assert root_named.ok and root_named.total_matched > 0
    assert any("FILTER_REPAIR" in n for n in root_named.extra_notes)

    hop_named = _run_aggregate(_leads_query("BridgeAlpha"))
    assert hop_named.ok and [r["project_name"] for r in hop_named.raw_rows] == ["BridgeAlpha"]


def test_aggregate_zero_rows_reports_which_equality_filter_matches_nothing() -> None:
    res = _run_aggregate({
        "root_label": "Project", "root_filters": [{"prop": "name", "op": "=", "value": "Alice"}],
        "return_fields": ["n0.name"],
    })
    assert res.ok and res.total_matched == 0
    note = next(n for n in res.extra_notes if "ZERO_ROW_DIAGNOSIS" in n)
    assert "Project.name = 'Alice'" in note and "Person" in note


def test_aggregate_moves_node_property_edge_filter_to_destination() -> None:
    """Observed live: `employs` edges have no properties, yet `r1.name = 'rifle'` compiled and
    returned 0 rows. A filter on a property the edge type lacks but the destination has
    belongs on the destination node."""
    args = _leads_query("Alice")
    args["hops"][0]["dst_filters"] = []
    args["hops"][0]["edge_filters"] = [{"prop": "name", "op": "=", "value": "BridgeAlpha"}]
    res = _run_aggregate(args)
    assert res.ok, res.error_message
    assert [r["project_name"] for r in res.raw_rows] == ["BridgeAlpha"]
    assert any("FILTER_REPAIR" in n and "edge" in n for n in res.extra_notes)
