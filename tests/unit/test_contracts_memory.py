"""Unit tests for U1: Typed contracts, immutable working memory, ProvenanceDAG, and sanitizer."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from witness_rag.contracts import (
    ALL_OPERATORS,
    REDACTED,
    AbsenceCertificate,
    AggregateResult,
    BudgetConfig,
    CacheMetadata,
    CandidateEvidenceRecord,
    Clause,
    ClauseClassAuditDetail,
    ClauseClassMinimalityReport,
    ClauseMode,
    ClausePlan,
    ClauseProofs,
    ClauseStatus,
    ClauseType,
    ClauseUpdate,
    CompletionStatus,
    EntityRef,
    GraphManifest,
    GroupWitness,
    MinimalityAudit,
    OperatorName,
    OperatorStepRecord,
    OptimalityCertificate,
    OutputMode,
    Phase1RegimeABindings,
    Phase1RegimeBPool,
    PlanRevision,
    PositiveBinding,
    QueryRequest,
    RankedCandidate,
    Regime,
    RelationTripleProfile,
    RetrievalTrace,
    SchemaProfile,
    TokenUsage,
    WitnessArtifact,
    WitnessEdge,
    WitnessNode,
    WitnessRankTier2Verdict,
    WitnessSubgraph,
    sanitize_text,
    sanitize_value,
)
from witness_rag.memory import PoolEntry, Workspace


def _sample_clause_plan() -> ClausePlan:
    return ClausePlan(
        clauses=(
            Clause(
                clause_id="c1",
                type=ClauseType.ANCHOR_ENTITY,
                mode=ClauseMode.HARD,
                target_role="anchor_drug",
                description="Pin aspirin entity",
            ),
            Clause(
                clause_id="c2",
                type=ClauseType.STRUCTURAL_REL,
                mode=ClauseMode.HARD,
                target_role="indication_disease",
                description="Connected via INDICATION edge",
            ),
            Clause(
                clause_id="c3",
                type=ClauseType.SEMANTIC_TEXT,
                mode=ClauseMode.SOFT,
                target_role="side_effect_profile",
                description="Mentions low hepatic toxicity",
            ),
        )
    )


def _sample_minimality_audit() -> MinimalityAudit:
    return MinimalityAudit(
        passed=True,
        by_clause_class=ClauseClassMinimalityReport(
            monotone_positive=ClauseClassAuditDetail(
                checked_count=2, passed_count=2, passed=True
            ),
            non_monotone_cert=ClauseClassAuditDetail(
                checked_count=1, passed_count=1, passed=True
            ),
            soft_semantic=ClauseClassAuditDetail(
                checked_count=1, passed_count=1, passed=True
            ),
        ),
        trace_nodes=25,
        witness_nodes=3,
        compression_ratio=0.88,
    )


def test_operator_algebra_has_exact_11_cisc_operators() -> None:
    assert len(ALL_OPERATORS) == 11
    expected = {
        "SCHEMA_INSPECT",
        "SAMPLE_VALUES",
        "ANCHOR_SEARCH",
        "TYPED_EXPAND",
        "PATTERN_INTERSECT",
        "SET_COMBINE",
        "CHECK_ABSENCE",
        "AGGREGATE_PROJECT",
        "INSPECT_NODES",
        "SCORE_SEMANTIC",
        "SUBMIT_WITNESS",
    }
    assert {op.value for op in ALL_OPERATORS} == expected


def test_workspace_immutability_handles_provenance_dag_and_state_digest() -> None:
    ws0 = Workspace(db_snapshot_id="snap_prime_v1")
    plan = _sample_clause_plan()

    drug_ref = EntityRef(
        label="DRUG",
        domain_id=101,
        canonical_name="Aspirin",
        element_id="4:abc:101",
    )
    ws1, p1 = ws0.allocate_pool(
        operator=OperatorName.ANCHOR_SEARCH,
        entries=(
            PoolEntry(
                domain_id=101,
                element_id="4:abc:101",
                labels=("DRUG",),
                display_name="Aspirin",
                score=0.95,
                is_candidate=True,
            ),
        ),
        arguments={"query": "Aspirin", "field_scope": "identity"},
        pinned_entities=(drug_ref,),
        bound_clause_ids=("c1",),
    )
    assert p1 == "p_1"
    assert ws0.step_index == 0 and ws0.pools == {}  # Original workspace remains frozen
    assert ws1.step_index == 1 and ws1.get_pool("p_1").domain_ids() == (101,)

    cert = AbsenceCertificate(
        clause_id="c_neg",
        subject_element_id="4:abc:101",
        subject_domain_id=101,
        forbidden_rel="CONTRAINDICATION",
        direction="OUT",
        forbidden_target_label="DISEASE",
        verified_absent=True,
        checked_candidate_count=1,
    )
    ws2, p2 = ws1.allocate_pool(
        operator=OperatorName.CHECK_ABSENCE,
        entries=ws1.get_pool(p1).entries,
        parent_handles=(p1,),
        arguments={"pool_id": p1, "forbidden_rel": "CONTRAINDICATION"},
        absence_certificates=(cert,),
        bound_clause_ids=("c2",),
    )
    assert p2 == "p_2"

    ws3, s1 = ws2.allocate_table(
        operator=OperatorName.AGGREGATE_PROJECT,
        columns=("drug_name", "disease_count"),
        rows=({"drug_name": "Aspirin", "disease_count": 4},),
        parent_handles=(p2,),
        scalar_value=4,
        group_witnesses=(
            GroupWitness(
                clause_id="c2",
                group_key={"drug_name": "Aspirin"},
                agg_fn="COUNT",
                agg_value=4,
                exact_cardinality=4,
                sampled_member_element_ids=("4:abc:201", "4:abc:202"),
                truncated=False,
            ),
        ),
        optimality_certificates=(
            OptimalityCertificate(
                clause_id="c2",
                sort_by="disease_count",
                sort_dir="DESC",
                winner_element_ids=("4:abc:101",),
                winner_value=4,
                runner_up_value=2,
                total_compared=10,
            ),
        ),
    )
    assert s1 == "s_1"

    ws4 = ws3.record_inspection(
        operator=OperatorName.INSPECT_NODES,
        parent_handles=(p2,),
        arguments={"pool_id": p2},
        touched_element_ids=("4:abc:101",),
        touched_domain_ids=(101,),
    )
    assert ws4.step_index == 4

    lineage = ws4.provenance_dag.lineage_for_handle(s1)
    assert [n.operator for n in lineage] == [
        OperatorName.ANCHOR_SEARCH,
        OperatorName.CHECK_ABSENCE,
        OperatorName.AGGREGATE_PROJECT,
    ]
    assert ws4.provenance_dag.all_pinned_entities() == (drug_ref,)
    assert len(ws4.provenance_dag.all_absence_certificates()) == 1

    grounded_plan = plan.mark_grounded("c1", bound_handle=p1, pinned_entities=(drug_ref,))
    digest = ws4.build_state_digest(clause_plan=grounded_plan, max_steps=10)
    assert digest.step_index == 4
    assert digest.steps_remaining == 6
    assert digest.pinned_entity_count == 1
    assert digest.clause_statuses["c1"] == ClauseStatus.GROUNDED
    assert digest.clause_statuses["c2"] == ClauseStatus.PENDING
    assert len(digest.pools) == 2
    assert len(digest.tables) == 1


def test_clause_plan_revision_rules_and_hard_to_soft_ban() -> None:
    plan = _sample_clause_plan()
    assert plan.has_soft_clauses() is True
    assert len(plan.hard_clauses()) == 2
    assert len(plan.ungrounded_hard_clauses()) == 2

    # Valid revision: update role, upgrade SOFT -> HARD, and add new clause.
    valid_rev = PlanRevision(
        reason="Refine relation target role and tighten semantic constraint",
        update_clauses=(
            ClauseUpdate(clause_id="c2", target_role="verified_indication"),
            ClauseUpdate(clause_id="c3", mode=ClauseMode.HARD),
        ),
        add_clauses=(
            Clause(
                clause_id="c4",
                type=ClauseType.NEGATION_ABSENCE,
                mode=ClauseMode.HARD,
                target_role="no_contraindication",
            ),
        ),
    )
    revised = plan.apply_revision(valid_rev)
    assert revised.revision_count == 1
    assert revised.get_clause("c2").target_role == "verified_indication"
    assert revised.get_clause("c3").mode == ClauseMode.HARD
    assert revised.has_soft_clauses() is False
    assert revised.get_clause("c4").type == ClauseType.NEGATION_ABSENCE

    # Forbidden revision: HARD -> SOFT downgrade must raise ValueError.
    bad_rev = PlanRevision(
        reason="Attempt to relax HARD structural clause",
        update_clauses=(ClauseUpdate(clause_id="c2", mode=ClauseMode.SOFT),),
    )
    with pytest.raises(ValueError, match="HARD -> SOFT"):
        plan.apply_revision(bad_rev)


def test_witness_artifact_and_retrieval_trace_jsonl_roundtrip() -> None:
    node = WitnessNode(
        domain_id=42,
        element_id="4:snap:42",
        labels=("DRUG",),
        projected_props={"name": "Aspirin", "fda_approved": True},
        is_candidate=True,
    )
    edge = WitnessEdge(
        edge_id="5:snap:900",
        src="4:snap:42",
        tgt="4:snap:99",
        rel_type="INDICATION",
        projected_props={"evidence": "clinical"},
    )
    subgraph = WitnessSubgraph(
        nodes=(node,),
        edges=(edge,),
        witness_truncated=False,
        group_cardinality=1,
    )
    artifact = WitnessArtifact(
        trace_id="trace_001",
        db_snapshot_id="snap_prime_v1",
        output_mode=OutputMode.RANKED_ENTITIES,
        regime=Regime.REGIME_B,
        completion_status=CompletionStatus.VERIFIED_COMPLETE,
        witness_subgraph=subgraph,
        clause_proofs=ClauseProofs(
            positive_bindings=(
                PositiveBinding(
                    clause_id="c1",
                    node_element_ids=("4:snap:42",),
                    edge_ids=("5:snap:900",),
                    referenced_props=("name",),
                ),
            ),
        ),
        ranked_candidates=(
            RankedCandidate(
                domain_id=42,
                element_id="4:snap:42",
                score=0.92,
                rank=1,
                witness_slice=subgraph,
                clause_satisfaction_mask={"c1": True, "c2": True, "c3": True},
                tier1_score=0.87,
                tier2_rank=1,
            ),
        ),
        minimality_audit=_sample_minimality_audit(),
    )

    line = artifact.to_jsonl()
    restored = WitnessArtifact.from_jsonl(line)
    assert restored == artifact
    assert restored.ranked_candidates[0].domain_id == 42

    plan = _sample_clause_plan()
    req = QueryRequest(
        query_id="q_1",
        query="Find drugs indicated for pain with low hepatic toxicity",
        output_mode=OutputMode.RANKED_ENTITIES,
        budget_config=BudgetConfig(max_steps=10),
    )
    trace = RetrievalTrace(
        trace_id="trace_001",
        db_snapshot_id="snap_prime_v1",
        request=req,
        output_mode=OutputMode.RANKED_ENTITIES,
        regime=Regime.REGIME_B,
        completion_status=CompletionStatus.VERIFIED_COMPLETE,
        initial_plan=plan,
        final_plan=plan.mark_grounded("c1", bound_handle="p_1"),
        steps=(
            OperatorStepRecord(
                step_index=1,
                operator=OperatorName.ANCHOR_SEARCH,
                arguments={"query": "pain drug", "field_scope": "both"},
                output_handle="p_1",
                observation_summary="Found 10 candidates",
                observation_tokens=180,
            ),
        ),
        phase1_regime_b=Phase1RegimeBPool(
            pool_nodes=(node,),
            pool_edges=(edge,),
            candidates=(
                CandidateEvidenceRecord(
                    domain_id=42,
                    element_id="4:snap:42",
                    labels=("DRUG",),
                    is_candidate=True,
                    identity_score=0.88,
                    context_score=0.79,
                    structural_score=1.0,
                    clause_scores={"c3": 0.79},
                    clause_satisfaction_mask={"c1": True, "c2": True},
                    supporting_node_ids=("4:snap:42",),
                    supporting_edge_ids=("5:snap:900",),
                ),
            ),
            soft_thresholds={"c3": 0.5},
        ),
        witness_rank_tier2=WitnessRankTier2Verdict(
            model_id="Qwen/Qwen3-14B",
            prompt_hash="abc123",
            ranked_element_ids=("4:snap:42",),
            rationales={"4:snap:42": "Satisfies indication edge and safety text"},
            prompt_tokens=1800,
            completion_tokens=120,
        ),
        final_artifact=artifact,
        cache_metadata=CacheMetadata(model_id="Qwen/Qwen3-14B", seed=42, trajectory_idx=0),
        token_usage=TokenUsage(prompt_tokens=2100, completion_tokens=300, thinking_tokens=400),
    )
    trace_line = trace.to_jsonl()
    restored_trace = RetrievalTrace.from_jsonl(trace_line)
    assert restored_trace == trace
    assert restored_trace.witness_rank_tier2 is not None
    assert restored_trace.witness_rank_tier2.ranked_element_ids == ("4:snap:42",)


def test_empty_verified_and_partial_budget_exhausted_statuses() -> None:
    empty_ok = WitnessArtifact(
        trace_id="trace_empty",
        db_snapshot_id="snap_cb_v1",
        output_mode=OutputMode.EXACT_TABLE,
        regime=Regime.REGIME_A,
        completion_status=CompletionStatus.EMPTY_VERIFIED,
        clause_proofs=ClauseProofs(
            aggregate_results=AggregateResult(columns=("cnt",), rows=({"cnt": 0},))
        ),
        minimality_audit=MinimalityAudit(
            passed=True, trace_nodes=0, witness_nodes=0, compression_ratio=0.0
        ),
    )
    assert empty_ok.completion_status == CompletionStatus.EMPTY_VERIFIED

    partial = WitnessArtifact(
        trace_id="trace_partial",
        db_snapshot_id="snap_cb_v1",
        output_mode=OutputMode.EXACT_TABLE,
        regime=Regime.REGIME_A,
        completion_status=CompletionStatus.PARTIAL_BUDGET_EXHAUSTED,
        clause_proofs=ClauseProofs(unverified_clauses=("c2",)),
        minimality_audit=MinimalityAudit(
            passed=False, trace_nodes=10, witness_nodes=4, compression_ratio=0.6
        ),
    )
    assert partial.clause_proofs.unverified_clauses == ("c2",)

    # PARTIAL_BUDGET_EXHAUSTED without unverified_clauses must fail validation.
    with pytest.raises(ValidationError, match="unverified_clause"):
        WitnessArtifact(
            trace_id="trace_bad_partial",
            db_snapshot_id="snap_cb_v1",
            output_mode=OutputMode.EXACT_TABLE,
            regime=Regime.REGIME_A,
            completion_status=CompletionStatus.PARTIAL_BUDGET_EXHAUSTED,
            minimality_audit=MinimalityAudit(
                passed=False, trace_nodes=10, witness_nodes=4, compression_ratio=0.6
            ),
        )


def test_validation_rejects_missing_snapshot_id_and_invalid_status() -> None:
    with pytest.raises(ValidationError):
        WitnessArtifact(
            trace_id="trace_bad",
            db_snapshot_id="",
            output_mode=OutputMode.EXACT_TABLE,
            regime=Regime.REGIME_A,
            completion_status=CompletionStatus.VERIFIED_COMPLETE,
            minimality_audit=_sample_minimality_audit(),
        )

    with pytest.raises(ValidationError):
        WitnessArtifact.model_validate(
            {
                "trace_id": "trace_bad_status",
                "db_snapshot_id": "snap_1",
                "output_mode": "EXACT_TABLE",
                "regime": "REGIME_A",
                "completion_status": "MADE_UP_STATUS",
                "minimality_audit": _sample_minimality_audit().model_dump(),
            }
        )

    # QueryRequest must forbid disabling SUBMIT_WITNESS.
    with pytest.raises(ValidationError, match="SUBMIT_WITNESS"):
        QueryRequest(
            query_id="q_bad",
            query="Test",
            output_mode=OutputMode.EXACT_TABLE,
            enabled_operators=(OperatorName.ANCHOR_SEARCH,),
        )

    # ProvenanceDAG must reject unknown parent handles.
    ws = Workspace(db_snapshot_id="snap_1")
    with pytest.raises(KeyError, match="p_99"):
        ws.allocate_pool(
            operator=OperatorName.TYPED_EXPAND,
            entries=(),
            parent_handles=("p_99",),
        )


def test_graph_manifest_and_schema_profile_contract() -> None:
    manifest = GraphManifest(
        db_snapshot_id="cb_terrorist_attack_2026",
        db_uuid="11111111-2222-3333-4444-555555555555",
        schema_hash="sha256:deadbeef",
        embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
        embedding_dim=1024,
        dataset_commit_sha="a1b2c3d4",
        domain_id_property="eid",
        schema_profile=SchemaProfile(
            node_labels=("COUNTRY", "ATTACK"),
            node_counts={"COUNTRY": 50, "ATTACK": 200},
            relation_profiles=(
                RelationTripleProfile(
                    src_label="COUNTRY",
                    rel_type="HAS_DIPLOMATIC_RELATION",
                    dst_label="COUNTRY",
                    edge_count=400,
                    reciprocity=1.0,
                    median_out_deg=8.0,
                    p99_out_deg=24.0,
                    is_many_to_one=False,
                    has_self_loops=False,
                ),
            ),
            enum_samples={"ATTACK.weapon_type": ("Explosives", "Firearms", "Melee")},
        ),
    )
    roundtrip = GraphManifest.model_validate_json(manifest.model_dump_json())
    assert roundtrip == manifest
    assert roundtrip.schema_profile.relation_profiles[0].reciprocity == 1.0


def test_centralized_secret_sanitizer_blocks_leaks_in_traces_and_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-supersecretvalue123456")
    monkeypatch.setenv("NEO4J_AUTH", "neo4j/MyUltraSecretNeo4jPass!")
    monkeypatch.setenv("HF_TOKEN", "hf_VerySecretHuggingFaceToken999")

    raw_error = (
        "ConnectionError: Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig "
        "to bolt://neo4j:MyUltraSecretNeo4jPass!@127.0.0.1:7687 "
        "with key sk-live-supersecretvalue123456 and hf_VerySecretHuggingFaceToken999"
    )
    cleaned = sanitize_text(raw_error)
    assert "MyUltraSecretNeo4jPass!" not in cleaned
    assert "sk-live-supersecretvalue123456" not in cleaned
    assert "hf_VerySecretHuggingFaceToken999" not in cleaned
    assert "eyJhbGciOiJIUzI1NiJ9" not in cleaned
    assert REDACTED in cleaned

    nested = sanitize_value(
        {
            "Authorization": "Bearer secret-abc",
            "x-api-key": "top-secret",
            "neo4j_password": "plain-password",
            "safe_field": "bolt://neo4j:InlinePwd99@127.0.0.1:7687",
            "nested": [{"api_token": "tok123", "msg": "ok"}],
        }
    )
    assert nested["Authorization"] == REDACTED
    assert nested["x-api-key"] == REDACTED
    assert nested["neo4j_password"] == REDACTED
    assert "InlinePwd99" not in nested["safe_field"]
    assert nested["nested"][0]["api_token"] == REDACTED
    assert nested["nested"][0]["msg"] == "ok"

    # End-to-end check inside RetrievalTrace.to_jsonl()
    plan = _sample_clause_plan()
    req = QueryRequest(
        query_id="q_sec",
        query="Test secret redaction",
        output_mode=OutputMode.EXACT_TABLE,
    )
    trace = RetrievalTrace(
        trace_id="trace_sec",
        db_snapshot_id="snap_sec",
        request=req,
        output_mode=OutputMode.EXACT_TABLE,
        regime=Regime.REGIME_A,
        completion_status=CompletionStatus.TIMEOUT_FALLBACK,
        initial_plan=plan,
        final_plan=plan,
        phase1_regime_a=Phase1RegimeABindings(compiled_psjs_cypher="MATCH (n) RETURN n"),
        cache_metadata=CacheMetadata(model_id="local/qwen3-14b"),
        error_diagnostics=(raw_error,),
    )
    jsonl = trace.to_jsonl()
    parsed = json.loads(jsonl)
    assert "MyUltraSecretNeo4jPass!" not in jsonl
    assert "sk-live-supersecretvalue123456" not in jsonl
    assert "hf_VerySecretHuggingFaceToken999" not in jsonl
    assert "eyJhbGciOiJIUzI1NiJ9" not in jsonl
    assert REDACTED in parsed["error_diagnostics"][0]
