"""Integration tests for U8 zero-LLM/zero-Neo4j offline replay, CLIs, and KTD7/R14 gates."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from scripts.precompute_gold_refs import main as precompute_main
from scripts.replay_ablations import main as replay_main
from scripts.run_experiment import main as run_exp_main
from scripts.run_experiment import sanitize_and_write_report, validate_experiment_split
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseStatus,
    ClauseType,
    OutputMode,
    QueryRequest,
)
from witness_rag.contracts.trace import (
    CacheMetadata,
    CandidateEvidenceRecord,
    Phase1RegimeABindings,
    Phase1RegimeBPool,
    ProvenanceDagSnapshot,
    RetrievalTrace,
)
from witness_rag.contracts.witness import (
    CompletionStatus,
    Regime,
    WitnessEdge,
    WitnessNode,
)
from witness_rag.eval.gold_provenance import GoldReferenceRecord
from witness_rag.eval.offline_replay import (
    NetworkIsolationGuard,
    OfflineReplayError,
    OfflineReplayNetworkError,
    replay_offline_ablations,
)
from witness_rag.infra.container_manager import TestSplitGuardError


def _build_regime_a_trace(qid: str, snapshot_id: str) -> RetrievalTrace:
    plan = ClausePlan(
        clauses=(
            Clause(
                clause_id="c1",
                type=ClauseType.ANCHOR_ENTITY,
                mode=ClauseMode.HARD,
                target_role="person",
                status=ClauseStatus.GROUNDED,
            ),
            Clause(
                clause_id="c2",
                type=ClauseType.STRUCTURAL_REL,
                mode=ClauseMode.HARD,
                target_role="award",
                status=ClauseStatus.GROUNDED,
            ),
        )
    )
    # Minimal path a1 -> b1 -> t1 plus distractor nodes d1, d2 in Phase 1 trace
    nodes = (
        WitnessNode(
            domain_id="a1",
            element_id="n_a1",
            labels=("Person",),
            projected_props={"name": "Alice", "bio": "Extra unreferenced bio text " * 25},
        ),
        WitnessNode(
            domain_id="b1",
            element_id="n_b1",
            labels=("Project",),
            projected_props={"name": "Alpha", "notes": "Unreferenced project notes " * 25},
        ),
        WitnessNode(
            domain_id="t1",
            element_id="n_t1",
            labels=("Award",),
            projected_props={"name": "TargetPrize", "details": "Long extra text " * 25},
        ),
        WitnessNode(
            domain_id="d1",
            element_id="n_d1",
            labels=("Project",),
            projected_props={"name": "Distractor1", "notes": "Noise " * 30},
        ),
        WitnessNode(
            domain_id="d2",
            element_id="n_d2",
            labels=("Award",),
            projected_props={"name": "DistractorAward", "notes": "Noise " * 30},
        ),
    )
    edges = (
        WitnessEdge(edge_id="e1", src="n_a1", tgt="n_b1", rel_type="LEADS"),
        WitnessEdge(edge_id="e2", src="n_b1", tgt="n_t1", rel_type="WON"),
        WitnessEdge(edge_id="e3", src="n_a1", tgt="n_d1", rel_type="LEADS"),
        WitnessEdge(edge_id="e4", src="n_d1", tgt="n_d2", rel_type="WON"),
    )
    return RetrievalTrace(
        trace_id=f"tr_{qid}",
        db_snapshot_id=snapshot_id,
        request=QueryRequest(
            query_id=qid, query="Which award did Alice reach?", output_mode=OutputMode.EXACT_TABLE
        ),
        output_mode=OutputMode.EXACT_TABLE,
        regime=Regime.REGIME_A,
        completion_status=CompletionStatus.VERIFIED_COMPLETE,
        initial_plan=plan,
        final_plan=plan,
        provenance_dag=ProvenanceDagSnapshot(
            touched_element_ids=tuple(n.element_id for n in nodes),
            touched_domain_ids=tuple(n.domain_id for n in nodes),
        ),
        phase1_regime_a=Phase1RegimeABindings(
            compiled_psjs_cypher=(
                "MATCH (p:Person)-[:LEADS]->(pr:Project)-[:WON]->(a:Award) RETURN DISTINCT a.name"
            ),
            distinct_semantics=True,
            raw_rows=({"award_name": "TargetPrize"},),
            captured_nodes=nodes,
            captured_edges=edges,
            clause_node_map={"c1": ("n_a1",), "c2": ("n_b1", "n_t1")},
            clause_edge_map={"c2": ("e1", "e2")},
            clause_prop_map={"c1": ("name",), "c2": ("name",)},
        ),
        cache_metadata=CacheMetadata(model_id="qwen3-14b-awq", seed=42, trajectory_idx=0),
    )


def _build_regime_b_trace(qid: str, snapshot_id: str) -> RetrievalTrace:
    plan = ClausePlan(
        clauses=(
            Clause(
                clause_id="c1",
                type=ClauseType.ANCHOR_ENTITY,
                mode=ClauseMode.HARD,
                target_role="anchor",
                status=ClauseStatus.GROUNDED,
            ),
            Clause(
                clause_id="c2",
                type=ClauseType.SEMANTIC_TEXT,
                mode=ClauseMode.SOFT,
                target_role="target_entity",
                status=ClauseStatus.GROUNDED,
            ),
        )
    )
    nodes = (
        WitnessNode(
            domain_id=1,
            element_id="n1",
            labels=("Drug",),
            projected_props={"name": "SafeCure", "description": "Treats hypertension safely."},
            is_candidate=True,
        ),
        WitnessNode(
            domain_id=2,
            element_id="n2",
            labels=("Disease",),
            projected_props={"name": "Hypertension", "description": "High blood pressure."},
            is_candidate=False,
        ),
        WitnessNode(
            domain_id=3,
            element_id="n3",
            labels=("Drug",),
            projected_props={"name": "NoiseDrug", "description": "Unrelated filler " * 40},
            is_candidate=True,
        ),
    )
    edges = (
        WitnessEdge(edge_id="e_12", src="n1", tgt="n2", rel_type="TREATS"),
        WitnessEdge(edge_id="e_32", src="n3", tgt="n2", rel_type="RELATED_TO"),
    )
    candidates = (
        CandidateEvidenceRecord(
            domain_id=1,
            element_id="n1",
            labels=("Drug",),
            is_candidate=True,
            identity_score=0.95,
            context_score=0.90,
            structural_score=1.0,
            clause_scores={"c1": 1.0, "c2": 0.92},
            clause_satisfaction_mask={"c1": True, "c2": True},
            supporting_node_ids=("n1", "n2"),
            supporting_edge_ids=("e_12",),
        ),
        CandidateEvidenceRecord(
            domain_id=3,
            element_id="n3",
            labels=("Drug",),
            is_candidate=True,
            identity_score=0.20,
            context_score=0.15,
            structural_score=0.2,
            clause_scores={"c1": 0.0, "c2": 0.15},
            clause_satisfaction_mask={"c1": False, "c2": False},
            supporting_node_ids=("n3", "n2"),
            supporting_edge_ids=("e_32",),
        ),
    )
    return RetrievalTrace(
        trace_id=f"tr_{qid}",
        db_snapshot_id=snapshot_id,
        request=QueryRequest(
            query_id=qid,
            query="Find drugs treating hypertension safely.",
            output_mode=OutputMode.RANKED_ENTITIES,
        ),
        output_mode=OutputMode.RANKED_ENTITIES,
        regime=Regime.REGIME_B,
        completion_status=CompletionStatus.VERIFIED_COMPLETE,
        initial_plan=plan,
        final_plan=plan,
        provenance_dag=ProvenanceDagSnapshot(
            touched_element_ids=("n1", "n2", "n3"),
            touched_domain_ids=(1, 2, 3),
        ),
        phase1_regime_b=Phase1RegimeBPool(
            pool_nodes=nodes,
            pool_edges=edges,
            candidates=candidates,
            clause_prop_map={"c1": ("name",), "c2": ("name", "description")},
            soft_thresholds={"c2": 0.5},
        ),
        cache_metadata=CacheMetadata(model_id="qwen3-14b-awq", seed=42, trajectory_idx=0),
    )


class TestNetworkIsolationAndOfflineReplay:
    """Verify NetworkIsolationGuard blocks sockets/Neo4j and offline replay runs 4 variants."""

    def test_network_isolation_guard_blocks_socket(self) -> None:
        with NetworkIsolationGuard(), pytest.raises(OfflineReplayNetworkError):
            socket.create_connection(("127.0.0.1", 7687), timeout=1.0)

    def test_offline_replay_4_variants_and_snapshot_guard(self, tmp_path: Path) -> None:
        snap = "snap-e2e-001"
        t_a = _build_regime_a_trace("q_a1", snap)
        t_b = _build_regime_b_trace("q_b1", snap)
        gold_refs = {
            "q_a1": GoldReferenceRecord(
                qid="q_a1",
                graph_name="micro",
                db_snapshot_id=snap,
                gold_cypher=(
                    "MATCH (p:Person)-[:LEADS]->(pr:Project)-[:WON]->(a:Award) "
                    "RETURN DISTINCT a.name"
                ),
                fine_grained_eligible=True,
                ex_rows=({"award_name": "TargetPrize"},),
                psjs_node_ids=("n_a1", "n_b1", "n_t1"),
                gold_nodes=("n_a1", "n_b1", "n_t1"),
                gold_edges=("e1", "e2"),
                gold_referenced_properties=(
                    ("Person", "name"),
                    ("Project", "name"),
                    ("Award", "name"),
                ),
            )
        }
        stark_answers = {"q_b1": (1,)}

        # Replay bit-identically with 0 network & 0 Neo4j
        rep1 = replay_offline_ablations(
            [t_a, t_b],
            expected_db_snapshot_id=snap,
            gold_references=gold_refs,
            stark_answers_by_qid=stark_answers,
            randomization_resamples=200,
        )
        rep2 = replay_offline_ablations(
            [t_a, t_b],
            expected_db_snapshot_id=snap,
            gold_references=gold_refs,
            stark_answers_by_qid=stark_answers,
            randomization_resamples=200,
        )
        assert set(rep1.variants.keys()) == {"full_trace", "pcst", "coarse", "fine_grained"}
        assert (
            rep1.variants["fine_grained"].mean_witness_nodes
            <= rep1.variants["full_trace"].mean_witness_nodes
        )
        assert (
            rep1.variants["fine_grained"].mean_context_tokens
            < rep1.variants["full_trace"].mean_context_tokens
        )
        assert rep1.variants["fine_grained"].cypherbench_summary is not None
        assert rep1.variants["fine_grained"].cypherbench_summary.ex == 1.0
        assert rep1.variants["fine_grained"].stark_summary is not None
        assert rep1.variants["fine_grained"].stark_summary.hit_at_1 == 1.0
        assert (
            rep1.variants["fine_grained"].mean_compression_ratio
            == rep2.variants["fine_grained"].mean_compression_ratio
        )

        # Mismatched db_snapshot_id must raise OfflineReplayError
        with pytest.raises(OfflineReplayError, match="db_snapshot_id"):
            replay_offline_ablations([t_a], expected_db_snapshot_id="wrong-snap")

        # CLI replay end-to-end
        traces_file = tmp_path / "traces.jsonl"
        traces_file.write_text(
            "\n".join([t_a.to_jsonl(), t_b.to_jsonl()]) + "\n",
            encoding="utf-8",
        )
        out_dir = tmp_path / "replay_out"
        rc = replay_main(
            [
                "--traces-jsonl",
                str(traces_file),
                "--db-snapshot-id",
                snap,
                "--randomization-resamples",
                "100",
                "--output-dir",
                str(out_dir),
            ]
        )
        assert rc == 0
        assert (out_dir / "replay_summary.json").exists()
        assert (out_dir / "replay_summary.csv").exists()
        assert (out_dir / "replay_metadata.json").exists()


class TestCliGuardsAndSanitization:
    """Verify KTD7 test-split lock, R14 secret redaction, precompute_gold_refs & run_experiment."""

    def test_test_split_guard_blocks_without_flag(self, tmp_path: Path) -> None:
        with pytest.raises(TestSplitGuardError):
            validate_experiment_split("test", allow_test_eval=False)
        validate_experiment_split("test", allow_test_eval=True)
        validate_experiment_split("dev", allow_test_eval=False)

        cfg = Path("/home/ethan/AILab/witness-lpg-rag/configs/experiments/stark_eval.yaml")
        with pytest.raises(TestSplitGuardError):
            run_exp_main(
                [
                    "--config",
                    str(cfg),
                    "--split",
                    "test",
                    "--output-dir",
                    str(tmp_path / "blocked"),
                    "--mock-smoke",
                ]
            )

    def test_run_experiment_mock_smoke_and_checkpoint_resume(self, tmp_path: Path) -> None:
        cfg = Path("/home/ethan/AILab/witness-lpg-rag/configs/experiments/cypherbench_eval.yaml")
        out_dir = tmp_path / "exp_out"
        ckpt = out_dir / "checkpoint.jsonl"
        rc1 = run_exp_main(
            [
                "--config",
                str(cfg),
                "--split",
                "dev",
                "--n-trajectories",
                "2",
                "--cache-mode",
                "record_only",
                "--checkpoint-jsonl",
                str(ckpt),
                "--output-dir",
                str(out_dir),
                "--mock-smoke",
            ]
        )
        assert rc1 == 0
        summary1 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary1["queries_executed"] == 2
        assert summary1["queries_skipped_checkpoint"] == 0
        assert (out_dir / "summary.csv").exists()
        assert (out_dir / "retrieval_traces.jsonl").exists()

        # Second run with same checkpoint resumes cleanly with 0 re-executed queries
        rc2 = run_exp_main(
            [
                "--config",
                str(cfg),
                "--split",
                "dev",
                "--checkpoint-jsonl",
                str(ckpt),
                "--output-dir",
                str(out_dir),
                "--mock-smoke",
            ]
        )
        assert rc2 == 0
        summary2 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary2["queries_executed"] == 0
        assert summary2["queries_skipped_checkpoint"] == 2

    def test_precompute_gold_refs_mock_micro_cli(self, tmp_path: Path) -> None:
        out = tmp_path / "gold_refs.jsonl"
        rc = precompute_main(["--mock-micro", "--output", str(out)])
        assert rc == 0
        lines = [ln for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 4
        recs = [json.loads(ln) for ln in lines]
        assert sum(1 for r in recs if r["fine_grained_eligible"]) == 2
        assert sum(1 for r in recs if not r["fine_grained_eligible"]) == 2

    def test_secret_sanitization_in_report_outputs(self, tmp_path: Path) -> None:
        secret_tok = "sk-proj-SUPERSECRETKEY1234567890"
        paths = sanitize_and_write_report(
            per_query_records=[
                {"query_id": "q1", "api_key": secret_tok, "note": f"Bearer {secret_tok}"}
            ],
            summary_payload={"experiment": "sec_test", "neo4j_auth": "neo4j/mysecretpass"},
            output_dir=tmp_path / "sec",
        )
        for p in paths.values():
            txt = p.read_text(encoding="utf-8")
            assert secret_tok not in txt
            assert "mysecretpass" not in txt
