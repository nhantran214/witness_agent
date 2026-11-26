"""Unit tests for U8 evaluators, Lark Earley gold provenance oracle, stats, and R15 downstream."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from witness_rag.contracts.clauses import OutputMode, QueryRequest
from witness_rag.contracts.witness import (
    AggregateResult,
    ClauseClassAuditDetail,
    ClauseClassMinimalityReport,
    ClauseProofs,
    CompletionStatus,
    MinimalityAudit,
    RankedCandidate,
    Regime,
    WitnessArtifact,
    WitnessEdge,
    WitnessNode,
    WitnessSubgraph,
)
from witness_rag.eval.cypherbench_eval import (
    CypherBenchPredictionItem,
    evaluate_cypherbench,
)
from witness_rag.eval.downstream_eval import (
    DownstreamEvalItem,
    evaluate_downstream_reader,
)
from witness_rag.eval.gold_provenance import (
    GoldReferenceRecord,
    analyze_gold_cypher,
    get_ps_cypher,
    load_gold_references_jsonl,
    prepare_cypher5_compat,
    prepare_ps_cypher_for_execution,
    write_gold_references_jsonl,
)
from witness_rag.eval.stark_eval import StarkPredictionItem, evaluate_stark_predictions
from witness_rag.eval.stats import (
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    non_inferiority_check,
    paired_randomization_test,
    wilson_ci_95,
)
from witness_rag.generator.reader import AnswerGenerator
from witness_rag.llm.adapter import DeterministicMockLLMAdapter, LLMResponse, TokenAccounting


def _make_artifact(
    *,
    qid: str,
    nodes: tuple[WitnessNode, ...],
    edges: tuple[WitnessEdge, ...],
    rows: tuple[dict[str, Any], ...] = (),
    ranked: tuple[RankedCandidate, ...] = (),
    compression_ratio: float = 0.5,
    status: CompletionStatus = CompletionStatus.VERIFIED_COMPLETE,
    regime: Regime = Regime.REGIME_A,
    output_mode: OutputMode = OutputMode.EXACT_TABLE,
    minimality_passed: bool = True,
) -> WitnessArtifact:
    return WitnessArtifact(
        trace_id=f"tr_{qid}",
        db_snapshot_id="snap_1",
        output_mode=output_mode,
        regime=regime,
        completion_status=status,
        witness_subgraph=WitnessSubgraph(nodes=nodes, edges=edges),
        clause_proofs=ClauseProofs(
            aggregate_results=(
                AggregateResult(
                    columns=tuple(rows[0].keys()) if rows else (),
                    rows=rows,
                )
                if output_mode == OutputMode.EXACT_TABLE
                else None
            )
        ),
        ranked_candidates=ranked,
        minimality_audit=MinimalityAudit(
            passed=minimality_passed,
            trace_nodes=max(len(nodes) * 2, 1),
            witness_nodes=len(nodes),
            compression_ratio=compression_ratio,
            by_clause_class=ClauseClassMinimalityReport(
                monotone_positive=ClauseClassAuditDetail(
                    checked_count=1, passed=minimality_passed
                )
            ),
        ),
    )


class TestStarkEvaluator:
    """Verify STaRK Hit@1/3/5, Recall@20, MRR, deduplication, candidate filtering & error denom."""

    def test_exact_metrics_dedup_and_error_denominator(self) -> None:
        items = [
            # Q1: duplicate id 10, hit at rank 1 (answers={10, 20}) -> Hit@1=1, R@20=1.0, MRR=1.0
            StarkPredictionItem(
                query_id="q1",
                predicted_ids=(10, 10, 99, 20),
                answer_ids=(10, 20),
            ),
            # Q2: candidate_ids drops 777; hit at rank 2 -> Hit@1=0, Hit@3=1, MRR=0.5
            StarkPredictionItem(
                query_id="q2",
                predicted_ids=(777, 11, 30, 40),
                answer_ids=(30,),
            ),
            # Q3: failed query -> stays in denominator with 0.0
            StarkPredictionItem(
                query_id="q3",
                predicted_ids=(10,),
                answer_ids=(10,),
                completion_status=CompletionStatus.TIMEOUT_FALLBACK,
                failed=True,
                failure_reason="TIMEOUT_FALLBACK",
            ),
        ]
        summary = evaluate_stark_predictions(items, candidate_ids={10, 11, 20, 30, 40, 99})
        assert summary.total_queries == 3
        assert summary.failed_queries == 1
        assert math.isclose(summary.hit_at_1, 1.0 / 3.0, rel_tol=1e-6)
        assert math.isclose(summary.hit_at_3, 2.0 / 3.0, rel_tol=1e-6)
        assert math.isclose(summary.hit_at_5, 2.0 / 3.0, rel_tol=1e-6)
        assert math.isclose(summary.recall_at_20, 2.0 / 3.0, rel_tol=1e-6)
        assert math.isclose(summary.mrr, (1.0 + 0.5 + 0.0) / 3.0, rel_tol=1e-6)
        assert summary.failure_breakdown.get("TIMEOUT_FALLBACK") == 1
        assert summary.hit_at_1_ci95[1] <= summary.hit_at_1 <= summary.hit_at_1_ci95[2]


class TestGoldProvenanceOracle:
    """Verify Lark Earley parser for Core-GQL provenance rewriting and non-monotonic detection."""

    def test_monotonic_queries_and_varlen_paths_and_distinct(self) -> None:
        q_simple = (
            "MATCH (p:Person {name: 'Alice'})-[:LEADS]->(pr:Project)-[:WON]->(a:Award) "
            "WHERE pr.year >= 2020 RETURN DISTINCT a.name AS award_name"
        )
        res = analyze_gold_cypher(q_simple)
        assert res.fine_grained_eligible is True
        assert res.uses_distinct is True
        assert res.provenance_cypher is not None
        assert "AS gold_nodes" in res.provenance_cypher
        assert "AS gold_edges" in res.provenance_cypher
        assert "AS gold_referenced_properties" in res.provenance_cypher
        assert ("Project", "year") in res.referenced_properties
        assert ("Award", "name") in res.referenced_properties
        assert res.ps_cypher is not None
        assert "elementId(" in (res.ps_cypher_exec or "")

        # Variable-length path with anonymous relationship
        q_varlen = "MATCH (a:Person {name: 'Alice'})-[:KNOWS*1..2]->(b:Person) RETURN b.name"
        res_vl = analyze_gold_cypher(q_varlen)
        assert res_vl.fine_grained_eligible is True
        assert len(res_vl.path_vars) >= 1
        assert "nodes(" in (res_vl.provenance_cypher or "")
        assert "relationships(" in (res_vl.provenance_cypher or "")

        # Official get_ps_cypher helper + Cypher 5 compat wrapper (KTD7)
        ps = get_ps_cypher("MATCH (n:Movie) WHERE n.year = 2020 RETURN n.title")
        assert ps is not None and "elementId(" in ps
        assert "elementId(" in prepare_ps_cypher_for_execution(ps)
        legacy_q = "MATCH (n:Movie) CALL { WITH n RETURN n.title AS t } RETURN t"
        assert prepare_cypher5_compat(legacy_q).startswith("CYPHER 5 ")

    @pytest.mark.parametrize(
        ("cypher", "expected_reason_substr"),
        [
            (
                "MATCH (d:Drug)-[:TREATS]->(dis:Disease) "
                "WHERE NOT EXISTS { MATCH (d)-[:CAUSES]->(:SideEffect) } RETURN d.name",
                "not_exists",
            ),
            (
                "MATCH (p:Person) OPTIONAL MATCH (p)-[:OWNS]->(c:Car) RETURN p.name, c.model",
                "optional_match",
            ),
            (
                "MATCH (p:Paper)-[:PUBLISHED_IN]->(v:Venue) RETURN v.name, count(p) AS cnt",
                "aggregation",
            ),
            (
                "MATCH (a:Person) RETURN a.name UNION MATCH (b:Org) RETURN b.name",
                "union",
            ),
            (
                "MATCH (a:Person) WITH a MATCH (a)-[:LIKES]->(m:Movie) RETURN m.title",
                "with",
            ),
        ],
    )
    def test_non_monotonic_queries_marked_ineligible(
        self, cypher: str, expected_reason_substr: str
    ) -> None:
        res = analyze_gold_cypher(cypher)
        assert res.fine_grained_eligible is False
        assert res.ineligible_reason is not None
        assert expected_reason_substr in res.ineligible_reason.lower()

    def test_gold_reference_jsonl_roundtrip_and_snapshot_guard(self, tmp_path: Path) -> None:
        rec = GoldReferenceRecord(
            qid="cb_1",
            graph_name="micro",
            db_snapshot_id="snap_abc",
            gold_cypher="MATCH (p:Person)-[:LEADS]->(pr:Project) RETURN pr.name",
            ps_cypher="MATCH (p:Person)-[:LEADS]->(pr:Project) RETURN DISTINCT id(p), id(pr)",
            fine_grained_eligible=True,
            ex_rows=({"pr.name": "Alpha"},),
            psjs_node_ids=("e1", "e2"),
            gold_nodes=("e1", "e2"),
            gold_edges=("rel1",),
            gold_referenced_properties=(("Project", "name"),),
            uses_distinct=False,
        )
        p = tmp_path / "gold.jsonl"
        write_gold_references_jsonl([rec], p)
        loaded = load_gold_references_jsonl(p, expected_db_snapshot_id="snap_abc")
        assert loaded["cb_1"] == rec
        with pytest.raises(ValueError, match="snapshot"):
            load_gold_references_jsonl(p, expected_db_snapshot_id="wrong_snap")


class TestCypherBenchEvaluator:
    """Verify column-permutation-invariant EX, PSJS, Fine-Grained F1/Jaccard & audit breakdown."""

    def test_ex_permutation_invariant_psjs_and_fine_grained(self) -> None:
        gold = {
            "q_mono": GoldReferenceRecord(
                qid="q_mono",
                graph_name="micro",
                db_snapshot_id="snap_1",
                gold_cypher="MATCH (p:Person)-[:LEADS]->(pr:Project) RETURN p.name, pr.name",
                fine_grained_eligible=True,
                ex_rows=({"p.name": "Alice", "pr.name": "Alpha"},),
                psjs_node_ids=("n1", "n2"),
                gold_nodes=("n1", "n2"),
                gold_edges=("e1",),
                gold_referenced_properties=(("Person", "name"), ("Project", "name")),
            ),
            "q_nonmono": GoldReferenceRecord(
                qid="q_nonmono",
                graph_name="micro",
                db_snapshot_id="snap_1",
                gold_cypher="MATCH (p:Paper) RETURN count(p) AS c",
                fine_grained_eligible=False,
                ineligible_reason="aggregation",
                ex_rows=({"c": 10},),
                psjs_node_ids=("n1",),
            ),
        }
        art_mono = _make_artifact(
            qid="q_mono",
            nodes=(
                WitnessNode(
                    domain_id="a1",
                    element_id="n1",
                    labels=("Person",),
                    projected_props={"name": "Alice"},
                ),
                WitnessNode(
                    domain_id="p1",
                    element_id="n2",
                    labels=("Project",),
                    projected_props={"name": "Alpha"},
                ),
            ),
            edges=(WitnessEdge(edge_id="e1", src="n1", tgt="n2", rel_type="LEADS"),),
            # Different column aliases & order -> still matches EX!
            rows=({"proj": "Alpha", "lead": "Alice"},),
            compression_ratio=0.5,
        )
        art_nonmono = _make_artifact(
            qid="q_nonmono",
            nodes=(
                WitnessNode(
                    domain_id="p1",
                    element_id="n1",
                    labels=("Paper",),
                    projected_props={"title": "P1"},
                ),
            ),
            edges=(),
            rows=({"cnt": 10},),
            compression_ratio=0.8,
        )
        summary = evaluate_cypherbench(
            [
                CypherBenchPredictionItem(qid="q_mono", artifact=art_mono),
                CypherBenchPredictionItem(qid="q_nonmono", artifact=art_nonmono),
            ],
            gold,
        )
        assert summary.total_queries == 2
        assert summary.failed_queries == 0
        assert summary.ex == 1.0
        assert summary.psjs == 1.0
        assert summary.fine_grained_eligible_count == 1
        assert summary.fine_grained_f1 == 1.0
        assert summary.fine_grained_jaccard == 1.0
        assert summary.minimality_pass_rate == 1.0


class TestStatisticalSuite:
    """Verify Wilson CI, exact McNemar, deterministic paired randomization & Holm-Bonferroni."""

    def test_wilson_ci_bounds(self) -> None:
        p_hat, lo, hi = wilson_ci_95(80, 100)
        assert math.isclose(p_hat, 0.80, abs_tol=1e-9)
        assert 0.70 < lo < p_hat < hi < 0.88
        assert wilson_ci_95(0, 0) == (0.0, 0.0, 0.0)

    def test_exact_mcnemar_and_non_inferiority(self) -> None:
        # 12 wins for A, 1 win for B -> exact two-sided binomial p = 2 * (1 + 13) / 2^13 = 28 / 8192
        a = [True] * 12 + [False] * 1 + [True] * 10
        b = [False] * 12 + [True] * 1 + [True] * 10
        res = exact_mcnemar_test(a, b)
        assert res.a_only == 12
        assert res.b_only == 1
        assert math.isclose(res.p_value, 28.0 / 8192.0, rel_tol=1e-9)

        # Identical systems pass non-inferiority within 2% margin
        ni = non_inferiority_check(
            [True] * 90 + [False] * 10, [True] * 90 + [False] * 10, margin=0.02
        )
        assert ni.non_inferior is True
        assert ni.ci_lower >= -0.02

    def test_paired_randomization_deterministic_and_holm_bonferroni(self) -> None:
        xs = [0.9, 0.85, 0.95, 0.88, 0.92, 0.91, 0.87, 0.94, 0.89, 0.93]
        ys = [0.5, 0.52, 0.48, 0.55, 0.51, 0.49, 0.50, 0.53, 0.47, 0.54]
        r1 = paired_randomization_test(xs, ys, n_resamples=2000, seed=42)
        r2 = paired_randomization_test(xs, ys, n_resamples=2000, seed=42)
        assert r1 == r2
        assert r1.observed_diff > 0.35
        assert r1.p_value < 0.01

        adj = holm_bonferroni_adjust({"h1": 0.001, "h2": 0.02, "h3": 0.04}, alpha=0.05)
        assert adj["h1"].adjusted_p_value == pytest.approx(0.003)
        assert adj["h1"].reject is True
        assert adj["h2"].adjusted_p_value == pytest.approx(0.04)
        assert adj["h2"].reject is True
        assert adj["h3"].adjusted_p_value == pytest.approx(0.04)
        assert adj["h3"].reject is True


class TestDownstreamR15Evaluator:
    """Verify frozen downstream AnswerGenerator R15 accuracy, token reduction & non-inferiority."""

    def test_downstream_r15_minimal_witness_vs_full_trace(self) -> None:
        # 2 queries x 2 variants = 4 calls to frozen reader
        responses = [
            LLMResponse(
                content='{"answer": "TargetPrize", "rows": [{"award": "TargetPrize"}]}',
                tool_calls=(),
                usage=TokenAccounting(prompt_tokens=80, completion_tokens=12, llm_latency_ms=2.0),
                model_id="frozen-reader-mock",
            )
            for _ in range(4)
        ]
        reader = AnswerGenerator(
            DeterministicMockLLMAdapter(responses),
            db_snapshot_id="snap_1",
        )

        minimal_art = _make_artifact(
            qid="q1",
            nodes=(
                WitnessNode(
                    domain_id="t1",
                    element_id="n_t1",
                    labels=("Award",),
                    projected_props={"name": "TargetPrize"},
                ),
            ),
            edges=(),
            rows=({"award": "TargetPrize"},),
        )
        full_trace_art = _make_artifact(
            qid="q1",
            nodes=tuple(
                WitnessNode(
                    domain_id=f"d{i}",
                    element_id=f"n_{i}",
                    labels=("Award",),
                    projected_props={"name": "TargetPrize" if i == 0 else f"NoiseNode{i}" * 20},
                )
                for i in range(15)
            ),
            edges=(),
            rows=({"award": "TargetPrize"},),
        )
        items = [
            DownstreamEvalItem(
                request=QueryRequest(
                    query_id="q1",
                    query="Which award did Alice win?",
                    output_mode=OutputMode.EXACT_TABLE,
                ),
                contexts={
                    "minimal_witness": minimal_art,
                    "full_trace": full_trace_art,
                },
                gold_rows=({"award": "TargetPrize"},),
            ),
            DownstreamEvalItem(
                request=QueryRequest(
                    query_id="q2",
                    query="Confirm the award won by Alice.",
                    output_mode=OutputMode.EXACT_TABLE,
                ),
                contexts={
                    "minimal_witness": minimal_art.model_copy(update={"trace_id": "tr_q2_min"}),
                    "full_trace": full_trace_art.model_copy(update={"trace_id": "tr_q2_full"}),
                },
                gold_rows=({"award": "TargetPrize"},),
            ),
        ]
        report = evaluate_downstream_reader(
            items,
            reader,
            variants=("minimal_witness", "full_trace"),
            randomization_resamples=200,
        )
        min_v = report.variants["minimal_witness"]
        full_v = report.variants["full_trace"]
        assert min_v.total_queries == 2
        assert min_v.accuracy == 1.0
        assert full_v.accuracy == 1.0
        assert min_v.token_reduction_pct_vs_full_trace > 50.0
        assert min_v.non_inferiority_vs_full_trace is not None
        assert min_v.non_inferiority_vs_full_trace.non_inferior is True
