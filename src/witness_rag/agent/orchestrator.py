"""Verifier-gated Hybrid LPG Retrieval Agent Orchestrator implementing F2 FSM (U6, AE4)."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from witness_rag.agent.answer_shaper import AnswerShaper, drop_sort_key_column
from witness_rag.agent.answer_type import AnswerType, AnswerTypeResolver
from witness_rag.agent.clause_planner import (
    RESPONSE_FORMAT as CLAUSE_PLAN_RESPONSE_FORMAT,
)
from witness_rag.agent.clause_planner import (
    ClausePlanningError,
    build_planning_prompt,
    is_output_only_clause,
    normalize_plan_modes,
    parse_clause_plan,
)
from witness_rag.agent.fallback import (
    FallbackWitnessSelector,
    build_phase1_regime_a_payload_from_workspace,
    build_phase1_regime_b_payload,
)
from witness_rag.cache.sqlite_cache import CacheMode
from witness_rag.compiler.ast_compiler import AggregatePlanSpec, CompiledQuery, PropertyFilter
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseStatus,
    ClauseType,
    DomainId,
    EntityRef,
    OperatorName,
    OutputMode,
    PlanRevision,
    QueryRequest,
    WitnessRerankMode,
)
from witness_rag.contracts.trace import (
    CacheMetadata,
    LatencyBreakdown,
    OperatorStepRecord,
    Phase1RegimeABindings,
    Phase1RegimeBPool,
    RetrievalTrace,
    TokenUsage,
    WitnessRankTier2Verdict,
)
from witness_rag.contracts.witness import (
    CompletionStatus,
    Regime,
    WitnessArtifact,
)
from witness_rag.exemplars.bank import ExemplarBank, render_exemplar_lines
from witness_rag.exemplars.shape import ShapeClassifier
from witness_rag.exemplars.trajectory import TrajectoryBank, render_trajectory_lines
from witness_rag.llm.adapter import (
    CachedListwiseRerankerBackend,
    LLMAdapter,
    LLMResponse,
    TokenAccounting,
    ToolArgEarlyStop,
)
from witness_rag.llm.hop_vars import HopVarMode
from witness_rag.llm.parser import (
    ParsedToolCall,
    PlanRevisionViolationError,
    ToolCallParseError,
    ToolCallParser,
)
from witness_rag.llm.prompts import (
    build_static_system_prompt,
    build_user_query_prompt,
    compute_prompt_prefix_hash,
)
from witness_rag.memory.workspace import CandidatePool, PoolEntry, Workspace
from witness_rag.neo4j.schema_registry import SchemaRepairError, SchemaSymbolRegistry
from witness_rag.operators.executor import (
    OperatorExecutionResult,
    OperatorExecutor,
    WitnessSubmissionPayload,
)
from witness_rag.operators.mention_linker import LinkedMention, NameIndex
from witness_rag.operators.registry import AggregateProjectInput, OperatorRegistry
from witness_rag.witness.answer_cover import build_answer_cover
from witness_rag.witness.answer_proof import build_answer_proof
from witness_rag.witness.evidence_level import with_evidence_level
from witness_rag.witness.graph_evidence import GraphEvidenceReranker, mention_index_for
from witness_rag.witness.minimality_audit import (
    MinimalityAuditReport,
    audit_witness_minimality,
)
from witness_rag.witness.question_match import match_question
from witness_rag.witness.regime_a import (
    RegimeAPhase1Extractor,
    close_regime_a_offline,
    row_derivation_edge_sets,
)
from witness_rag.witness.regime_b import close_regime_b_offline_with_audit
from witness_rag.witness.verifier import (
    ClauseVerifier,
    VerificationFeedback,
    compute_compiled_query_hash,
    route_regime,
)
from witness_rag.witness.witness_rank import ListwiseRerankerBackend, WitnessRankConfig

_DB_TOUCHING_OPS: frozenset[OperatorName] = frozenset(
    {
        OperatorName.SAMPLE_VALUES,
        OperatorName.ANCHOR_SEARCH,
        OperatorName.TYPED_EXPAND,
        OperatorName.PATTERN_INTERSECT,
        OperatorName.CHECK_ABSENCE,
        OperatorName.AGGREGATE_PROJECT,
        OperatorName.INSPECT_NODES,
    }
)


# raw_tool_call_id of the SUBMIT_WITNESS that auto_submit adds after an AGGREGATE_PROJECT.
_AUTO_SUBMIT_CALL_ID = "auto_submit"

_FORCE_AGGREGATE_PROJECT: dict[str, Any] = {
    "type": "function",
    "function": {"name": OperatorName.AGGREGATE_PROJECT.value},
}


_EXEMPLAR_BANKS: dict[str, ExemplarBank | None] = {}


def _load_exemplar_bank(directory: str) -> ExemplarBank | None:
    """Round 8 exemplar bank, loaded once per process and directory (None if unreadable)."""
    if directory not in _EXEMPLAR_BANKS:
        try:
            _EXEMPLAR_BANKS[directory] = ExemplarBank.load(Path(directory))
        except (OSError, ValueError):
            _EXEMPLAR_BANKS[directory] = None
    return _EXEMPLAR_BANKS[directory]


_SHAPE_CLASSIFIERS: dict[str, ShapeClassifier | None] = {}
_TRAJ_BANKS: dict[str, TrajectoryBank | None] = {}


def _load_traj_bank(directory: str) -> TrajectoryBank | None:
    """Round 9 trajectory bank, loaded once per process and directory (None if unreadable)."""
    if directory not in _TRAJ_BANKS:
        try:
            _TRAJ_BANKS[directory] = TrajectoryBank.load(Path(directory))
        except (OSError, ValueError):
            _TRAJ_BANKS[directory] = None
    return _TRAJ_BANKS[directory]


def _load_shape_classifier(directory: str) -> ShapeClassifier | None:
    """Round 8b shape classifier, loaded once per process and directory (None if unreadable)."""
    if directory not in _SHAPE_CLASSIFIERS:
        try:
            _SHAPE_CLASSIFIERS[directory] = ShapeClassifier.load(
                Path(directory) / "shape_clf.joblib"
            )
        except (OSError, ValueError, ImportError):
            _SHAPE_CLASSIFIERS[directory] = None
    return _SHAPE_CLASSIFIERS[directory]


class AgentBudgetConfig(BaseModel):
    """Hard execution budget enforced by WitnessAgentOrchestrator (F2, U6)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: int = Field(default=10, ge=1, le=30)
    max_verifier_rejections: int = Field(default=2, ge=0, le=5)
    max_plan_revisions: int = Field(default=2, ge=0, le=10)
    max_parse_retries: int = Field(default=2, ge=0, le=5)
    max_nodes_touched: int = Field(default=5000, ge=50)
    max_total_tokens: int = Field(default=160000, ge=1000)
    # Per-request prompt ceiling (messages + tool schemas), e.g. max_model_len - max_tokens.
    # None disables context-window management (unbounded API models).
    max_prompt_tokens: int | None = Field(default=None, ge=1)
    # PLAN_CLAUSES: "llm" decomposes the question with one structured-output call when the
    # caller supplies no ClausePlan; "default" starts from a single generic HARD clause.
    clause_planning: Literal["default", "llm"] = "llm"
    # Regime A compile-first: the first tool turn of an EXACT_TABLE query is constrained to
    # AGGREGATE_PROJECT so the whole question is written as one AST (guarded by the same
    # Clause-to-AST / lineage / spot-check verification) instead of a long operator chain.
    regime_a_compile_first: bool = True
    # With compile-first, list question spans that are exact node names (and their labels) in
    # the first prompt, so filters land on the right node type (value linking, no LLM call).
    mention_grounding: bool = True
    # EXACT_TABLE: project the final table onto the columns the question asks for (one short
    # constrained LLM call for multi-column tables; pools expose their nodes' properties).
    answer_shaping: bool = True
    # RANKED_ENTITIES: score every final candidate against the whole question at closure, so a
    # pool that never went through SCORE_SEMANTIC does not tie on Tier-1 (no LLM call).
    question_rank_scoring: bool = True
    # RANKED_ENTITIES: an empty answer degrades to PARTIAL_RELAXED, ranking the trajectory's
    # non-anchor pool members by the clauses they satisfy and their question similarity.
    relaxed_empty_ranking: bool = True
    # RANKED_ENTITIES: one constrained LLM call reads the node type the question asks for; a
    # final pool of another type is replaced by the trajectory's pools of that type, or by a
    # search of that type for the question (PARTIAL_RELAXED).
    answer_type_guard: bool = True
    # Latency: start the answer-type call (it only reads the question) concurrently with clause
    # planning instead of after the loop. Same prompt and result; one fewer sequential turn.
    prefetch_answer_type: bool = True
    # Latency: when an AGGREGATE_PROJECT table would trip the 1-row spot-check, its observation
    # carries the sample row at once, and submitting that very table counts as the
    # acknowledgement, instead of a rejection plus an acknowledging resubmission.
    inline_spot_check: bool = True
    # Fewer turns: execute every independent tool call of one LLM reply (e.g. one ANCHOR_SEARCH
    # per named entity) in order, each one step, instead of only the first. SUBMIT_WITNESS is
    # honoured only as the sole call of a reply (it must follow seen results).
    multi_tool_calls: bool = False
    max_calls_per_turn: int = Field(default=4, ge=1)
    # Shorter prompts: once the full operator observations in the history (all but the latest)
    # exceed this many tokens, rewrite them as compact summaries (header, warnings, first data
    # lines; their STATE_DIGEST is superseded by the latest one). Done in batches so the
    # server's prefix cache breaks rarely. None = off.
    compact_history_tokens: int | None = Field(default=None, ge=200)
    # Latency group 4 (docs/latency_group4.md), fewer generated tokens and repair turns:
    # - json_repair: a tool call with unbalanced brackets (Qwen3-14B ends nested calls one or
    #   two `}` short) is repaired by the parser instead of costing a PARSE_ERROR turn.
    # - clean_history: the assistant turn is replayed as the parsed call (as written, minus a
    #   plan_revision that only restates the active plan), not the raw output, so the model
    #   does not keep copying restated plans or broken JSON from its own history.
    # - terse_submit: SUBMIT_WITNESS's free-text `rationale` / `reasoning_summary` (read by
    #   nothing) are hidden from its tool schema; still accepted when sent.
    json_repair: bool = True
    # Round 11 (docs/round11_notes.md): `target_label` / `target_filters` and `dst_label` /
    # `dst_filters` name the same thing in different tools; the parser accepts either name in
    # either tool. Only calls that would be rejected change; prompt and schemas do not.
    endpoint_aliases: bool = True
    # Round 11 (docs/round11_notes.md §4): fill hop variables the model left out when the graph
    # schema allows one reading: "chain" = each hop starts where the previous one ended, "schema"
    # = also at an earlier node (a star). Anything ambiguous is rejected as before.
    infer_hop_vars: HopVarMode = "off"
    clean_history: bool = True
    terse_submit: bool = True
    # Latency group 5 (docs/latency_group5.md): in REGIME_B, an ANCHOR_ENTITY clause whose
    # description contains a node name that appears verbatim in the question (same label) is
    # grounded by an exact-name ANCHOR_SEARCH before the first agent turn, with no LLM call;
    # its observation opens the conversation. Each search counts as one step.
    pre_ground_anchors: bool = True
    # Quality step 1 (docs/quality_step1.md): before a RANKED_ENTITIES answer is ranked, add the
    # answer-typed 1-hop neighbours of the pinned anchors (system TYPED_EXPAND, no LLM call) and
    # the answer-typed nodes of the trajectory's other pools. Each added candidate carries an
    # explicit clause mask (only the clauses it is evidenced for are True) and its witness edge
    # to the anchor, so it ranks below fully verified answers and never counts as verified.
    # On by default since 2026-12-17 (STaRK val A/B: hit@5 +9, R@20 +15, hit@1 +3.8).
    anchor_completion: bool = True
    anchor_completion_limit: int = Field(default=200, ge=1, le=500)
    # Completion candidates kept (best by clause evidence, then question similarity). Closure
    # ranks only the top 25 of its pool by that key, so 25 changes no ranked list.
    anchor_completion_max: int = Field(default=40, ge=1, le=1000)
    # Round 2 C1: also add answer-typed nodes two hops from a pinned anchor through a node of a
    # type the plan names (anchor -> X -> answer); witness = the two system TYPED_EXPAND edges.
    # STaRK val: gold 2 hops away in 10.5% of runs, half of them through such an X (median 15
    # extra candidates).
    anchor_completion_two_hop: bool = False
    # Round 6 (docs/round6_notes.md §0.2): entities whose name the question writes verbatim
    # (longest-match name gazetteer, no LLM call) join anchor_completion as extra anchors. An
    # anchor counts as evidence for the ANCHOR_ENTITY clause whose description (or pinned
    # entity name) contains its name; a candidate it adds is never the verified submission.
    gazetteer_anchors: bool = False
    gazetteer_max_anchors: int = Field(default=6, ge=1, le=20)
    # Keep only gazetteer anchors bound to an ANCHOR_ENTITY clause (round6 §3: on STaRK val
    # unbound ones were descriptive words such as 'growth', 'head': 1 win / 6 losses).
    gazetteer_bound_only: bool = False
    # Candidates the Tier-2 listwise reranker sees (WitnessRankConfig.top_m); the rest keep
    # their Tier-1 order below them. 25 = the closure's ranked list (docs/quality_step1.md).
    # Default 40 since 2026-12-21 (with the 8192-token budget below; docs/round6_notes.md §8.1):
    # STaRK val 2,100 pairs hit@1 +0.86, hit@5 +1.95, MRR +1.37, still one Tier-2 call.
    tier2_top_m: int = Field(default=40, ge=1, le=50)
    # Round 6c (docs/round6_notes.md §8): token budget of the one Tier-2 prompt. At 4000, two
    # thirds of the STaRK val prompts hit the cap and node descriptions were cut to 120-250
    # characters; a larger budget keeps up to 600 (still one LLM call).
    # Default 8192 since 2026-12-21 (with tier2_top_m 40; the budget alone changed nothing).
    tier2_max_prompt_tokens: int = Field(default=8192, ge=512, le=8192)
    # Regime B closure keeps the top `closure_top_k` of its pool (by structural, identity,
    # context score) for Tier-1 ranking; Tier-2 then sees Tier-1's top `tier2_top_m`.
    closure_top_k: int = Field(default=40, ge=1, le=200)
    # Round 2 A2(a): the Tier-2 prompt lists the plan conditions each candidate's witness does
    # not meet (WitnessRankConfig.clause_evidence).
    tier2_clause_evidence: bool = True
    # Round 5 (docs/round4_notes.md §7-8): Regime B closure adds the top `question_search_k`
    # nodes of the asked-for type from a hybrid search of the whole question. They carry no
    # clause evidence (every HARD clause unmet), keep a place at the end of the Tier-2 window,
    # and an answer led by one is reported PARTIAL_RELAXED. 0 = off.
    question_search_k: int = Field(default=0, ge=0, le=25)
    # Round 5: Tier-2 reranks its own top `tier2_focus_top` again with full node descriptions
    # (WitnessRankConfig.focus_top; one more LLM call). 0 = off.
    tier2_focus_top: int = Field(default=0, ge=0, le=10)
    # Round 2 A1 (docs/plans/2026-12-17-quality-latency-round2-plan.md): after an AGGREGATE_PROJECT
    # (Regime A) returns rows, submit that table through the ClauseVerifier at once. Accepted ->
    # closed without the model's SUBMIT turn; rejected -> silently dropped (no rejection counted,
    # nothing shown to the model), so the run continues exactly as before.
    auto_submit: bool = True
    # Round 3 L2 (docs/round3_analysis.md): Regime B counterpart of auto_submit. After an operator
    # returns a non-empty pool of the asked-for answer type, dry-run the ClauseVerifier on it;
    # accepted -> submitted at once (VERIFIED_COMPLETE, no SUBMIT turn), rejected -> nothing
    # recorded, so the run continues exactly as before. Default since 2026-12-19 (STaRK val live
    # ABAB: hit@1 +0.33 (p=.92), wall -19.7%, LLM turns -18%).
    auto_submit_b: bool = True
    # Round 3 Q4: Regime A distinct-entity tables keep one row per distinct node, not per
    # distinct value, unless the question asks for unique/distinct/different values
    # (AggregatePlanSpec.distinct_rows, set by OperatorExecutor.distinct_by_node). Default since
    # 2026-12-19 (CypherBench dev art/soccer/terrorist_attack replay: EX +3.3, 23 won / 0 lost).
    distinct_by_node: bool = True
    # Round 4 (docs/round4_notes.md): schema-driven AST repairs for errors the model rarely
    # recovers from (attribute-hop fields, aggregate-named / post-aggregation sort keys, COUNT
    # of the grouped variable, repeated columns, aggregates the question never asks for).
    # Default since 2026-12-20 (CypherBench fresh dev, 900 replay pairs: EX +2.67, 25 won / 1 lost).
    ast_repair_v2: bool = True
    # Round 4: a question asking for the one extreme entity ('the oldest club ...') is an
    # arg-max: MIN/MAX of the entity's own property becomes ORDER BY + LIMIT 1, sorted tables
    # keep one row, and the sort-key column is not returned unless asked. Default since 2026-12-20
    # (on top of ast_repair_v2: EX +1.11, 11 won / 1 lost; both together on 1,350 dev pairs
    # EX +3.56, 56 won / 8 lost).
    superlative_one: bool = True
    # Round 6 (docs/round6_notes.md §0.1): more schema/question-driven AST repairs from the
    # CypherBench dev error survey: null comparisons, a root name copied from a hop endpoint,
    # UNWIND of a scalar, 'in year X' / 'currently' on start_year/end_year relationships,
    # limits the question never asks for, counting or grouping by the named entity itself.
    # Default since 2026-12-21: CB dev fresh slice EX +1.56 (10 won / 3 lost), design set +3.56.
    ast_repair_v3: bool = True
    # Round 6b (docs/round6_notes.md §7): 'names of' with no return_fields returns the target's
    # name; 'youngest'/'oldest' fix the birth-date sort direction.
    # Default since 2026-12-21 (§7.3): CB dev 2,250 pairs EX +0.36 (9 won / 1 lost), no cost.
    ast_repair_v4: bool = True
    # Round 11 (docs/round11_notes.md §6): date literals on DATE properties; when nothing matched,
    # a name written on the wrong node type moves to the right one; 'same ... as X' returns the
    # other end instead of X.
    # Default since 2026-12-25, CypherBench only (runtime.experiment.budget_for_benchmark):
    # 942 unused dev questions EX +1.91 (19 won / 1 lost), -5% LLM turns; Qwen3-32B +1.00,
    # gpt-oss-20b 0.00.
    ast_repair_v5: bool = True
    # Checkable witness (docs/superpowers/specs/2026-12-24-checkable-witness-design.md): record the
    # executed query and a derivation of every EXACT_TABLE row. Reads the graph after the answer
    # is fixed; no LLM call and no effect on the answer.
    answer_proof: bool = True
    # Round 8 (docs/round8_notes.md): the first Regime A (compile-first) user turn shows this
    # many execution-verified AGGREGATE_PROJECT exemplars from CypherBench train, nearest by the
    # name-masked question and never from the current graph. 0 = off (prompt unchanged).
    ast_exemplars_k: int = Field(default=0, ge=0, le=5)
    ast_exemplars_dir: str = "artifacts/cb_exemplars"
    # Round 8b (docs/round8_notes.md §4-5): exemplars of the MATCH shape predicted from the clause
    # plan (<ast_exemplars_dir>/shape_clf.joblib) only; none below this confidence.
    ast_exemplars_shape: bool = False
    # Round 9 (docs/superpowers/specs/2026-12-22-stark-trajectory-exemplars-design.md): the first
    # Regime B user turn shows this many solved STaRK train questions with their successful tool
    # calls, nearest by question embedding. 0 = off (prompt unchanged).
    traj_exemplars_k: int = Field(default=0, ge=0, le=5)
    traj_exemplars_dir: str = "artifacts/stark_exemplars"
    # Round 10 (docs/round10_notes.md §4-5): schema-grounded HARD/SOFT boundary for the LLM
    # clause plan of ranked (Regime B) questions (clause_planner.normalize_plan_modes).
    # P1: SEMANTIC_TEXT is always SOFT. P2: ATTRIBUTE_PREDICATE on a label without a filterable
    # property becomes SEMANTIC_TEXT SOFT. Each change is noted as PLAN_NORMALIZED in the trace.
    # On since 2026-12-24 (user OK; val/train results in §6).
    plan_semantic_soft: bool = True
    plan_attr_schema_check: bool = True
    ast_exemplars_min_shape_conf: float = Field(default=0.7, ge=0.0, le=1.0)
    # Round 11 G1 (docs/round11_notes.md): after the ranker, re-sort this many first candidates of
    # a ranked answer by how many node names of the question each one has an edge to; ties keep
    # the ranker's order. One read query, no LLM call. 0 = off.
    # G1 and G2 on since 2026-12-24 (user OK; passed every gate on four LLMs, notes §5).
    graph_evidence_rerank: int = Field(default=5, ge=0, le=10)
    # Round 11 G2 (needs G1): then put first the one node of the answer type that is connected to
    # at least two names and to more names than the first answer. Reported as PARTIAL_RELAXED.
    graph_evidence_candidates: bool = True
    # Round 4: more question-wording shape checks on Regime A tables (count asked but rows
    # listed, two-entity comparisons / yes-no questions without `compare`, a table that only
    # repeats the named entity, whole-node tables).
    shape_checks_v2: bool = False
    # Round 4 Q3: Regime B first user turn lists the schema's 1- and 2-hop relationship paths
    # from the anchors' labels to the asked-for answer type (gold is often 2 hops away).
    # Off: STaRK val (1,200 live ABAB pairs) hit@1 +1.83 (p=.12), but the round-4 test run showed
    # no gain (hit@1 -0.64, hit@5 -1.68); only the ~5% token/turn saving is consistent.
    schema_path_hints: bool = False
    # Round 2 A4: stop the tool loop after this many consecutive wasted steps (memoized repeats,
    # operator errors, rejected submissions) and close from the pools already built. 0 = off.
    # RANKED_ENTITIES (Regime B) only: on CypherBench dev (Regime A) it cut runs the model would
    # have repaired (8 lost, 0 won of 400); on STaRK val 2 won, 0 lost, -3.2 s on 22 runs.
    stall_stop_after: int = Field(default=2, ge=0, le=10)
    # Round 2 D1: drop the ORDER BY column of an EXACT_TABLE answer when the question only sorts
    # by it ('names of X, sorted by deaths'): CypherBench dev replay 3 won, 0 lost of 395.
    drop_sort_key: bool = True
    # Round 2 D2/D3: ClauseVerifier rejects tables whose shape contradicts the question
    # (ClauseVerifier(answer_shape_checks=...); wired by the runtime from this flag).
    answer_shape_checks: bool = True
    # Round 2 B2: a RANKED_ENTITIES (Regime B) submission rejected for MISSING_HARD_CLAUSES
    # closes the run from the pools built so far (fallback closure ranks candidates by the
    # clauses they do satisfy). On STaRK val only 7/116 such runs later reached VERIFIED while
    # the steps after the rejection were 9.6% of all steps.
    close_after_rejection: bool = True
    # Round 3 L1 (docs/round3_analysis.md): SUBMIT_WITNESS's `rationale`, `reasoning_summary`
    # and `plan_revision` are left out of its tool schema AND of its Args line in the system
    # prompt (terse_submit only hid them from the schema; the prompt still listed them and the
    # model kept writing them: 84% / 93% of STaRK val submissions). Still accepted when sent.
    lean_submit: bool = False
    # Round 3 L1b: Regime B only. SUBMIT_WITNESS is streamed and its decoding stops once the
    # model starts `rationale`, `plan_revision` or `reasoning_summary`. Nothing reads the first
    # two; a SUBMIT plan_revision took effect in 5/567 STaRK val submissions, each adding a HARD
    # clause that restates a failure ("... resulted in no common gene targets"), which the
    # submission then cannot meet. Prompt and tool schemas
    # stay byte-identical, so every turn before SUBMIT is unchanged (L1 changed the prompt and
    # with it the pre-SUBMIT planning: hit@1 -3.2). `empty_verified` often follows `rationale`
    # (165/285 submissions) and decides how a target without rows is judged: such a cut
    # SUBMIT is decoded again in full (without it, 88/600 runs looped on EMPTY_TARGET_HANDLE
    # rejections). Not for Regime A: there `answer_fields` also follows `rationale`.
    submit_early_stop: bool = False
    # Round 3 Q1: with pre_ground_anchors, an ANCHOR_ENTITY clause whose only linked name has a
    # different label than its target_role gets that node pinned through an added SOFT anchor
    # clause (STaRK val: 18.8% of runs have such clauses, hit@1 24.8 vs 39.9).
    anchor_type_repair: bool = False
    # Ablation switches (paper, component table); the defaults are the full system.
    # verifier_gate=False: the agent's first submission is the answer, whatever the verifier says.
    verifier_gate: bool = True
    # ast_repair=False: no deterministic rewrite of AGGREGATE_PROJECT (schema errors go back).
    ast_repair: bool = True
    disabled_operators: tuple[str, ...] = ()
    # What the Tier-2 ranking call reads per candidate: its witness, its node alone, or its node
    # next to the whole exploration trace.
    tier2_view: Literal["witness", "node", "trace"] = "witness"
    # reciprocity_lock=False: AUTO/BOTH on a two-way relation matches both stored directions.
    reciprocity_lock: bool = True
    max_witness_nodes: int = Field(default=50, ge=5)
    witness_rerank_mode: Literal["deterministic", "llm_listwise"] = "llm_listwise"

    @model_validator(mode="after")
    def _candidates_need_the_rerank(self) -> AgentBudgetConfig:
        if self.graph_evidence_candidates and self.graph_evidence_rerank == 0:
            raise ValueError("graph_evidence_candidates needs graph_evidence_rerank > 0")
        if OperatorName.SUBMIT_WITNESS in {OperatorName(op) for op in self.disabled_operators}:
            raise ValueError("SUBMIT_WITNESS must remain enabled")
        return self

    def to_contract_rerank_mode(self) -> WitnessRerankMode:
        if self.witness_rerank_mode == "llm_listwise":
            return WitnessRerankMode.LLM_LISTWISE
        return WitnessRerankMode.TIER1_DETERMINISTIC


def _with_relaxed_unverified(
    artifact: WitnessArtifact, clause_plan: ClausePlan, submission: Any
) -> WitnessArtifact:
    """Record the hard clauses the top relaxed candidate does not satisfy."""
    hard_ids = tuple(c.clause_id for c in clause_plan.hard_clauses())
    top = artifact.ranked_candidates[0] if artifact.ranked_candidates else None
    unverified = tuple(
        cid for cid in hard_ids
        if top is not None and top.clause_satisfaction_mask.get(cid) is False
    ) or tuple(submission.claimed_clause_ids) or hard_ids or ("relaxed_ranking",)
    proofs = artifact.clause_proofs.model_copy(update={"unverified_clauses": unverified})
    return artifact.model_copy(update={"clause_proofs": proofs})


class OrchestratorRunResult(BaseModel):
    """Complete result bundle emitted by WitnessAgentOrchestrator.run()."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact: WitnessArtifact
    trace: RetrievalTrace
    audit_report: MinimalityAuditReport | None = None
    steps_used: int = Field(default=0, ge=0)
    verifier_rejections: int = Field(default=0, ge=0)
    plan_revisions_used: int = Field(default=0, ge=0)
    parse_failures: int = Field(default=0, ge=0)
    # Number of LLM requests issued (each is one tool-call attempt).
    llm_turns: int = Field(default=0, ge=0)
    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    total_thinking_tokens: int = Field(default=0, ge=0)
    total_embedding_tokens: int = Field(default=0, ge=0)
    total_llm_latency_ms: float = Field(default=0.0, ge=0.0)
    total_db_latency_ms: float = Field(default=0.0, ge=0.0)
    db_calls: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)


def _default_clause_plan(request: QueryRequest) -> ClausePlan:
    """Auto-initialize a minimal single-clause HARD ClausePlan if caller did not supply one."""
    return ClausePlan(
        clauses=(
            Clause(
                clause_id="c1",
                type=ClauseType.ANCHOR_ENTITY,
                mode=ClauseMode.HARD,
                target_role="primary_target",
                description=request.query[:240],
            ),
        )
    )


ELIDED_OBSERVATION = (
    "[Earlier observation elided to fit the context window; rely on the latest "
    "STATE_DIGEST and pool handles.]"
)


def _fit_messages_to_budget(
    messages: list[dict[str, Any]],
    *,
    budget_tokens: int,
    fixed_tokens: int,
    count: Callable[[str], int],
) -> bool:
    """Elide the oldest observations in place until the prompt fits; False if it cannot.

    Never touches the system prompt, the task prompt (index 0, 1) or the latest message,
    which carries the current STATE_DIGEST.
    """

    def _message_tokens(m: dict[str, Any]) -> int:
        tokens = count(str(m.get("content") or ""))
        if m.get("tool_calls"):
            tokens += count(json.dumps(m["tool_calls"]))
        return tokens

    def _total() -> int:
        return fixed_tokens + sum(_message_tokens(m) for m in messages)

    idx = 2
    while _total() > budget_tokens and idx < len(messages) - 1:
        msg = messages[idx]
        if msg.get("role") == "user" and msg.get("content") != ELIDED_OBSERVATION:
            messages[idx] = {**msg, "content": ELIDED_OBSERVATION}
        idx += 1
    return _total() <= budget_tokens


_COMPACTED_MARK = "[COMPACTED]"
_COMPACT_DATA_LINES = 3


def _compact_observation_block(block: str) -> str:
    """One operator observation reduced to its header, warnings and first data lines."""
    kept: list[str] = []
    data_lines = 0
    omitted = 0
    section = "head"
    for line in block.split("\n"):
        if line.startswith("[DATA]"):
            section = "data"
            continue
        if line.startswith("[STATE_DIGEST]"):
            section = "digest"
            continue
        if line.startswith("...[ADDITIONAL_ITEMS_OMITTED"):
            continue
        if section == "head":
            kept.append(line)
        elif section == "data":
            if data_lines < _COMPACT_DATA_LINES:
                if data_lines == 0:
                    kept.append("[DATA]")
                kept.append(line)
                data_lines += 1
            else:
                omitted += 1
    tail = f"{_COMPACTED_MARK} "
    tail += f"{omitted} more data line(s) omitted; " if omitted else ""
    tail += "older STATE_DIGEST dropped (see the latest observation)."
    return "\n".join([*kept, tail])


def _compact_observation_message(content: str) -> str:
    """Compact every `[OPERATOR_RESULT]` block of a (possibly multi-call) observation."""
    marker = "[OPERATOR_RESULT]"
    parts = content.split(marker)
    head, blocks = parts[0], parts[1:]
    return head + "".join(
        marker + _compact_observation_block(b) + ("\n\n" if i < len(blocks) - 1 else "")
        for i, b in enumerate(blocks)
    )


def _compact_old_observations(
    messages: list[dict[str, Any]],
    *,
    threshold_tokens: int,
    count: Callable[[str], int],
) -> int:
    """Compact all full operator observations but the latest once they exceed the threshold.

    Returns the number of messages rewritten (0 while under the threshold).
    """
    obs_idx = [
        i
        for i, m in enumerate(messages)
        if i >= 2
        and m.get("role") == "user"
        and "[OPERATOR_RESULT]" in str(m.get("content") or "")
    ]
    if len(obs_idx) < 2:
        return 0
    candidates = [
        i for i in obs_idx[:-1] if _COMPACTED_MARK not in str(messages[i].get("content") or "")
    ]
    if sum(count(str(messages[i]["content"])) for i in candidates) <= threshold_tokens:
        return 0
    for i in candidates:
        content = _compact_observation_message(messages[i]["content"])
        messages[i] = {**messages[i], "content": content}
    return len(candidates)


def _without_redundant_additions(
    plan: ClausePlan, revision: PlanRevision | None
) -> PlanRevision | None:
    """Drop `add_clauses` whose id already exists (models restate the plan on every call)
    and output-only additions ("return the names", "validate property names") that no
    operator can ever bind.

    Returns None when nothing is left to apply.
    """
    if revision is None:
        return None
    existing = {c.clause_id for c in plan.clauses}
    additions = tuple(
        c
        for c in revision.add_clauses
        if c.clause_id not in existing and not is_output_only_clause(c.type, c.description)
    )
    if not additions and not revision.update_clauses:
        return None
    if len(additions) == len(revision.add_clauses):
        return revision
    return revision.model_copy(update={"add_clauses": additions})


_PRE_GROUND_NOTE = (
    "[PRE_GROUNDED] Before your first turn the system ran the ANCHOR_SEARCH call(s) shown next "
    "(exact `name` match for entity names that appear verbatim in the question); each counts as "
    "one step and its handle is bound to the clause_ids it lists. Build on these handles instead "
    "of searching for the same entities again, and keep passing clause_ids in your own calls."
)


def _pre_ground_turns(
    pre_ground: list[tuple[dict[str, Any], dict[str, Any], OperatorExecutionResult]],
) -> list[dict[str, Any]]:
    """pre_ground_anchors: the system-run searches as ordinary assistant tool-call turns.

    Each search is shown exactly as the agent would have written it (with clause_ids), followed
    by its observation, so the model sees a complete call to imitate. Pasting only the
    observations into the opening message made later calls drop clause_ids (latency_ab7:
    42-69% of calls vs 0-4%), and the verifier then rejected the uncited HARD clauses.
    """
    turns: list[dict[str, Any]] = []
    for i, (raw_args, _, res) in enumerate(pre_ground):
        call = {
            "id": f"pre_ground_{i}",
            "type": "function",
            "function": {
                "name": OperatorName.ANCHOR_SEARCH.value,
                "arguments": json.dumps(raw_args),
            },
        }
        turns.append({"role": "assistant", "content": "", "tool_calls": [call]})
        turns.append({"role": "user", "content": res.observation_text})
    return turns

_SUBMIT_FREE_TEXT = ("rationale", "reasoning_summary")
# anchor_type_repair: words after which a linked name ends its noun phrase.
_PHRASE_BOUNDARY_WORDS = frozenset(
    {
        "and", "or", "but", "nor", "in", "of", "on", "at", "to", "for", "from", "with", "by",
        "as", "that", "which", "who", "whose", "whom", "what", "where", "when", "while", "is",
        "are", "was", "were", "be", "been", "has", "have", "had", "do", "does", "did", "can",
        "could", "may", "might", "will", "would", "should", "also", "its", "their", "his",
        "her", "the", "a", "an", "this", "these", "those", "than", "then", "via", "into",
        "onto", "over", "under", "through", "across", "among", "between", "within", "without",
    }
)
_SUBMIT_LEAN_OMIT = (*_SUBMIT_FREE_TEXT, "plan_revision")
_SUBMIT_EARLY_STOP = ToolArgEarlyStop(
    tool_names=(OperatorName.SUBMIT_WITNESS.value,),
    stop_keys=("rationale", "plan_revision", "reasoning_summary"),
)


def _without_submit_free_text(
    tool_schemas: list[dict[str, Any]], omit: tuple[str, ...] = _SUBMIT_FREE_TEXT
) -> list[dict[str, Any]]:
    """terse_submit / lean_submit: drop SUBMIT_WITNESS's unused fields from its tool schema."""
    out: list[dict[str, Any]] = []
    for tool in tool_schemas:
        fn = tool.get("function", {})
        if fn.get("name") != OperatorName.SUBMIT_WITNESS.value:
            out.append(tool)
            continue
        params = dict(fn.get("parameters", {}))
        params["properties"] = {
            k: v for k, v in params.get("properties", {}).items() if k not in omit
        }
        if "required" in params:
            params["required"] = [k for k in params["required"] if k not in omit]
        out.append({**tool, "function": {**fn, "parameters": params}})
    return out


def _replay_tool_calls(
    parsed_calls: list[ParsedToolCall], plan: ClausePlan
) -> list[dict[str, Any]]:
    """clean_history: the executed calls as the model wrote them, in OpenAI tool-call form.

    A plan_revision that only restates clauses of the active plan is left out (it is dropped
    on execution anyway), so the history does not teach the model to restate the plan.
    """
    calls: list[dict[str, Any]] = []
    for i, call in enumerate(parsed_calls):
        args = dict(call.raw_arguments)
        if _without_redundant_additions(plan, call.plan_revision) is not None:
            args["plan_revision"] = call.plan_revision.model_dump(  # type: ignore[union-attr]
                mode="json", exclude_defaults=True
            )
        calls.append(
            {
                "id": call.raw_tool_call_id or f"call_{i}",
                "type": "function",
                "function": {"name": call.op_name, "arguments": json.dumps(args)},
            }
        )
    return calls


def _handle_sort_key(handle: str) -> tuple[str, int]:
    prefix, _, num = handle.partition("_")
    return (prefix, int(num) if num.isdigit() else 0)


def _early_stopped_submit_without_rows(resp: LLMResponse, workspace: Workspace) -> str | None:
    """Target of an early-stopped SUBMIT_WITNESS call whose handle has no rows, else None.

    Returns the handle as written ('' when absent), since `empty_verified` - possibly lost in
    the cut - decides how such a submission is judged.
    """
    for call in resp.tool_calls:
        fn = call.get("function") or {}
        if fn.get("name") != OperatorName.SUBMIT_WITNESS.value:
            continue
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            return ""
        target = args.get("target_handle") if isinstance(args, dict) else None
        if not isinstance(target, str) or not _handle_has_rows(workspace, target):
            return target if isinstance(target, str) else ""
    return None


def _handle_has_rows(workspace: Workspace, handle: str | None) -> bool:
    """Whether `handle` names a pool with entries or a table with rows."""
    if handle is None:
        return False
    if handle in workspace.pools:
        return workspace.get_pool(handle).size() > 0
    if handle in workspace.tables:
        return bool(workspace.get_table(handle).rows)
    return False


def _lineage_compiled_query(
    handle: str,
    workspace: Workspace,
    handle_to_compiled: Mapping[str, CompiledQuery],
) -> CompiledQuery | None:
    """Merge the compiled queries of every ancestor of a submitted pool into one coverage view.

    A pool built by a chain (ANCHOR_SEARCH -> TYPED_EXPAND -> ...) is constrained by all of
    its derivation steps, not just the last query; Clause-to-AST coverage must see them all.
    EntityRefs pinned anywhere in the lineage count as actively bound anchors.
    """
    by_handle = {n.output_handle: n for n in workspace.provenance_dag.nodes if n.output_handle}
    seen: set[str] = set()
    stack = [handle]
    refs: list[EntityRef] = []
    while stack:
        h = stack.pop()
        if h in seen:
            continue
        seen.add(h)
        node = by_handle.get(h)
        if node is not None:
            refs.extend(node.pinned_entities)
            stack.extend(node.parent_handles)
    parts = [
        handle_to_compiled[h]
        for h in sorted(seen, key=_handle_sort_key)
        if h in handle_to_compiled
    ]
    if not parts:
        return None
    for cq in parts:
        refs.extend(cq.active_entity_refs)
    last = parts[-1]
    return CompiledQuery(
        cypher="\n".join(cq.cypher for cq in parts),
        params={},
        compilation_mode=last.compilation_mode,
        psjs_fallback_mode=any(cq.psjs_fallback_mode for cq in parts),
        uses_distinct=any(cq.uses_distinct for cq in parts),
        active_entity_refs=tuple(dict.fromkeys(refs)),
        active_rel_types=tuple(dict.fromkeys(r for cq in parts for r in cq.active_rel_types)),
        bound_clause_ids=tuple(dict.fromkeys(c for cq in parts for c in cq.bound_clause_ids)),
        active_label_pairs=tuple(
            dict.fromkeys(pair for cq in parts for pair in cq.active_label_pairs)
        ),
        has_negation=any(cq.has_negation for cq in parts),
        has_aggregation=any(cq.has_aggregation for cq in parts),
        has_attribute_filter=any(cq.has_attribute_filter for cq in parts),
        has_value_filter=any(cq.has_value_filter for cq in parts),
        equality_bindings=tuple(b for cq in parts for b in cq.equality_bindings),
    )


def _deterministic_trace_id(
    *,
    query_id: str,
    db_snapshot_id: str,
    trajectory_idx: int,
    seed: int,
) -> str:
    digest = hashlib.sha256(
        f"{query_id}|{db_snapshot_id}|{trajectory_idx}|{seed}".encode()
    ).hexdigest()[:12]
    return f"trace-{query_id}-t{trajectory_idx}-{digest}"


def _is_timeout_error_code(error_code: str | None, error_message: str | None) -> bool:
    code = (error_code or "").upper()
    msg = (error_message or "").lower()
    return "TX_TIMEOUT" in code or "TIMEOUT" in code or "timed out" in msg or "timeout" in msg


def _extract_aggregate_spec(
    arguments: Mapping[str, Any],
    workspace: Workspace,
) -> AggregatePlanSpec | None:
    try:
        parsed = AggregateProjectInput.model_validate(dict(arguments))
    except Exception:
        return None
    source_eids: tuple[str, ...] = ()
    if parsed.source_handle is not None and parsed.source_handle in workspace.pools:
        source_eids = workspace.get_pool(parsed.source_handle).element_ids()
    if parsed.plan_spec is not None:
        spec = parsed.plan_spec
        if source_eids and not spec.root_element_ids and spec.root_entity_ref is None:
            spec = spec.model_copy(update={"root_element_ids": source_eids})
        if parsed.clause_ids and not spec.bound_clause_ids:
            spec = spec.model_copy(update={"bound_clause_ids": parsed.clause_ids})
        return spec
    if parsed.root_label:
        return AggregatePlanSpec(
            root_var=parsed.root_var,
            root_label=parsed.root_label,
            root_entity_ref=parsed.root_entity_ref,
            root_element_ids=source_eids,
            root_filters=parsed.root_filters,
            hops=parsed.hops,
            absence_constraints=parsed.absence_constraints,
            target_var=parsed.target_var,
            unwind_prop=parsed.unwind_prop,
            group_by=parsed.group_by,
            agg_fn=parsed.agg_fn,
            agg_var=parsed.agg_var,
            agg_prop=parsed.agg_prop,
            agg_alias=parsed.agg_alias,
            return_fields=parsed.return_fields,
            having_filters=parsed.having_filters,
            sort_by=parsed.sort_by,
            sort_dir=parsed.sort_dir,
            limit=parsed.limit,
            distinct_entity=parsed.distinct_entity,
            is_union_plan=parsed.is_union_plan,
            match_any=parsed.match_any,
            chained_aggregations=parsed.chained_aggregations,
            compare=parsed.compare,
            bound_clause_ids=parsed.clause_ids,
        )
    return None


def _format_verifier_rejection_message(feedback: VerificationFeedback) -> str:
    payload: dict[str, Any] = {
        "verifier_accepted": False,
        "reason_code": feedback.reason_code,
        "message": feedback.message,
        "missing_hard_clause_ids": list(feedback.missing_hard_clause_ids),
        "repair_hints": list(feedback.repair_hints),
    }
    if feedback.spot_check_required:
        payload["spot_check_required"] = True
        payload["spot_check_hash"] = feedback.spot_check_hash
        payload["spot_check_sample"] = feedback.spot_check_sample
    return "[VERIFIER_FEEDBACK]\n" + json.dumps(
        payload, ensure_ascii=False, sort_keys=True, default=str
    )


class WitnessAgentOrchestrator:
    """Verifier-gated F2 FSM orchestrator coupling LLM, CISC Executor, Verifier & WitnessClose."""

    def __init__(
        self,
        *,
        llm_adapter: LLMAdapter,
        executor: OperatorExecutor,
        verifier: ClauseVerifier,
        schema_registry: SchemaSymbolRegistry,
        db_snapshot_id: str,
        budget: AgentBudgetConfig | None = None,
        cache_mode: CacheMode = "read_write",
        tier2_reranker: ListwiseRerankerBackend | None = None,
        domain_notes: str = "",
        fallback_selector: FallbackWitnessSelector | None = None,
        token_counter: Callable[[str], int] | None = None,
        current_graph: str | None = None,
    ) -> None:
        self.budget = budget or AgentBudgetConfig()
        if self.budget.ast_exemplars_k > 0 and not current_graph:
            raise ValueError(
                "ast_exemplars_k > 0 needs current_graph (exemplars must come from other graphs)"
            )
        if self.budget.traj_exemplars_k > 0:
            # Fail loudly: a treatment arm without its bank would silently run as a control.
            if _load_traj_bank(self.budget.traj_exemplars_dir) is None:
                raise ValueError(
                    f"traj_exemplars_k > 0 but no trajectory bank in "
                    f"{self.budget.traj_exemplars_dir} (bank.jsonl + bank_emb.npy)"
                )
            if getattr(executor, "embedder", None) is None:
                raise ValueError("traj_exemplars_k > 0 needs the executor's question embedder")
        self.current_graph = current_graph
        self.llm_adapter = llm_adapter
        # Conservative default (~3 chars/token); live runs pass the model's real tokenizer.
        self.token_counter: Callable[[str], int] = token_counter or (lambda t: (len(t) + 2) // 3)
        self.executor = executor
        self.verifier = verifier
        self.schema_registry = schema_registry
        self.db_snapshot_id = db_snapshot_id
        self.cache_mode: CacheMode = cache_mode
        self.tier2_reranker = tier2_reranker
        self.domain_notes = domain_notes
        self.fallback_selector = fallback_selector or FallbackWitnessSelector()
        self._name_index: NameIndex | None = None
        # Tool observations of the current run, in order (tier2_view="trace").
        self._trace_texts: list[str] = []
        self.answer_shaper = AnswerShaper(
            llm_adapter, db_snapshot_id=db_snapshot_id, cache_mode=cache_mode
        )
        self.answer_type_resolver = AnswerTypeResolver(
            llm_adapter, db_snapshot_id=db_snapshot_id, cache_mode=cache_mode
        )
        # Answer-type LLM response of the current run (counted with the run's tokens).
        self._answer_type_response: LLMResponse | None = None
        # prefetch_answer_type: the in-flight answer-type call of the current run.
        self._answer_type_future: Future[AnswerType] | None = None
        self._prefetch_pool: ThreadPoolExecutor | None = None
        self._label_examples: dict[str, tuple[str, ...]] | None = None

    def _sync_clause_groundings(
        self,
        plan: ClausePlan,
        workspace: Workspace,
        exec_result: OperatorExecutionResult,
    ) -> ClausePlan:
        """Mark newly bound clauses GROUNDED in `plan` after a successful operator step."""
        updated = plan
        bound_ids = set(workspace.witness_ledger.clause_bindings.keys())
        for cert in workspace.witness_ledger.absence_certificates:
            bound_ids.add(cert.clause_id)
        for gw in workspace.witness_ledger.group_witnesses:
            bound_ids.add(gw.clause_id)
        for oc in workspace.witness_ledger.optimality_certificates:
            bound_ids.add(oc.clause_id)

        for clause in plan.clauses:
            if clause.clause_id not in bound_ids:
                continue
            handles = workspace.witness_ledger.clause_bindings.get(clause.clause_id, ())
            latest_handle = handles[-1] if handles else exec_result.output_handle
            pinned_for_clause = (
                exec_result.pinned_entities
                if (
                    clause.type == ClauseType.ANCHOR_ENTITY
                    and len(exec_result.pinned_entities) == 1
                    and not clause.pinned_entities
                )
                else None
            )
            if clause.status != ClauseStatus.GROUNDED or (
                pinned_for_clause is not None and not clause.pinned_entities
            ):
                updated = updated.mark_grounded(
                    clause.clause_id,
                    bound_handle=latest_handle,
                    pinned_entities=pinned_for_clause,
                )
        return updated

    def _resolve_tier2_backend(
        self,
        *,
        seed: int,
        trajectory_idx: int,
    ) -> ListwiseRerankerBackend | None:
        if self.budget.witness_rerank_mode != "llm_listwise":
            return None
        if self.tier2_reranker is not None:
            return self.tier2_reranker
        return CachedListwiseRerankerBackend(
            self.llm_adapter,
            db_snapshot_id=self.db_snapshot_id,
            seed=seed,
            trajectory_idx=trajectory_idx,
            cache_mode=self.cache_mode,
        )

    def _node_descriptions(self, element_ids: Sequence[str]) -> dict[str, str]:
        """`context_text` of each node (the ingested description), for the Tier-2 reranker."""
        try:
            qres = self.executor.client.hydrate_nodes_by_element_ids(
                list(element_ids), fields=("context_text",)
            )
        except Exception:
            return {}
        out: dict[str, str] = {}
        for row in qres.rows:
            props = row.get("props")
            text = props.get("context_text") if isinstance(props, Mapping) else None
            if isinstance(text, str) and text.strip():
                out[str(row.get("element_id", ""))] = text
        return out

    def _relaxed_candidate_pool(
        self, workspace: Workspace, *, labels: frozenset[str] | None = None
    ) -> tuple[Workspace, CandidatePool] | None:
        """Union of the non-anchor pools; each entry's mask says which bound clauses it meets.

        A clause is relaxed when it was bound to any non-anchor pool (empty ones included, so
        the constraint that emptied the answer is marked unsatisfied for every candidate).
        Pinned anchors are never candidates; with `labels`, only nodes of those labels are.
        """
        ledger = workspace.witness_ledger
        pinned_eids = {r.element_id for r in ledger.pinned_entities if r.element_id}
        pinned_dids = {str(r.domain_id) for r in ledger.pinned_entities}

        def is_pinned(e: PoolEntry) -> bool:
            return e.element_id in pinned_eids or str(e.domain_id) in pinned_dids

        def is_kept(e: PoolEntry) -> bool:
            return not is_pinned(e) and (labels is None or bool(labels.intersection(e.labels)))

        clauses_of: dict[str, set[str]] = {}
        for cid, handles in ledger.clause_bindings.items():
            for h in handles:
                clauses_of.setdefault(h, set()).add(cid)
        relaxed_ids: set[str] = set()
        support: dict[str, set[str]] = {}
        entries: dict[str, PoolEntry] = {}
        parents: list[str] = []
        for pool in workspace.pools.values():
            kept = [e for e in pool.entries if is_kept(e)]
            if pool.entries and not kept:
                continue
            if labels is not None and not pool.entries and not labels.intersection(
                pool.labels_present
            ):
                continue
            cids = clauses_of.get(pool.handle, set())
            relaxed_ids |= cids
            if kept:
                parents.append(pool.handle)
            for e in kept:
                entries.setdefault(e.element_id, e)
                support.setdefault(e.element_id, set()).update(cids)
        if not entries:
            return None
        ordered = sorted(relaxed_ids)
        relaxed_entries = tuple(
            e.model_copy(
                update={"clause_satisfaction_mask": {c: c in support[eid] for c in ordered}}
            )
            for eid, e in entries.items()
        )
        new_ws, handle = workspace.allocate_pool(
            operator=OperatorName.SET_COMBINE,
            entries=relaxed_entries,
            parent_handles=tuple(parents),
            arguments={"op": "UNION", "handles": parents, "relaxed": True},
        )
        return new_ws, new_ws.get_pool(handle)

    def _rels_between(self, label_a: str, label_b: str) -> list[str]:
        """Relationship types the schema records between two labels, either direction."""
        reg = self.schema_registry
        return [
            rel for rel in reg.rel_types
            if reg.triples_for_rel(rel, src_label=label_a, dst_label=label_b)
            or reg.triples_for_rel(rel, src_label=label_b, dst_label=label_a)
        ]

    def _anchor_completion(
        self,
        workspace: Workspace,
        pool: CandidatePool | None,
        labels: frozenset[str],
        clause_plan: ClausePlan,
        query: str = "",
    ) -> tuple[Workspace, CandidatePool | None, int, int]:
        """anchor_completion: (workspace, pool + completion candidates, added, found).

        At most `anchor_completion_max` of the `found` candidates are added: the best by
        (HARD clauses with evidence, similarity to the question), the key Regime B closure sorts
        its pool by before ranking only the top 25, so a cap >= 25 never changes the ranked set.

        Adds, after the answer pool's own entries, (a) answer-typed 1-hop neighbours of every
        pinned anchor, fetched by system TYPED_EXPAND calls (no LLM call; their edges join the
        collected witness graph), and (b) answer-typed entries of the trajectory's other pools.
        An added entry's mask covers every HARD clause and is True only for the clauses it has
        evidence for (the anchor clause it hangs off, the clauses bound to its pool), so it ranks
        below fully satisfying answers and is never reported as verified.
        """
        ledger = workspace.witness_ledger
        # The anchors are the entities pinned to the plan's ANCHOR_ENTITY clauses, not every
        # ANCHOR_SEARCH hit in the ledger (an answer-typed search would otherwise pin answers).
        anchor_cids: dict[str, set[str]] = {}
        anchor_refs: dict[str, EntityRef] = {}
        for clause in clause_plan.clauses:
            if clause.type != ClauseType.ANCHOR_ENTITY:
                continue
            for ref in clause.pinned_entities:
                anchor_cids.setdefault(str(ref.domain_id), set()).add(clause.clause_id)
                anchor_refs.setdefault(str(ref.domain_id), ref)
        if not labels:
            return workspace, pool, 0, 0
        if self.budget.gazetteer_anchors and query:
            gaz = self._gazetteer_anchors(clause_plan, query, anchor_refs)
            for did, (ref, cids) in gaz.items():
                anchor_refs[did] = ref
                anchor_cids[did] = cids
        anchors = tuple(anchor_refs.values())
        pinned_eids = {r.element_id for r in anchors if r.element_id}
        pinned_dids = {str(r.domain_id) for r in anchors}
        existing = {e.element_id for e in pool.entries} if pool is not None else set()
        hard_ids = [c.clause_id for c in clause_plan.hard_clauses()]
        clauses_of: dict[str, set[str]] = {}
        for cid, handles in ledger.clause_bindings.items():
            for h in handles:
                clauses_of.setdefault(h, set()).add(cid)

        added: dict[str, tuple[PoolEntry, set[str]]] = {}

        def take(entry: PoolEntry, cids: set[str]) -> None:
            if (
                entry.element_id in existing
                or entry.element_id in pinned_eids
                or str(entry.domain_id) in pinned_dids
                or not labels.intersection(entry.labels)
            ):
                return
            added.setdefault(entry.element_id, (entry, set()))[1].update(cids)

        # (b) first, from the pools as the agent left them.
        for p in workspace.pools.values():
            if pool is not None and p.handle == pool.handle:
                continue
            for entry in p.entries:
                take(entry, clauses_of.get(p.handle, set()))
        # (a) anchor neighbourhoods.
        for ref in anchors:
            for label in sorted(labels):
                for rel in self._rels_between(ref.label, label):
                    res = self.executor.execute(
                        OperatorName.TYPED_EXPAND,
                        {
                            "source_entity_ref": ref.model_dump(mode="json"),
                            "rel_type": rel,
                            "target_label": label,
                            "direction": "BOTH" if ref.label == label else "AUTO",
                            "limit": self.budget.anchor_completion_limit,
                        },
                        workspace,
                        clause_plan=clause_plan,
                        max_steps=self.budget.max_steps,
                    )
                    if not res.ok or res.output_handle is None:
                        continue
                    workspace = res.workspace
                    if res.output_handle not in workspace.pools:
                        continue
                    for entry in workspace.get_pool(res.output_handle).entries:
                        take(entry, anchor_cids.get(str(ref.domain_id), set()))
        # (c) anchor_completion_two_hop: anchor -> a type the plan names -> answer type.
        if self.budget.anchor_completion_two_hop:
            known = set(self.schema_registry.labels)
            mids = sorted(
                ({c.target_role for c in clause_plan.clauses} & known) - set(labels)
            )
            for ref in anchors:
                for mid in mids:
                    if mid == ref.label:
                        continue
                    for rel1 in self._rels_between(ref.label, mid):
                        hop1 = self._system_expand(
                            workspace, clause_plan,
                            {"source_entity_ref": ref.model_dump(mode="json"), "rel_type": rel1,
                             "target_label": mid, "direction": "AUTO"},
                        )
                        if hop1 is None:
                            continue
                        workspace, mid_handle = hop1
                        for label in sorted(labels):
                            for rel2 in self._rels_between(mid, label):
                                hop2 = self._system_expand(
                                    workspace, clause_plan,
                                    {"source_handle": mid_handle, "source_label": mid,
                                     "rel_type": rel2, "target_label": label,
                                     "direction": "BOTH" if mid == label else "AUTO"},
                                )
                                if hop2 is None:
                                    continue
                                workspace, h2 = hop2
                                for entry in workspace.get_pool(h2).entries:
                                    take(entry, anchor_cids.get(str(ref.domain_id), set()))
        if not added:
            return workspace, pool, 0, 0
        found = len(added)
        chosen = list(added.values())
        cap = self.budget.anchor_completion_max
        if len(chosen) > cap:
            sims = (
                self.executor.question_similarity(query, [e.domain_id for e, _ in chosen])
                if query else None
            ) or {}
            chosen.sort(key=lambda ec: (
                -len(ec[1].intersection(hard_ids)),
                -float(sims.get(ec[0].domain_id, ec[0].score)),
                str(ec[0].domain_id),
            ))
            chosen = chosen[:cap]
        extra = tuple(
            e.model_copy(update={"clause_satisfaction_mask": {c: c in cids for c in hard_ids}})
            for e, cids in chosen
        )
        base = pool.entries if pool is not None else ()
        parents = (pool.handle,) if pool is not None else ()
        new_ws, handle = workspace.allocate_pool(
            operator=OperatorName.SET_COMBINE,
            entries=(*base, *extra),
            parent_handles=parents,
            arguments={"op": "UNION", "handles": list(parents), "anchor_completion": True},
        )
        return new_ws, new_ws.get_pool(handle), len(extra), found

    def _gazetteer_anchors(
        self,
        clause_plan: ClausePlan,
        query: str,
        pinned: dict[str, EntityRef],
    ) -> dict[str, tuple[EntityRef, set[str]]]:
        """gazetteer_anchors: {domain_id: (entity named verbatim in the question, clause ids)}.

        Entities already pinned are skipped. Clause ids: the ANCHOR_ENTITY clauses whose
        description contains the name, or whose pinned entity's name contains it (or is
        contained in it: 'papilloma' pinned, 'glandular papilloma' named). At most
        `gazetteer_max_anchors`, clause-bound ones and longer names first.
        """
        gaz = self.executor.name_gazetteer()
        if gaz is None:
            return {}

        def fold(text: str | None) -> str:
            return " ".join(re.findall(r"[a-z0-9]+", (text or "").casefold()))

        anchor_clauses = [
            c for c in clause_plan.clauses if c.type == ClauseType.ANCHOR_ENTITY
        ]
        found: dict[str, tuple[EntityRef, set[str], int]] = {}
        for hit in gaz.match(query):
            did = str(hit.entry.domain_id)
            if did in pinned or did in found:
                continue
            name = fold(hit.entry.name)
            cids = {
                c.clause_id for c in anchor_clauses
                if name and (
                    name in fold(c.description)
                    or any(
                        (pn := fold(r.canonical_name)) and (pn in name or name in pn)
                        for r in c.pinned_entities
                    )
                )
            }
            ref = EntityRef(
                label=hit.entry.label, domain_id=hit.entry.domain_id,
                canonical_name=hit.entry.name, element_id=hit.entry.element_id,
            )
            if cids or not self.budget.gazetteer_bound_only:
                found[did] = (ref, cids, hit.end - hit.start)
        chosen = sorted(
            found.items(), key=lambda kv: (-bool(kv[1][1]), -kv[1][2], kv[0])
        )[: self.budget.gazetteer_max_anchors]
        if chosen:
            self._closure_notes.append(
                "GAZETTEER: "
                + "; ".join(
                    f"{ref.canonical_name} ({ref.label}) -> {sorted(cids) or '-'}"
                    for _, (ref, cids, _) in chosen
                )
            )
        return {did: (ref, cids) for did, (ref, cids, _) in chosen}

    def _question_search_candidates(
        self,
        workspace: Workspace,
        pool: CandidatePool | None,
        labels: frozenset[str],
        clause_plan: ClausePlan,
        query: str,
    ) -> tuple[Workspace, CandidatePool | None, tuple[str, ...]]:
        """question_search_k: (workspace, pool + new search hits, their element ids by rank).

        One system ANCHOR_SEARCH (hybrid, whole question, asked-for labels; no LLM call).
        Hits already in the pool and pinned anchors are skipped; an added entry's mask has
        every HARD clause False: it has no graph evidence for any of them.
        """
        res = self.executor.execute(
            OperatorName.ANCHOR_SEARCH,
            {"mode": "hybrid_rrf", "query_text": query, "labels": sorted(labels),
             "field_scope": "both", "k": self.budget.question_search_k},
            workspace,
            clause_plan=clause_plan,
            max_steps=self.budget.max_steps,
        )
        if not res.ok or res.output_handle is None or res.output_handle not in res.workspace.pools:
            return workspace, pool, ()
        workspace = res.workspace
        pinned = {
            ref.element_id for c in clause_plan.clauses for ref in c.pinned_entities
            if ref.element_id
        }
        existing = {e.element_id for e in pool.entries} if pool is not None else set()
        hard_ids = [c.clause_id for c in clause_plan.hard_clauses()]
        extra = tuple(
            e.model_copy(update={"clause_satisfaction_mask": {c: False for c in hard_ids}})
            for e in workspace.get_pool(res.output_handle).entries
            if e.element_id not in existing and e.element_id not in pinned
            and labels.intersection(e.labels)
        )
        if not extra:
            return workspace, pool, ()
        base = pool.entries if pool is not None else ()
        parents = tuple(h for h in (pool.handle if pool is not None else None,
                                    res.output_handle) if h)
        new_ws, handle = workspace.allocate_pool(
            operator=OperatorName.SET_COMBINE,
            entries=(*base, *extra),
            parent_handles=parents,
            arguments={"op": "UNION", "handles": list(parents), "question_search": True},
        )
        return new_ws, new_ws.get_pool(handle), tuple(e.element_id for e in extra)

    def _system_expand(
        self, workspace: Workspace, clause_plan: ClausePlan, args: dict[str, Any]
    ) -> tuple[Workspace, str] | None:
        """One system TYPED_EXPAND (no LLM turn): (workspace, non-empty pool handle) or None."""
        res = self.executor.execute(
            OperatorName.TYPED_EXPAND,
            {**args, "limit": self.budget.anchor_completion_limit},
            workspace,
            clause_plan=clause_plan,
            max_steps=self.budget.max_steps,
        )
        if not res.ok or res.output_handle is None:
            return None
        if res.output_handle not in res.workspace.pools:
            return None
        if not res.workspace.get_pool(res.output_handle).entries:
            return None
        return res.workspace, res.output_handle

    _PATH_HINT_MAX_TWO_HOP = 6

    def _schema_path_hint_lines(
        self,
        request: QueryRequest,
        plan: ClausePlan,
        workspace: Workspace,
        *,
        seed: int,
        trajectory_idx: int,
    ) -> list[str]:
        """schema_path_hints: 1-/2-hop relationship paths from anchor labels to answer labels.

        Anchor labels come from the pre-grounded pools and the ANCHOR_ENTITY clauses; answer
        labels from the answer-type read. 2-hop paths are ranked by their rarer edge's count.
        """
        answer = self._answer_labels(request, seed=seed, trajectory_idx=trajectory_idx)
        if not answer:
            return []
        reg = self.schema_registry
        anchors: set[str] = set()
        for pool in workspace.pools.values():
            anchors.update(pool.labels_present)
        for clause in plan.clauses:
            if clause.type == ClauseType.ANCHOR_ENTITY and clause.target_role:
                try:
                    anchors.add(reg.resolve_label(clause.target_role))
                except Exception:  # noqa: BLE001 - free-text role, not a label
                    continue
        if not anchors:
            return []
        # Undirected adjacency: label -> [(rel_type, other_label, edge_count)].
        adj: dict[str, dict[tuple[str, str], int]] = {}
        for rp in reg.profile.relation_profiles:
            for a, b in ((rp.src_label, rp.dst_label), (rp.dst_label, rp.src_label)):
                key = (rp.rel_type, b)
                bucket = adj.setdefault(a, {})
                bucket[key] = max(bucket.get(key, 0), rp.edge_count)
        lines: list[str] = []
        for a in sorted(anchors):
            for t in sorted(answer):
                one = sorted({rel for (rel, b) in adj.get(a, {}) if b == t})
                two: list[tuple[int, str]] = []
                for (r1, mid), c1 in adj.get(a, {}).items():
                    for (r2, b), c2 in adj.get(mid, {}).items():
                        if b == t:
                            two.append((min(c1, c2), f"{r1} -> {mid} -> {r2}"))
                two.sort(key=lambda x: (-x[0], x[1]))
                best = list(dict.fromkeys(p for _, p in two))[: self._PATH_HINT_MAX_TWO_HOP]
                if not one and not best:
                    continue
                parts = [f"1 hop: {', '.join(one)}"] if one else ["1 hop: none"]
                if best:
                    parts.append("2 hops: " + "; ".join(best))
                lines.append(f"  {a} -> {t}: " + " | ".join(parts))
        if not lines:
            return []
        return [
            "SCHEMA PATHS from the anchor types to the answer type (relationship names for "
            "TYPED_EXPAND; when the question implies an intermediate entity, expand twice):",
            *lines,
        ]

    def _answer_labels(
        self, request: QueryRequest, *, seed: int, trajectory_idx: int
    ) -> frozenset[str] | None:
        """Node labels the question asks to be returned (None: guard off or unreadable)."""
        if (
            not self.budget.answer_type_guard
            or request.output_mode != OutputMode.RANKED_ENTITIES
        ):
            return None
        if self._answer_type_future is not None:
            resolved = self._answer_type_future.result()
        else:
            resolved = self.answer_type_resolver.resolve(
                request.query, self.schema_registry.labels,
                examples=self._examples_per_label(),
                seed=seed, trajectory_idx=trajectory_idx,
            )
        self._answer_type_response = resolved.response
        return frozenset(resolved.labels) if resolved.labels else None

    def _inline_spot_check_note(
        self,
        handle: str | None,
        workspace: Workspace,
        handle_to_compiled: Mapping[str, CompiledQuery],
        compiled: CompiledQuery | None,
        shown: set[str],
    ) -> str:
        """inline_spot_check: the sample-row note for a risky table (records it as shown)."""
        if handle is None or handle not in workspace.tables:
            return ""
        rows = workspace.get_table(handle).rows
        cq = _lineage_compiled_query(handle, workspace, handle_to_compiled) or compiled
        if not rows or cq is None:
            return ""
        sample = self.verifier.preview_spot_check(cq, rows)
        if sample is None:
            return ""
        shown.add(handle)
        return (
            "\n[SPOT_CHECK] This table has a known risk "
            f"({', '.join(sample['triggers'])}). Check the sample row against the question "
            "(relation, direction, filters) before submitting. If it is right, SUBMIT_WITNESS "
            f"'{handle}' as is (no acknowledgement hash needed); otherwise revise the query.\n"
            + json.dumps(sample, ensure_ascii=False, sort_keys=True, default=str)
        )

    def _parse_turn_calls(
        self, parser: ToolCallParser, llm_resp: LLMResponse, *, multi: bool
    ) -> tuple[list[ParsedToolCall], list[str]]:
        """The operator calls of one reply, plus notes on extra calls that were not run.

        Without `multi` (or with fewer than two tool calls) this is exactly the single-call
        parse. With it, extra calls run after the first: an unparsable extra or a SUBMIT_WITNESS
        among several is skipped with a note (the first call's parse error still fails the turn).
        """
        first = parser.parse_response(tool_calls=llm_resp.tool_calls, content=llm_resp.content)
        if not multi or len(llm_resp.tool_calls) < 2:
            return [first], []
        calls = [first]
        notes: list[str] = []
        limit = self.budget.max_calls_per_turn
        for k, raw in enumerate(llm_resp.tool_calls[1:], start=2):
            name = str((raw.get("function") or {}).get("name") or "?")
            if len(calls) >= limit:
                notes.append(f"[CALL_SKIPPED] call {k} ({name}): at most {limit} calls per turn.")
                continue
            try:
                calls.append(parser.parse_tool_call(raw))
            except ToolCallParseError as exc:
                notes.append(f"[CALL_SKIPPED] call {k} ({name}): {exc.repair_message}")
        if len(calls) > 1 and any(c.operator == OperatorName.SUBMIT_WITNESS for c in calls):
            calls = [c for c in calls if c.operator != OperatorName.SUBMIT_WITNESS]
            notes.append(
                "[CALL_SKIPPED] SUBMIT_WITNESS was not run: issue it alone, after you have seen "
                "the results of the other calls."
            )
        return calls, notes

    def _start_answer_type_prefetch(
        self, request: QueryRequest, *, seed: int, trajectory_idx: int
    ) -> None:
        """prefetch_answer_type: send the answer-type call now, on a helper thread."""
        if (
            not self.budget.prefetch_answer_type
            or not self.budget.answer_type_guard
            or request.output_mode != OutputMode.RANKED_ENTITIES
        ):
            return
        examples = self._examples_per_label()  # DB reads stay on the caller's thread
        if self._prefetch_pool is None:
            self._prefetch_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="answer-type"
            )
        self._answer_type_future = self._prefetch_pool.submit(
            self.answer_type_resolver.resolve,
            request.query,
            self.schema_registry.labels,
            examples=examples,
            seed=seed,
            trajectory_idx=trajectory_idx,
        )

    def _examples_per_label(self) -> dict[str, tuple[str, ...]]:
        """Names of each label's best-connected nodes (read once per graph; {} on failure)."""
        if self._label_examples is None:
            examples: dict[str, tuple[str, ...]] = {}
            for lbl in self.schema_registry.labels:
                try:
                    qres = self.executor.client.execute_compiled(
                        self.executor.compiler.compile_label_examples(lbl, limit=3)
                    )
                except Exception:
                    continue
                names = tuple(str(r["example_name"]) for r in qres.rows
                              if r.get("example_name") is not None)
                if names:
                    examples[lbl] = names
            self._label_examples = examples
        return self._label_examples

    def _typed_search_pool(
        self, workspace: Workspace, question: str, labels: frozenset[str]
    ) -> tuple[Workspace, CandidatePool] | None:
        """Nodes of the asked-for labels found by a hybrid search of the whole question."""
        try:
            res = self.executor.execute(
                "ANCHOR_SEARCH",
                {"mode": "hybrid_rrf", "query_text": question, "labels": sorted(labels),
                 "field_scope": "both", "k": 25},
                workspace,
            )
        except Exception:
            return None
        handle = res.output_handle
        if not res.ok or not handle or handle not in res.workspace.pools:
            return None
        pool = res.workspace.get_pool(handle)
        return (res.workspace, pool) if pool.size() else None

    def _typed_answer(
        self,
        workspace: Workspace,
        pool: CandidatePool | None,
        labels: frozenset[str],
        question: str,
    ) -> tuple[Workspace, CandidatePool | None, bool]:
        """Keep the answer to the asked-for labels: (workspace, pool, relaxed?).

        A pool holding some nodes of those labels keeps just them; otherwise the trajectory's
        pools of those labels are relaxed into one, else the labels are searched by question.
        """
        if pool is not None and pool.size():
            typed = tuple(e for e in pool.entries if labels.intersection(e.labels))
            if len(typed) == pool.size():
                return workspace, pool, False
            if typed:
                present = tuple(sorted({lb for e in typed for lb in e.labels}))
                return workspace, pool.model_copy(
                    update={"entries": typed, "labels_present": present,
                            "total_matched": len(typed), "truncated": False}
                ), False
        relaxed = self._relaxed_candidate_pool(workspace, labels=labels)
        if relaxed is None:
            relaxed = self._typed_search_pool(workspace, question, labels)
        if relaxed is None:
            return workspace, pool, False
        return relaxed[0], relaxed[1], True

    def _resolve_answer_fields(
        self, pool: CandidatePool, requested: Sequence[str]
    ) -> tuple[str, ...]:
        """Keep requested output properties that exist on the pool's labels (default: name)."""
        labels = pool.labels_present or (None,)
        kept: list[str] = []
        for field_name in requested:
            for lbl in labels:
                try:
                    kept.append(self.schema_registry.resolve_property(field_name, label=lbl))
                    break
                except SchemaRepairError:
                    continue
        return tuple(dict.fromkeys(kept)) or ("name",)

    def _fetch_pool_projection(
        self, pool: CandidatePool, columns: tuple[str, ...]
    ) -> dict[str, dict[str, Any]] | None:
        """Phase 1 DB read of the requested columns for every pool member (None on failure)."""
        eids = list(pool.element_ids())
        if not eids:
            return {}
        try:
            res = self.executor.client.hydrate_nodes_by_element_ids(eids, fields=columns)
        except Exception:
            return None
        return {str(r["element_id"]): dict(r.get("props") or {}) for r in res.rows}

    def _pool_rows_with_properties(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> tuple[tuple[str, ...], tuple[dict[str, Any], ...]]:
        """(columns, rows) of a (domain_id, name) pool table with every property of its
        nodes; on any failure, the rows without the internal domain_id column."""
        plain = tuple({k: v for k, v in r.items() if k != "domain_id"} for r in rows)
        plain_cols = tuple(k for k in (plain[0] if plain else {}) if k != "domain_id")
        dids = [r.get("domain_id") for r in rows]
        prefixes = {str(d).split("#", 1)[0] for d in dids if isinstance(d, str) and "#" in d}
        if len(prefixes) != 1 or len(dids) != len(rows):
            return plain_cols, plain
        try:
            label = self.schema_registry.resolve_label(prefixes.pop())
            props = tuple(
                p
                for p in self.schema_registry.node_properties(label)
                if p not in {"name", self.executor.compiler.domain_id_prop}
            )
            if not props:
                return plain_cols, plain
            probe = self.executor.compiler.compile_exact_prop_search(
                label,
                [PropertyFilter(
                    prop=self.executor.compiler.domain_id_prop, op="IN", value=list(dids)
                )],
                limit=len(dids),
            )
            eid_by_did = {
                str(r["domain_id"]): str(r["element_id"])
                for r in self.executor.client.execute_compiled(probe).rows
            }
            hyd = self.executor.client.hydrate_nodes_by_element_ids(
                list(eid_by_did.values()), fields=props
            )
            props_by_eid = {str(r["element_id"]): dict(r.get("props") or {}) for r in hyd.rows}
        except Exception:  # noqa: BLE001 - enrichment is optional
            return plain_cols, plain
        enriched = tuple(
            {
                **plain_row,
                **{
                    p: props_by_eid.get(eid_by_did.get(str(row.get("domain_id")), ""), {}).get(p)
                    for p in props
                },
            }
            for row, plain_row in zip(rows, plain, strict=True)
        )
        return (*plain_cols, *props), enriched

    def _shape_final_answer(
        self, request: QueryRequest, artifact: WitnessArtifact, *, seed: int,
        trajectory_idx: int, sort_by: str | None = None,
    ) -> tuple[WitnessArtifact, LLMResponse | None, str | None]:
        """Project an EXACT_TABLE answer onto the asked columns (see `answer_shaper`).

        `sort_by` is the final AST's ORDER BY field; its column is dropped deterministically when
        the question only sorts by it (`drop_sort_key_column`).
        """
        agg = artifact.clause_proofs.aggregate_results
        if (
            not self.budget.answer_shaping
            or request.output_mode != OutputMode.EXACT_TABLE
            or artifact.completion_status == CompletionStatus.EMPTY_VERIFIED
            or agg is None
            or not agg.rows
        ):
            return artifact, None, None
        columns = tuple(agg.columns) or tuple(agg.rows[0].keys())
        rows: tuple[dict[str, Any], ...] = tuple(dict(r) for r in agg.rows)
        if "domain_id" in columns:
            columns, rows = self._pool_rows_with_properties(rows)
        sort_note: str | None = None
        if self.budget.drop_sort_key:
            columns, rows, sort_note = drop_sort_key_column(request.query, columns, rows, sort_by)
        shaped = self.answer_shaper.shape(
            request.query, columns, rows, seed=seed, trajectory_idx=trajectory_idx
        )
        if sort_note is not None:
            shaped = replace(
                shaped, note="; ".join(n for n in (sort_note, shaped.note) if n)
            )
        if shaped.rows == tuple(dict(r) for r in agg.rows) and shaped.columns == columns:
            return artifact, shaped.response, None
        new_agg = agg.model_copy(update={"columns": shaped.columns, "rows": shaped.rows})
        new_proofs = artifact.clause_proofs.model_copy(update={"aggregate_results": new_agg})
        return (
            artifact.model_copy(update={"clause_proofs": new_proofs}),
            shaped.response,
            shaped.note or "ANSWER_SHAPING: dropped internal domain_id column.",
        )

    def _grounded_mentions(self, question: str) -> list[LinkedMention]:
        """Exact node names in the question (built once per graph; [] when disabled)."""
        if not self.budget.mention_grounding:
            return []
        return self._link_names(question)

    def _ast_exemplars(
        self, question: str, plan: ClausePlan
    ) -> tuple[list[str], tuple[str, ...], str | None]:
        """Round 8: (prompt lines, exemplar qids, diagnostic) for a compile-first first turn.

        Round 8b (`ast_exemplars_shape`): only exemplars of the MATCH shape predicted from the
        clause plan, and none when that prediction is below `ast_exemplars_min_shape_conf`."""
        bank = _load_exemplar_bank(self.budget.ast_exemplars_dir)
        embedder = self.executor.embedder
        if bank is None or embedder is None:
            why = "no bank" if bank is None else "no embedder"
            return [], (), f"AST_EXEMPLARS_UNAVAILABLE: {why} ({self.budget.ast_exemplars_dir})"
        shape: str | None = None
        note: str | None = None
        if self.budget.ast_exemplars_shape:
            clf = _load_shape_classifier(self.budget.ast_exemplars_dir)
            if clf is None:
                where = self.budget.ast_exemplars_dir
                return [], (), f"AST_EXEMPLARS_UNAVAILABLE: no shape classifier ({where})"
            shape, conf = clf.predict(question, [c.type for c in plan.clauses])
            if conf < self.budget.ast_exemplars_min_shape_conf:
                return [], (), f"AST_EXEMPLARS_SKIPPED: shape {shape} p={conf:.2f}"
            note = f"AST_EXEMPLARS_SHAPE: {shape} p={conf:.2f}"
        masked = question
        cut = len(question) + 1
        for m in sorted(self._link_names(question), key=lambda m: m.start, reverse=True):
            end = m.start + len(m.span)
            if end > cut or not m.labels:  # overlapping mention: keep the later one
                continue
            masked = f"{masked[:m.start]}[{m.labels[0]}]{masked[end:]}"
            cut = m.start
        vec = np.asarray(embedder.encode([masked], is_query=True)[0], dtype=np.float32)
        assert self.current_graph is not None  # checked in __init__
        picked = bank.select(
            vec, exclude_graph=self.current_graph, k=self.budget.ast_exemplars_k, shape=shape
        )
        return render_exemplar_lines(picked), tuple(r.qid for r in picked), note

    def _traj_exemplars(self, question: str) -> tuple[list[str], tuple[str, ...], str]:
        """Round 9: (prompt lines, train qids, diagnostic) for the first Regime B turn."""
        bank = _load_traj_bank(self.budget.traj_exemplars_dir)
        embedder = self.executor.embedder
        if bank is None or embedder is None:
            why = "no bank" if bank is None else "no embedder"
            return [], (), f"TRAJ_EXEMPLARS_UNAVAILABLE: {why} ({self.budget.traj_exemplars_dir})"
        vec = np.asarray(embedder.encode([question], is_query=True)[0], dtype=np.float32)
        picked = bank.select(
            vec, k=self.budget.traj_exemplars_k, without=self.budget.disabled_operators
        )
        note = f"TRAJ_EXEMPLARS: top_sim={bank.top_similarity(vec):.2f}"
        return render_trajectory_lines(picked), tuple(r.qid for r in picked), note

    def _link_names(self, question: str) -> list[LinkedMention]:
        if self._name_index is None:
            self._name_index = NameIndex.from_client(
                self.executor.client, self.schema_registry, self.executor.compiler
            )
        return self._name_index.link(question)

    def _rank_config(self) -> WitnessRankConfig:
        return WitnessRankConfig(
            top_m=self.budget.tier2_top_m,
            clause_evidence=self.budget.tier2_clause_evidence,
            focus_top=self.budget.tier2_focus_top,
            max_prompt_tokens=self.budget.tier2_max_prompt_tokens,
            view=self.budget.tier2_view,
            trace_text=(
                "\n\n".join(self._trace_texts) if self.budget.tier2_view == "trace" else ""
            ),
        )

    def _graph_evidence_reranker(self, request: QueryRequest) -> GraphEvidenceReranker | None:
        """graph_evidence_rerank: the closure's `post_rank` hook (None when it does not apply)."""
        k = self.budget.graph_evidence_rerank
        if k == 0 or request.output_mode != OutputMode.RANKED_ENTITIES:
            return None
        client: Any = self.executor.client
        try:
            index = mention_index_for(client, self.schema_registry.labels)
        except Exception as exc:  # evidence is optional; the ranker's order stands
            self._closure_notes.append(
                f"GRAPH_EVIDENCE_ERROR: {type(exc).__name__}: {exc}"[:300]
            )
            return None
        return GraphEvidenceReranker(
            index.find(request.query),
            client.edges_between,
            k=k,
            common_neighbours=(
                client.common_neighbours if self.budget.graph_evidence_candidates else None
            ),
        )

    def _note_label_error(self, exc: Exception) -> None:
        self._closure_notes.append(f"WITNESS_LABEL_ERROR: {type(exc).__name__}: {exc}"[:300])

    def _with_evidence(
        self, artifact: WitnessArtifact, plan: ClausePlan, question: str,
        pool: Phase1RegimeBPool | None,
    ) -> WitnessArtifact:
        """Labels of the finished answer: its clause cover (ranked) or clause matches (table)."""
        if artifact.regime == Regime.REGIME_A:
            proof = artifact.answer_proof
            if proof is None:
                return artifact
            match = match_question(proof.query, plan, question, self._relations_between)
            return artifact.model_copy(update={"question_match": match})
        if pool is None or not artifact.ranked_candidates:
            return artifact
        cover = build_answer_cover(
            artifact.ranked_candidates[0], plan, pool, self.executor.client, question
        )
        return artifact.model_copy(update={"answer_cover": cover})

    def _relations_between(self, a: str, b: str) -> int:
        """Number of relation types the schema has between two labels, in either direction."""
        return len({
            t.rel_type for t in self.schema_registry.profile.relation_profiles
            if {t.src_label, t.dst_label} == {a, b}
        })

    def _with_graph_evidence(
        self, artifact: WitnessArtifact, evidence: GraphEvidenceReranker | None
    ) -> WitnessArtifact:
        """Record the evidence edges of the first answer and the reranker's note."""
        if evidence is None or not artifact.ranked_candidates:
            return artifact
        if evidence.note is not None:
            self._closure_notes.append(evidence.note)
        edges = evidence.evidence_for(artifact.ranked_candidates[0].element_id)
        return artifact.model_copy(update={"graph_evidence": edges})

    def _pre_ground_searches(
        self, question: str, plan: ClausePlan
    ) -> list[dict[str, Any]]:
        """pre_ground_anchors: exact-name ANCHOR_SEARCH arguments for the plan's anchor clauses.

        A clause qualifies when exactly one node name linked in the question has the clause's
        target_role as a label and appears in the clause description. Several such names
        ("lung tissue" -> 'lung', 'tissue') are ambiguous and left to the agent. Clauses that
        share a name share one search.
        """
        mentions = self._link_names(question)
        by_name: dict[tuple[str, str], list[str]] = {}
        for clause in plan.clauses:
            if clause.type != ClauseType.ANCHOR_ENTITY:
                continue
            desc = clause.description.casefold()
            role = clause.target_role.casefold()
            cands = [
                (m, label)
                for m in mentions
                if m.span.casefold() in desc
                for label in m.labels
                if label.casefold() == role
            ]
            if len({m.value for m, _ in cands}) != 1:
                continue
            best, label = cands[0]
            by_name.setdefault((best.value, label), []).append(clause.clause_id)
        return [
            {
                "query_text": value,
                "mode": "exact_prop",
                "labels": [label],
                "prop_filters": [{"prop": "name", "op": "=", "value": value}],
                "k": 5,
                "clause_ids": clause_ids,
            }
            for (value, label), clause_ids in by_name.items()
        ]

    def _anchor_type_repairs(
        self, question: str, plan: ClausePlan
    ) -> list[tuple[str, str, tuple[str, ...]]]:
        """anchor_type_repair: (name, label, clause_ids) of named nodes typed unlike their clause.

        An ANCHOR_ENTITY clause none of whose linked names carries its target_role ("genes linked
        to intellectual disability" planned as a gene_protein anchor) gets the one name it does
        contain, when that name is unambiguous: a single stored name with a single label, at
        least 4 characters, and not the head of a longer noun phrase in the question ("stomach"
        in "stomach cramps", "methionine" in "methionine biosynthesis pathway"). Names that the
        plan's anchor clauses already cover under their own label are skipped.
        """
        mentions = self._link_names(question)
        covered: set[str] = set()
        out: dict[tuple[str, str], list[str]] = {}
        for clause in plan.clauses:
            if clause.type != ClauseType.ANCHOR_ENTITY:
                continue
            desc = clause.description.casefold()
            role = clause.target_role.casefold()
            inside = [m for m in mentions if m.span.casefold() in desc]
            if any(role in (lb.casefold() for lb in m.labels) for m in inside):
                covered.update(m.value for m in inside)
                continue
            if len({m.value for m in inside}) != 1:
                continue
            m = inside[0]
            if len(m.labels) != 1 or len(m.span) < 4:
                continue
            rest = question[m.start + len(m.span):]
            if rest[:1].isalnum() or rest[:1] == "-":
                continue  # ends inside a word
            next_word = re.match(r"[A-Za-z0-9-]+", rest.lstrip(" "))
            prev_word = re.search(r"([A-Za-z0-9-]+)\s*$", question[: m.start])
            neighbours = (
                next_word.group(0) if next_word else None,
                prev_word.group(1) if prev_word else None,
            )
            if any(
                w is not None and w.casefold() not in _PHRASE_BOUNDARY_WORDS for w in neighbours
            ):
                continue  # part of a longer noun phrase ("oral mucosa", "stomach cramps")
            out.setdefault((m.value, m.labels[0]), []).append(clause.clause_id)
        return [
            (value, label, tuple(cids))
            for (value, label), cids in out.items()
            if value not in covered
        ]

    def _with_anchor_type_repairs(
        self, question: str, plan: ClausePlan
    ) -> tuple[ClausePlan, list[dict[str, Any]], list[str]]:
        """anchor_type_repair: add one SOFT ANCHOR_ENTITY clause per repaired name + its search.

        The plan's HARD clauses are left as written (the verifier gates on them unchanged); the
        added clause pins the named node, so anchor completion adds its answer-typed neighbours
        (with the connecting edge in the witness) and the model sees it as a grounded handle.
        """
        repairs = self._anchor_type_repairs(question, plan)
        if not repairs:
            return plan, [], []
        used = {c.clause_id for c in plan.clauses}
        n = len(plan.clauses)
        added: list[Clause] = []
        searches: list[dict[str, Any]] = []
        notes: list[str] = []
        for value, label, source_cids in repairs:
            n += 1
            while f"c{n}" in used:
                n += 1
            cid = f"c{n}"
            used.add(cid)
            added.append(
                Clause(
                    clause_id=cid,
                    type=ClauseType.ANCHOR_ENTITY,
                    mode=ClauseMode.SOFT,
                    target_role=label,
                    description=(
                        f"'{value}' ({label}) is named in the question "
                        f"(anchor of {', '.join(source_cids)})."
                    ),
                )
            )
            searches.append(
                {
                    "query_text": value,
                    "mode": "exact_prop",
                    "labels": [label],
                    "prop_filters": [{"prop": "name", "op": "=", "value": value}],
                    "k": 5,
                    "clause_ids": [cid],
                }
            )
            notes.append(
                f"ANCHOR_TYPE_REPAIR: '{value}' ({label}) for {','.join(source_cids)} -> {cid}"
            )
        return plan.model_copy(update={"clauses": (*plan.clauses, *added)}), searches, notes

    def _auto_submit_b_accepts(
        self,
        request: QueryRequest,
        clause_plan: ClausePlan,
        workspace: Workspace,
        handle: str,
        handle_to_compiled: Mapping[str, CompiledQuery],
        last_compiled_query: CompiledQuery | None,
        *,
        seed: int,
        trajectory_idx: int,
    ) -> bool:
        """auto_submit_b: whether a new non-empty pool of the asked-for type passes the verifier.

        Only a dry run: nothing is recorded, so a rejected pool leaves the run unchanged.
        """
        if handle not in workspace.pools:
            return False
        pool = workspace.get_pool(handle)
        if pool.size() == 0:
            return False
        labels = self._answer_labels(request, seed=seed, trajectory_idx=trajectory_idx)
        if not labels or not labels.intersection(lb for e in pool.entries for lb in e.labels):
            return False
        submission = WitnessSubmissionPayload(
            target_handle=handle,
            claimed_clause_ids=tuple(c.clause_id for c in clause_plan.hard_clauses()),
        )
        compiled = (
            _lineage_compiled_query(handle, workspace, handle_to_compiled)
            or handle_to_compiled.get(handle)
            or last_compiled_query
        )
        feedback = self.verifier.verify(
            request=request,
            clause_plan=clause_plan,
            workspace=workspace,
            submission=submission,
            compiled_query=compiled,
            count_rejection=False,
        )
        return feedback.accepted

    def _close_verified_submission(
        self,
        *,
        trace_id: str,
        request: QueryRequest,
        regime_name: Literal["REGIME_A", "REGIME_B"],
        clause_plan: ClausePlan,
        workspace: Workspace,
        submission: WitnessSubmissionPayload,
        feedback: VerificationFeedback,
        compiled_query: CompiledQuery | None,
        answer_query: CompiledQuery | None,
        plan_spec: AggregatePlanSpec | None,
        seed: int,
        trajectory_idx: int,
    ) -> tuple[
        WitnessArtifact,
        MinimalityAuditReport,
        Phase1RegimeABindings | None,
        Phase1RegimeBPool | None,
        WitnessRankTier2Verdict | None,
        TokenAccounting | None,
        float,
        float,
    ]:
        t_close_start = time.perf_counter()
        tier2_verdict: WitnessRankTier2Verdict | None = None
        tier2_usage: TokenAccounting | None = None
        witness_rank_ms = 0.0

        if regime_name == "REGIME_A":
            if submission.empty_verified:
                phase1_a = build_phase1_regime_a_payload_from_workspace(
                    table=None,
                    pool=None,
                    workspace=workspace,
                    clause_plan=clause_plan,
                    collected_nodes=self.executor.collected_nodes,
                    collected_edges=self.executor.collected_edges,
                    compiled_query=compiled_query,
                    max_witness_nodes=self.budget.max_witness_nodes,
                )
                eff_status: CompletionStatus | None = CompletionStatus.EMPTY_VERIFIED
            elif compiled_query is not None and plan_spec is not None:
                extractor = RegimeAPhase1Extractor(
                    self.executor.client,
                    self.schema_registry,
                    self.executor.compiler,
                    max_witness_nodes=self.budget.max_witness_nodes,
                )
                phase1_a = extractor.extract(
                    compiled_query=compiled_query,
                    clause_plan=clause_plan,
                    plan_spec=plan_spec,
                    cached_rows=feedback.cached_phase1_rows,
                    workspace=workspace,
                    extra_trace_nodes=self.executor.collected_nodes,
                    extra_trace_edges=self.executor.collected_edges,
                )
                eff_status = None
            else:
                tbl = (
                    workspace.get_table(submission.target_handle)
                    if submission.target_handle and submission.target_handle in workspace.tables
                    else None
                )
                pool = (
                    workspace.get_pool(submission.target_handle)
                    if submission.target_handle and submission.target_handle in workspace.pools
                    else None
                )
                projection: dict[str, dict[str, Any]] | None = None
                columns: tuple[str, ...] = ()
                if tbl is None and pool is not None:
                    columns = self._resolve_answer_fields(pool, submission.answer_fields)
                    projection = self._fetch_pool_projection(pool, columns)
                phase1_a = build_phase1_regime_a_payload_from_workspace(
                    table=tbl,
                    pool=pool,
                    workspace=workspace,
                    clause_plan=clause_plan,
                    collected_nodes=self.executor.collected_nodes,
                    collected_edges=self.executor.collected_edges,
                    compiled_query=compiled_query,
                    max_witness_nodes=self.budget.max_witness_nodes,
                    pool_projection=projection,
                    projection_columns=columns,
                )
                eff_status = None

            artifact = close_regime_a_offline(
                trace_id=trace_id,
                db_snapshot_id=self.db_snapshot_id,
                clause_plan=clause_plan,
                phase1=phase1_a,
                max_witness_nodes=self.budget.max_witness_nodes,
                completion_status=eff_status,
            )
            if self.budget.answer_proof and answer_query is not None and (
                plan_spec is not None or submission.empty_verified
            ):
                try:
                    proof = build_answer_proof(
                        self.executor.client, answer_query, phase1_a.exact_rows,
                        max_members=self.budget.max_witness_nodes,
                    )
                except Exception as exc:  # the proof is a label: the answer stands without it
                    self._note_label_error(exc)
                    proof = None
                artifact = artifact.model_copy(update={"answer_proof": proof})
            audit_report = audit_witness_minimality(
                witness_subgraph=artifact.witness_subgraph,
                clause_plan=clause_plan,
                clause_proofs=artifact.clause_proofs,
                trace_nodes=artifact.minimality_audit.trace_nodes,
                trace_edges=max(
                    len(phase1_a.trace_edge_ids),
                    len(artifact.witness_subgraph.edges),
                ),
                max_witness_nodes=self.budget.max_witness_nodes,
                allow_multiple_derivations=(
                    not phase1_a.uses_distinct or bool(phase1_a.group_witnesses)
                ),
                row_derivation_edge_sets=row_derivation_edge_sets(phase1_a),
            )
            close_ms = (time.perf_counter() - t_close_start) * 1000.0
            return (
                artifact,
                audit_report,
                phase1_a.to_trace_bindings(),
                None,
                None,
                None,
                close_ms,
                0.0,
            )

        # REGIME_B closure
        target_pool = (
            workspace.get_pool(submission.target_handle)
            if submission.target_handle and submission.target_handle in workspace.pools
            else None
        )
        if submission.empty_verified:
            target_pool = None
        ranked = request.output_mode == OutputMode.RANKED_ENTITIES
        relaxed = (
            self._relaxed_candidate_pool(workspace)
            if ranked
            and self.budget.relaxed_empty_ranking
            and (target_pool is None or target_pool.size() == 0)
            else None
        )
        b_status: CompletionStatus | None = (
            CompletionStatus.EMPTY_VERIFIED if submission.empty_verified else None
        )
        question_scores: dict[DomainId, float] | None = None
        is_relaxed = relaxed is not None
        if relaxed is not None:
            workspace, target_pool = relaxed
            b_status = CompletionStatus.PARTIAL_RELAXED
        has_answer = target_pool is not None and target_pool.size() > 0
        answer_labels = (
            self._answer_labels(request, seed=seed, trajectory_idx=trajectory_idx)
            if has_answer or self.budget.relaxed_empty_ranking
            else None
        )
        if answer_labels:
            workspace, target_pool, switched = self._typed_answer(
                workspace, target_pool, answer_labels, request.query
            )
            if switched:
                is_relaxed = True
                b_status = CompletionStatus.PARTIAL_RELAXED
        submitted_eids: set[str] | None = None
        if self.budget.anchor_completion and ranked:
            pool_entries = target_pool.entries if target_pool is not None else ()
            submitted_eids = {e.element_id for e in pool_entries}
            completion_labels = answer_labels or frozenset(
                lb for e in pool_entries for lb in e.labels
            )
            t_comp = time.perf_counter()
            workspace, target_pool, n_added, n_found = self._anchor_completion(
                workspace, target_pool, completion_labels, clause_plan, request.query
            )
            if n_added:
                self._closure_notes.append(
                    f"ANCHOR_COMPLETION: +{n_added} candidate(s) of {n_found} found, "
                    f"{(time.perf_counter() - t_comp) * 1000:.0f} ms"
                )
        if ranked and self.budget.graph_evidence_candidates and submitted_eids is None:
            submitted_eids = {e.element_id for e in (target_pool.entries if target_pool else ())}
        reserved_eids: tuple[str, ...] = ()
        if ranked and self.budget.question_search_k and answer_labels:
            if submitted_eids is None:
                submitted_eids = {
                    e.element_id for e in (target_pool.entries if target_pool else ())
                }
            workspace, target_pool, reserved_eids = self._question_search_candidates(
                workspace, target_pool, answer_labels, clause_plan, request.query
            )
            if reserved_eids:
                self._closure_notes.append(
                    f"QUESTION_SEARCH: +{len(reserved_eids)} candidate(s)"
                )
        if target_pool is not None and ranked and (
            is_relaxed or self.budget.question_rank_scoring
        ):
            question_scores = self.executor.question_similarity(
                request.query, target_pool.domain_ids()
            ) or None
        phase1_b = build_phase1_regime_b_payload(
            pool=target_pool,
            workspace=workspace,
            clause_plan=clause_plan,
            collected_nodes=self.executor.collected_nodes,
            collected_edges=self.executor.collected_edges,
            question_scores=question_scores,
        )
        tier2_backend = self._resolve_tier2_backend(
            seed=seed, trajectory_idx=trajectory_idx
        )
        t_rank_start = time.perf_counter()
        artifact, audit_report = close_regime_b_offline_with_audit(
            trace_id=trace_id,
            db_snapshot_id=self.db_snapshot_id,
            clause_plan=clause_plan,
            phase1=phase1_b,
            rerank_mode=self.budget.to_contract_rerank_mode(),
            query=request.query,
            tier2_backend=tier2_backend,
            completion_status=b_status,
            tier2_describe=self._node_descriptions if tier2_backend is not None else None,
            rank_config=self._rank_config(),
            top_k=self.budget.closure_top_k,
            reserved_eids=reserved_eids,
            post_rank=(evidence := self._graph_evidence_reranker(request)),
        )
        artifact = self._with_graph_evidence(artifact, evidence)
        witness_rank_ms = (time.perf_counter() - t_rank_start) * 1000.0
        if is_relaxed:
            artifact = _with_relaxed_unverified(artifact, clause_plan, submission)
        elif (
            submitted_eids is not None
            and artifact.ranked_candidates
            and artifact.ranked_candidates[0].element_id not in submitted_eids
            and artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
        ):
            # The ranker put a completion candidate first: the answer is no longer the
            # verified submission, so it is reported as relaxed with its unmet clauses.
            relaxed_status = {"completion_status": CompletionStatus.PARTIAL_RELAXED}
            artifact = _with_relaxed_unverified(
                artifact.model_copy(update=relaxed_status), clause_plan, submission
            )
            self._closure_notes.append(
                "QUESTION_SEARCH_TOP: a question-search candidate ranks first"
                if artifact.ranked_candidates[0].element_id in set(reserved_eids)
                else "ANCHOR_COMPLETION_TOP: a completion candidate ranks first"
            )

        if tier2_backend is not None:
            if hasattr(tier2_backend, "last_verdict"):
                tier2_verdict = getattr(tier2_backend, "last_verdict", None)
            if hasattr(tier2_backend, "last_usage"):
                tier2_usage = getattr(tier2_backend, "last_usage", None)

        # Spec-based audit computed by the closure itself (never re-audit W* without it).
        close_ms = (time.perf_counter() - t_close_start) * 1000.0
        return (
            artifact,
            audit_report,
            None,
            phase1_b.to_trace_pool(),
            tier2_verdict,
            tier2_usage,
            close_ms,
            witness_rank_ms,
        )

    def run(
        self,
        request: QueryRequest,
        *,
        clause_plan: ClausePlan | None = None,
        trajectory_idx: int = 0,
        seed: int = 42,
        trace_id: str | None = None,
    ) -> OrchestratorRunResult:
        """Execute the F2 verifier-gated agent FSM and emit WitnessArtifact + RetrievalTrace."""
        eff_trace_id = trace_id or _deterministic_trace_id(
            query_id=request.query_id,
            db_snapshot_id=self.db_snapshot_id,
            trajectory_idx=trajectory_idx,
            seed=seed,
        )

        # Reset per-trajectory stateful components and lock caller-supplied output_mode (R8).
        self.executor.reset_trajectory()
        self.verifier.reset()
        self._trace_texts = []
        self._answer_type_future = None
        self._start_answer_type_prefetch(request, seed=seed, trajectory_idx=trajectory_idx)
        self.executor.output_mode = request.output_mode
        self.executor.question = request.query

        op_registry = OperatorRegistry(
            enabled_operators=tuple(
                op for op in request.enabled_operators
                if op.value not in self.budget.disabled_operators
            )
        )
        self.executor.operator_registry = op_registry
        parser = ToolCallParser(
            op_registry,
            json_repair=self.budget.json_repair,
            endpoint_aliases=self.budget.endpoint_aliases,
            infer_hop_vars=self.budget.infer_hop_vars,
            schema_registry=self.schema_registry,
        )

        # Static prefix-cached system prompt (100% deterministic for same snapshot + ops).
        # Profiles whose chat template keeps one tool call per message cannot replay batches.
        multi_calls = self.budget.multi_tool_calls and not getattr(
            getattr(self.llm_adapter, "profile", None), "single_tool_call_per_message", False
        )
        system_prompt = build_static_system_prompt(
            self.schema_registry,
            op_registry,
            domain_notes=self.domain_notes,
            multi_tool_calls=multi_calls,
            omit_args=(
                {OperatorName.SUBMIT_WITNESS: _SUBMIT_LEAN_OMIT}
                if self.budget.lean_submit
                else None
            ),
        )
        prefix_hash = compute_prompt_prefix_hash(
            system_prompt,
            [op.value for op in op_registry.enabled_operators],
        )

        planning_resp: LLMResponse | None = None
        planning_error: str | None = None
        planning_notes: list[str] = []
        if clause_plan is None and self.budget.clause_planning == "llm":
            planning_resp = self.llm_adapter.generate(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": build_planning_prompt(request)},
                ],
                response_format=CLAUSE_PLAN_RESPONSE_FORMAT,
                seed=seed,
                trajectory_idx=trajectory_idx,
                db_snapshot_id=self.db_snapshot_id,
                cache_mode=self.cache_mode,
                prompt_prefix_hash=prefix_hash,
            )
            try:
                clause_plan = parse_clause_plan(planning_resp.content)
            except ClausePlanningError as exc:
                planning_error = f"CLAUSE_PLANNING_FAILED: {exc}; using default plan."
            else:
                clause_plan, planning_notes = normalize_plan_modes(
                    clause_plan,
                    output_mode=request.output_mode,
                    schema_registry=self.schema_registry,
                    semantic_soft=self.budget.plan_semantic_soft,
                    attr_schema_check=self.budget.plan_attr_schema_check,
                )

        initial_plan = clause_plan if clause_plan is not None else _default_clause_plan(request)
        active_plan = initial_plan
        regime_name = route_regime(request, initial_plan)
        regime_enum = Regime.REGIME_A if regime_name == "REGIME_A" else Regime.REGIME_B

        compile_first = (
            self.budget.regime_a_compile_first
            and regime_name == "REGIME_A"
            and OperatorName.AGGREGATE_PROJECT in op_registry.enabled_operators
        )

        workspace = Workspace(db_snapshot_id=self.db_snapshot_id)
        tool_schemas = op_registry.get_tool_schemas()
        if self.budget.lean_submit:
            tool_schemas = _without_submit_free_text(tool_schemas, _SUBMIT_LEAN_OMIT)
        elif self.budget.terse_submit:
            tool_schemas = _without_submit_free_text(tool_schemas)
        tool_schema_tokens = self.token_counter(json.dumps(tool_schemas))

        # pre_ground_anchors: exact-name anchor searches run before the first agent turn.
        pre_ground: list[tuple[dict[str, Any], dict[str, Any], OperatorExecutionResult]] = []
        pre_ground_skipped: list[str] = []
        repair_notes: list[str] = []
        if (
            self.budget.pre_ground_anchors
            and regime_name == "REGIME_B"
            and OperatorName.ANCHOR_SEARCH in op_registry.enabled_operators
        ):
            searches = self._pre_ground_searches(request.query, active_plan)
            if self.budget.anchor_type_repair:
                active_plan, repair_searches, repair_notes = self._with_anchor_type_repairs(
                    request.query, active_plan
                )
                searches += repair_searches
            for raw_args in searches:
                try:
                    _, validated = op_registry.validate_call(OperatorName.ANCHOR_SEARCH, raw_args)
                    args = validated.model_dump(mode="json", exclude={"plan_revision"})
                    res = self.executor.execute(
                        OperatorName.ANCHOR_SEARCH, args, workspace,
                        clause_plan=active_plan, max_steps=self.budget.max_steps,
                    )
                except Exception as exc:  # noqa: BLE001 - advisory; the agent can search itself
                    pre_ground_skipped.append(f"{raw_args['query_text']}: {exc}")
                    continue
                if not res.ok:
                    pre_ground_skipped.append(f"{raw_args['query_text']}: {res.error_code}")
                    continue
                workspace = res.workspace
                active_plan = self._sync_clause_groundings(active_plan, workspace, res)
                pre_ground.append((raw_args, args, res))

        initial_digest = workspace.build_state_digest(
            clause_plan=active_plan,
            max_steps=self.budget.max_steps,
        )
        path_hint_lines: list[str] = []
        if self.budget.schema_path_hints and regime_name == "REGIME_B":
            path_hint_lines = self._schema_path_hint_lines(
                request, active_plan, workspace, seed=seed, trajectory_idx=trajectory_idx
            )
        exemplar_lines: list[str] = []
        exemplar_qids: tuple[str, ...] = ()
        exemplar_note: str | None = None
        if compile_first and self.budget.ast_exemplars_k > 0:
            exemplar_lines, exemplar_qids, exemplar_note = self._ast_exemplars(
                request.query, initial_plan
            )
        trajectory_lines: list[str] = []
        if regime_name == "REGIME_B" and self.budget.traj_exemplars_k > 0:
            trajectory_lines, exemplar_qids, exemplar_note = self._traj_exemplars(request.query)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": build_user_query_prompt(
                    request,
                    clause_plan=active_plan,
                    state_digest=initial_digest,
                    compile_first=compile_first,
                    grounded_mentions=(
                        self._grounded_mentions(request.query) if compile_first else ()
                    ),
                    extra_lines=path_hint_lines,
                    exemplar_lines=exemplar_lines,
                    trajectory_lines=trajectory_lines,
                ),
            },
        ]

        steps_used = 0
        # multi_tool_calls: operator calls beyond the first of a reply. The step budget counts
        # replies, so these are free (steps_used still counts every operator call).
        extra_calls = 0
        verifier_rejections = 0
        plan_revisions_used = 0
        parse_failures = 0
        consecutive_parse_failures = 0
        llm_turns = 0
        self._answer_type_response = None
        self._closure_notes: list[str] = []
        spot_check_triggered = False
        # inline_spot_check: tables whose spot-check sample was already shown to the model.
        spot_check_shown: set[str] = set()
        spot_check_note: str = ""

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_thinking_tokens = 0
        total_embedding_tokens = 0
        total_llm_latency_ms = 0.0
        total_db_latency_ms = 0.0
        total_vector_latency_ms = 0.0
        db_calls = 0
        cache_hits = 0
        cache_misses = 0

        timeout_errors = 0
        successful_db_ops = 0

        step_records: list[OperatorStepRecord] = []
        error_diagnostics: list[str] = [exemplar_note] if exemplar_note else []
        if planning_error is not None:
            error_diagnostics.append(planning_error)
        error_diagnostics.extend(planning_notes)
        error_diagnostics.extend(f"PRE_GROUND_SKIPPED: {x}" for x in pre_ground_skipped)
        error_diagnostics.extend(repair_notes)
        if pre_ground:
            for _, args, res in pre_ground:
                steps_used += 1
                db_calls += 1
                successful_db_ops += 1
                total_db_latency_ms += res.db_latency_ms
                total_vector_latency_ms += res.vector_latency_ms
                step_records.append(res.to_step_record(step_index=steps_used, arguments=args))
            messages[1]["content"] += "\n\n" + _PRE_GROUND_NOTE
            messages.extend(_pre_ground_turns(pre_ground))
            error_diagnostics.append(
                "PRE_GROUNDED: " + ", ".join(
                    f"{a['query_text']} -> {r.output_handle}" for a, _, r in pre_ground
                )
            )
        if planning_resp is not None:
            llm_turns += 1
            total_prompt_tokens += planning_resp.usage.prompt_tokens
            total_completion_tokens += planning_resp.usage.completion_tokens
            total_thinking_tokens += planning_resp.usage.thinking_tokens
            total_llm_latency_ms += planning_resp.usage.llm_latency_ms
            if planning_resp.usage.cache_hit:
                cache_hits += 1
            else:
                cache_misses += 1

        last_compiled_query: CompiledQuery | None = None
        last_plan_spec: AggregatePlanSpec | None = None
        submitted_spec: AggregatePlanSpec | None = None  # spec of the accepted submission
        handle_to_compiled: dict[str, CompiledQuery] = {}
        handle_to_spec: dict[str, AggregatePlanSpec] = {}
        # Empty AGGREGATE_PROJECT results: None until one runs, then whether any was certified
        # (all filter values exist in the graph), gating empty_verified submissions.
        empty_ast_certified: bool | None = None
        handle_empty_cert: dict[str, bool] = {}

        final_artifact: WitnessArtifact | None = None
        audit_report: MinimalityAuditReport | None = None
        phase1_a_bindings: Phase1RegimeABindings | None = None
        phase1_b_pool: Phase1RegimeBPool | None = None
        tier2_verdict: WitnessRankTier2Verdict | None = None
        witness_close_ms = 0.0
        witness_rank_ms = 0.0
        forced_failure_status: CompletionStatus | None = None

        # Safety ceiling on total loop turns (covers parse retries without infinite loops).
        max_loop_turns = self.budget.max_steps + (self.budget.max_parse_retries + 2) * 4
        loop_turns = 0
        wasted_streak = 0  # stall_stop_after: consecutive steps that added nothing

        while steps_used - extra_calls < self.budget.max_steps and loop_turns < max_loop_turns:
            loop_turns += 1

            # Check token & touched-node ceilings before issuing the next LLM call.
            total_llm_toks = total_prompt_tokens + total_completion_tokens + total_thinking_tokens
            nodes_touched = len(workspace.provenance_dag.all_touched_element_ids())
            if (
                total_llm_toks >= self.budget.max_total_tokens
                or nodes_touched >= self.budget.max_nodes_touched
            ):
                error_diagnostics.append(
                    f"Budget cap reached: tokens={total_llm_toks}/{self.budget.max_total_tokens}, "
                    f"nodes_touched={nodes_touched}/{self.budget.max_nodes_touched}."
                )
                forced_failure_status = CompletionStatus.PARTIAL_BUDGET_EXHAUSTED
                break

            if self.budget.max_prompt_tokens is not None and not _fit_messages_to_budget(
                messages,
                budget_tokens=self.budget.max_prompt_tokens,
                fixed_tokens=tool_schema_tokens,
                count=self.token_counter,
            ):
                error_diagnostics.append(
                    "Context window exhausted: prompt cannot fit "
                    f"max_prompt_tokens={self.budget.max_prompt_tokens} even after eliding "
                    "earlier observations."
                )
                forced_failure_status = CompletionStatus.PARTIAL_BUDGET_EXHAUSTED
                break

            early_stop = (
                _SUBMIT_EARLY_STOP
                if self.budget.submit_early_stop and regime_name == "REGIME_B"
                else None
            )
            while True:
                llm_resp = self.llm_adapter.generate(
                    messages,
                    tools=tool_schemas,
                    tool_choice=(
                        _FORCE_AGGREGATE_PROJECT if compile_first and loop_turns == 1 else None
                    ),
                    seed=seed,
                    trajectory_idx=trajectory_idx,
                    db_snapshot_id=self.db_snapshot_id,
                    cache_mode=self.cache_mode,
                    prompt_prefix_hash=prefix_hash,
                    early_stop=early_stop,
                )
                llm_turns += 1
                total_prompt_tokens += llm_resp.usage.prompt_tokens
                total_completion_tokens += llm_resp.usage.completion_tokens
                total_thinking_tokens += llm_resp.usage.thinking_tokens
                total_embedding_tokens += llm_resp.usage.embedding_tokens
                total_llm_latency_ms += llm_resp.usage.llm_latency_ms
                if llm_resp.usage.cache_hit:
                    cache_hits += 1
                else:
                    cache_misses += 1
                lost = (
                    _early_stopped_submit_without_rows(llm_resp, workspace)
                    if early_stop is not None and llm_resp.early_stopped
                    else None
                )
                if lost is None:
                    break
                # The cut may have dropped `empty_verified`, which only matters for a target
                # without rows: decode this turn again in full (same request, so the same
                # reply the model gives without early stop).
                error_diagnostics.append(
                    f"SUBMIT_FULL_DECODE: early-stopped SUBMIT_WITNESS targets {lost!r}, "
                    "which has no rows; decoded again without early stop."
                )
                early_stop = None

            # 1. Strict tool-call parsing with up to `max_parse_retries` schema-repair turns.
            try:
                parsed_calls, extra_call_notes = self._parse_turn_calls(
                    parser, llm_resp, multi=multi_calls
                )
                consecutive_parse_failures = 0
            except ToolCallParseError as exc:
                parse_failures += 1
                consecutive_parse_failures += 1
                error_diagnostics.append(f"PARSE_ERROR[{exc.error_code}]: {exc}")
                messages.append(
                    {
                        "role": "assistant",
                        "content": llm_resp.content or json.dumps(list(llm_resp.tool_calls)),
                    }
                )
                if consecutive_parse_failures > self.budget.max_parse_retries:
                    forced_failure_status = CompletionStatus.LLM_PARSE_FAILURE
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[PARSE_ERROR code={exc.error_code}] {exc.repair_message} "
                            f"(retry {consecutive_parse_failures}/{self.budget.max_parse_retries})"
                        ),
                    }
                )
                continue

            # Record valid assistant tool-call message.
            repaired = sum(c.json_repaired for c in parsed_calls)
            if repaired:
                error_diagnostics.append(f"JSON_REPAIRED: {repaired} call(s)")
            renamed = sum(c.fields_renamed for c in parsed_calls)
            if renamed:
                error_diagnostics.append(f"FIELDS_RENAMED: {renamed} field(s)")
            filled = sum(c.hop_vars_filled for c in parsed_calls)
            if filled:
                error_diagnostics.append(f"HOP_VARS_FILLED: {filled} name(s)")
            if self.budget.clean_history:
                messages.append(
                    {
                        "role": "assistant",
                        "content": "" if not llm_resp.tool_calls else (llm_resp.content or ""),
                        "tool_calls": _replay_tool_calls(parsed_calls, active_plan),
                    }
                )
            elif llm_resp.tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": llm_resp.content,
                        "tool_calls": list(llm_resp.tool_calls),
                    }
                )
            else:
                messages.append({"role": "assistant", "content": llm_resp.content})

            parsed_calls = list(parsed_calls)
            turn_obs: list[str] = []
            stop_loop = False
            if len(parsed_calls) > 1:
                error_diagnostics.append(f"MULTI_CALL_TURN: {len(parsed_calls)} calls")
            for call_idx, parsed_call in enumerate(parsed_calls):
                if call_idx > 0:
                    extra_calls += 1
                # The schema-constrained compile-first turn runs on an empty workspace, yet models
                # still fill `source_handle` (e.g. 's_0'); a dangling handle there is noise.
                if (
                    compile_first
                    and loop_turns == 1
                    and parsed_call.operator == OperatorName.AGGREGATE_PROJECT
                    and parsed_call.arguments.get("source_handle")
                    and not workspace.has_handle(str(parsed_call.arguments["source_handle"]))
                ):
                    parsed_call = parsed_call.model_copy(
                        update={"arguments": {**parsed_call.arguments, "source_handle": None}}
                    )

                # 2. Inline plan_revision (0 extra steps). A revision never blocks the operator:
                #    redundant re-declarations are no-ops, and invalid revisions (HARD -> SOFT
                #    downgrade, unknown ids, revision budget exhausted) are ignored with a warning,
                #    so the plan stays monotone while the agent keeps making progress.
                applied_revision = None
                revision_warning: str | None = None
                effective_revision = _without_redundant_additions(
                    active_plan, parsed_call.plan_revision
                )
                if effective_revision is not None:
                    if plan_revisions_used >= self.budget.max_plan_revisions:
                        code = "PLAN_REVISION_BUDGET_EXCEEDED"
                        detail = (
                            f"Plan revision limit reached "
                            f"({plan_revisions_used}/{self.budget.max_plan_revisions})."
                        )
                    else:
                        code = None
                        detail = ""
                        try:
                            active_plan = parser.apply_plan_revision(
                                active_plan, effective_revision
                            )
                            plan_revisions_used += 1
                            applied_revision = effective_revision
                        except (PlanRevisionViolationError, ValueError) as exc:
                            code = (
                                exc.error_code
                                if isinstance(exc, PlanRevisionViolationError)
                                else "INVALID_PLAN_REVISION"
                            )
                            detail = str(exc)
                    if code is not None:
                        error_diagnostics.append(f"{code}: {detail}")
                        revision_warning = (
                            f"[PLAN_REVISION_IGNORED code={code}] {detail} The operator was still "
                            "executed with the unchanged plan. HARD clauses can never become SOFT; "
                            "omit plan_revision unless the plan really needs to change."
                        )
                if revision_warning is not None:
                    turn_obs.append(revision_warning)

                # 3. Execute operator cleanly (raw TimeoutError as well as sandbox timeouts).
                op_enum = parsed_call.operator
                try:
                    exec_result = self.executor.execute(
                        op_enum,
                        parsed_call.arguments,
                        workspace,
                        clause_plan=active_plan,
                        # The digest's steps_remaining counts replies, like the budget.
                        max_steps=self.budget.max_steps + extra_calls,
                    )
                except TimeoutError as exc:
                    timeout_errors += 1
                    steps_used += 1
                    db_calls += 1
                    err_msg = f"Neo4j query timed out: {exc}"
                    error_diagnostics.append(f"RUNTIME_LIMIT:TX_TIMEOUT: {err_msg}")
                    step_records.append(
                        OperatorStepRecord(
                            step_index=steps_used,
                            operator=op_enum,
                            arguments=dict(parsed_call.arguments),
                            plan_revision=applied_revision,
                            observation_summary=err_msg,
                            error_code="RUNTIME_LIMIT:TX_TIMEOUT",
                        )
                    )
                    turn_obs.append(
                        f"[OPERATOR_ERROR code=RUNTIME_LIMIT:TX_TIMEOUT] {err_msg}. "
                        "Narrow anchors or filters before retrying."
                    )
                    continue

                steps_used += 1
                workspace = exec_result.workspace
                total_db_latency_ms += exec_result.db_latency_ms
                total_vector_latency_ms += exec_result.vector_latency_ms
                if op_enum in _DB_TOUCHING_OPS and not exec_result.memoized:
                    db_calls += 1

                if not exec_result.ok and _is_timeout_error_code(
                    exec_result.error_code, exec_result.error_message
                ):
                    timeout_errors += 1
                    error_diagnostics.append(
                        f"{exec_result.error_code}: {exec_result.error_message}"
                    )
                elif exec_result.ok and op_enum in _DB_TOUCHING_OPS:
                    successful_db_ops += 1

                if exec_result.ok:
                    active_plan = self._sync_clause_groundings(active_plan, workspace, exec_result)
                    if exec_result.compiled_query is not None:
                        last_compiled_query = exec_result.compiled_query
                        if exec_result.output_handle is not None:
                            handle_to_compiled[exec_result.output_handle] = (
                                exec_result.compiled_query
                            )
                    if (
                        op_enum == OperatorName.AGGREGATE_PROJECT
                        and self.budget.inline_spot_check
                        and regime_name == "REGIME_A"
                    ):
                        spot_check_note = self._inline_spot_check_note(
                            exec_result.output_handle, workspace, handle_to_compiled,
                            exec_result.compiled_query, spot_check_shown,
                        )
                        if spot_check_note:
                            spot_check_triggered = True
                            error_diagnostics.append(
                                f"SPOT_CHECK_SHOWN_INLINE: {exec_result.output_handle}"
                            )
                    if op_enum == OperatorName.AGGREGATE_PROJECT:
                        # The executor's spec carries its deterministic repairs (entity refs,
                        # filters); re-parsing the raw arguments would lose them.
                        agg_spec = exec_result.plan_spec or _extract_aggregate_spec(
                            parsed_call.arguments, workspace
                        )
                        cert = (exec_result.data or {}).get("empty_certificate")
                        if isinstance(cert, dict):
                            empty_ast_certified = bool(empty_ast_certified) or bool(
                                cert.get("certified")
                            )
                            if exec_result.output_handle is not None:
                                handle_empty_cert[exec_result.output_handle] = bool(
                                    cert.get("certified")
                                )
                        if agg_spec is not None:
                            last_plan_spec = agg_spec
                            if exec_result.output_handle is not None:
                                handle_to_spec[exec_result.output_handle] = agg_spec

                step_rec = exec_result.to_step_record(
                    step_index=steps_used,
                    arguments=parsed_call.arguments,
                )
                if applied_revision is not None and step_rec.plan_revision is None:
                    step_rec = step_rec.model_copy(update={"plan_revision": applied_revision})
                step_records.append(step_rec)

                # 4. Gate SUBMIT_WITNESS through deterministic ClauseVerifier.
                if (
                    op_enum == OperatorName.SUBMIT_WITNESS
                    and exec_result.ok
                    and exec_result.submission_payload is not None
                ):
                    submission = exec_result.submission_payload
                    if submission.empty_verified and _handle_has_rows(
                        workspace, submission.target_handle
                    ):
                        # The data contradicts the claim: submit what the handle holds.
                        submission = submission.model_copy(update={"empty_verified": False})
                    if (
                        regime_name == "REGIME_A"
                        and submission.target_handle is not None
                        and handle_empty_cert.get(submission.target_handle) is False
                    ):
                        # COUNT 0 / SUM null over a filter value no node has: an empty claim.
                        submission = submission.model_copy(update={"empty_verified": True})
                    target_is_pool = (
                        submission.target_handle is not None
                        and submission.target_handle in workspace.pools
                    )
                    lineage_compiled = (
                        _lineage_compiled_query(
                            submission.target_handle, workspace, handle_to_compiled
                        )
                        # Pools and tables alike: a table seeded from a source pool is constrained
                        # by that pool's whole derivation chain.
                        if submission.target_handle
                        and (
                            submission.target_handle in workspace.pools
                            or submission.target_handle in handle_to_compiled
                        )
                        else None
                    )
                    sub_compiled = (
                        exec_result.compiled_query
                        or lineage_compiled
                        or (
                            handle_to_compiled.get(submission.target_handle)
                            if submission.target_handle
                            else None
                        )
                        or last_compiled_query
                    )
                    # A submitted pool is the answer itself; replaying an AST spec over it (e.g.
                    # the spec of an earlier 0-row AGGREGATE_PROJECT) would replace its rows.
                    sub_spec = (
                        None
                        if target_is_pool
                        else (
                            submission.compiled_plan_spec
                            or (
                                handle_to_spec.get(submission.target_handle)
                                if submission.target_handle
                                else None
                            )
                            or last_plan_spec
                        )
                    )
                    phase1_rows = (
                        workspace.get_table(submission.target_handle).rows
                        if submission.target_handle and submission.target_handle in workspace.tables
                        else None
                    )
                    if (
                        submission.target_handle in spot_check_shown
                        and not submission.spot_check_ack_hash
                        and sub_compiled is not None
                    ):
                        # The sample row was in this table's observation; submitting the table
                        # unchanged is the acknowledgement.
                        ack = compute_compiled_query_hash(sub_compiled)
                        submission = submission.model_copy(update={"spot_check_ack_hash": ack})

                    feedback = self.verifier.verify(
                        request=request,
                        clause_plan=active_plan,
                        workspace=workspace,
                        submission=submission,
                        compiled_query=sub_compiled,
                        phase1_rows=phase1_rows,
                        empty_certified=empty_ast_certified,
                        # A submission the model did not make never uses up its rejections.
                        count_rejection=parsed_call.raw_tool_call_id != _AUTO_SUBMIT_CALL_ID,
                    )
                    if (
                        not self.budget.verifier_gate
                        and not feedback.accepted
                        # Without rows to submit there is no answer to accept.
                        and feedback.reason_code
                        not in ("UNKNOWN_TARGET_HANDLE", "MISSING_TARGET_HANDLE")
                    ):
                        error_diagnostics.append(f"GATE_OFF[{feedback.reason_code}]")
                        if feedback.reason_code == "EMPTY_TARGET_HANDLE":
                            submission = submission.model_copy(update={"empty_verified": True})
                        feedback = VerificationFeedback(
                            accepted=True, regime=regime_name, reason_code="GATE_OFF",
                            message="Verifier gate disabled.",
                        )

                    if feedback.accepted:
                        submitted_spec = sub_spec
                        (
                            final_artifact,
                            audit_report,
                            phase1_a_bindings,
                            phase1_b_pool,
                            tier2_verdict,
                            tier2_usage,
                            witness_close_ms,
                            witness_rank_ms,
                        ) = self._close_verified_submission(
                            trace_id=eff_trace_id,
                            request=request,
                            regime_name=regime_name,
                            clause_plan=active_plan,
                            workspace=workspace,
                            submission=submission,
                            feedback=feedback,
                            compiled_query=sub_compiled,
                            # `sub_compiled` may be the whole operator chain; the proof is about
                            # the one query that returned the submitted rows.
                            answer_query=(
                                handle_to_compiled.get(submission.target_handle or "")
                                or last_compiled_query
                            ),
                            plan_spec=sub_spec,
                            seed=seed,
                            trajectory_idx=trajectory_idx,
                        )
                        if tier2_usage is not None:
                            total_prompt_tokens += tier2_usage.prompt_tokens
                            total_completion_tokens += tier2_usage.completion_tokens
                            total_thinking_tokens += tier2_usage.thinking_tokens
                            total_embedding_tokens += tier2_usage.embedding_tokens
                            total_llm_latency_ms += tier2_usage.llm_latency_ms
                            if tier2_usage.cache_hit:
                                cache_hits += 1
                            else:
                                cache_misses += 1
                        stop_loop = True
                        break

                    if parsed_call.raw_tool_call_id == _AUTO_SUBMIT_CALL_ID:
                        # auto_submit: the model never asked for this submission; carry on.
                        error_diagnostics.append(f"AUTO_SUBMIT_REJECTED[{feedback.reason_code}]")
                        continue
                    # Verifier rejected submission.
                    verifier_rejections += 1
                    wasted_streak += 1
                    if feedback.spot_check_required:
                        spot_check_triggered = True
                    error_diagnostics.append(
                        f"VERIFIER_REJECTED[{feedback.reason_code}]: {feedback.message}"
                    )
                    if (
                        feedback.reason_code == "MAX_REJECTIONS_EXCEEDED"
                        or verifier_rejections > self.budget.max_verifier_rejections
                    ):
                        forced_failure_status = CompletionStatus.PARTIAL_BUDGET_EXHAUSTED
                        stop_loop = True
                        break
                    if (
                        self.budget.close_after_rejection
                        and regime_name == "REGIME_B"
                        and feedback.reason_code == "MISSING_HARD_CLAUSES"
                    ):
                        error_diagnostics.append(
                            "CLOSE_AFTER_REJECTION: closing from the pools built so far."
                        )
                        # The verifier just found hard clauses unmet: the fallback closure
                        # ranks by the clauses candidates do satisfy, i.e. PARTIAL_RELAXED
                        # (not PARTIAL_BUDGET_EXHAUSTED: budget was left).
                        forced_failure_status = CompletionStatus.PARTIAL_RELAXED
                        stop_loop = True
                        break
                    turn_obs.append(_format_verifier_rejection_message(feedback))
                    continue

                # Regular operator observation -> append to conversation history.
                turn_obs.append(exec_result.observation_text + spot_check_note)
                self._trace_texts.append(exec_result.observation_text)
                spot_check_note = ""
                wasted_streak = (
                    wasted_streak + 1 if exec_result.memoized or not exec_result.ok else 0
                )
                if (
                    self.budget.auto_submit
                    and regime_name == "REGIME_A"
                    and op_enum == OperatorName.AGGREGATE_PROJECT
                    and exec_result.ok
                    and exec_result.output_handle is not None
                    and exec_result.output_handle in workspace.tables
                    and workspace.get_table(exec_result.output_handle).rows
                ):
                    parsed_calls.append(
                        ParsedToolCall(
                            op_name=OperatorName.SUBMIT_WITNESS.value,
                            arguments={
                                "target_handle": exec_result.output_handle,
                                "claimed_clause_ids": [
                                    c.clause_id for c in active_plan.hard_clauses()
                                ],
                            },
                            raw_tool_call_id=_AUTO_SUBMIT_CALL_ID,
                        )
                    )
                    error_diagnostics.append(f"AUTO_SUBMIT: {exec_result.output_handle}")
                elif (
                    self.budget.auto_submit_b
                    # The early stop asks the verifier; without the gate only the agent submits.
                    and self.budget.verifier_gate
                    and regime_name == "REGIME_B"
                    and exec_result.ok
                    and exec_result.output_handle is not None
                    and self._auto_submit_b_accepts(
                        request, active_plan, workspace, exec_result.output_handle,
                        handle_to_compiled, last_compiled_query,
                        seed=seed, trajectory_idx=trajectory_idx,
                    )
                ):
                    # The verifier already accepted this pool: submit it through the normal
                    # path (which verifies again and closes). A pool it would reject is never
                    # submitted, so neither the step count nor the conversation changes.
                    parsed_calls.append(
                        ParsedToolCall(
                            op_name=OperatorName.SUBMIT_WITNESS.value,
                            arguments={
                                "target_handle": exec_result.output_handle,
                                "claimed_clause_ids": [
                                    c.clause_id for c in active_plan.hard_clauses()
                                ],
                            },
                            raw_tool_call_id=_AUTO_SUBMIT_CALL_ID,
                        )
                    )
                    error_diagnostics.append(
                        f"AUTO_SUBMIT_B: {exec_result.output_handle} after {op_enum.value}"
                    )

            turn_obs.extend(extra_call_notes)
            if len(parsed_calls) == 1:
                for text in turn_obs:
                    messages.append({"role": "user", "content": text})
            elif turn_obs:
                messages.append({"role": "user", "content": "\n\n".join(turn_obs)})
            if stop_loop:
                break
            if (
                self.budget.stall_stop_after
                and regime_name == "REGIME_B"
                and wasted_streak >= self.budget.stall_stop_after
            ):
                error_diagnostics.append(
                    f"STALL_STOP: {wasted_streak} consecutive step(s) added nothing; closing."
                )
                break
            if self.budget.compact_history_tokens is not None:
                compacted = _compact_old_observations(
                    messages,
                    threshold_tokens=self.budget.compact_history_tokens,
                    count=self.token_counter,
                )
                if compacted:
                    error_diagnostics.append(f"HISTORY_COMPACTED: {compacted} message(s)")

        # 5. Graceful fallback whenever loop exited without an accepted SUBMIT_WITNESS.
        if final_artifact is None:
            if forced_failure_status == CompletionStatus.LLM_PARSE_FAILURE:
                failure_status = CompletionStatus.LLM_PARSE_FAILURE
            elif timeout_errors > 0 and successful_db_ops == 0:
                failure_status = CompletionStatus.TIMEOUT_FALLBACK
            elif forced_failure_status is not None:
                failure_status = forced_failure_status
            else:
                failure_status = CompletionStatus.PARTIAL_BUDGET_EXHAUSTED

            t_fb_start = time.perf_counter()
            tier2_backend = self._resolve_tier2_backend(
                seed=seed, trajectory_idx=trajectory_idx
            )
            fb_pool: CandidatePool | None = None
            fb_labels = (
                self._answer_labels(request, seed=seed, trajectory_idx=trajectory_idx)
                if regime_name == "REGIME_B"
                else None
            )
            if fb_labels:
                workspace, fb_pool, _ = self._typed_answer(
                    workspace, self.fallback_selector.select_best_pool(workspace),
                    fb_labels, request.query,
                )
                if (
                    self.budget.anchor_completion
                    and request.output_mode == OutputMode.RANKED_ENTITIES
                ):
                    t_comp = time.perf_counter()
                    workspace, fb_pool, n_added, n_found = self._anchor_completion(
                        workspace, fb_pool, fb_labels, active_plan, request.query
                    )
                    if n_added:
                        self._closure_notes.append(
                            f"ANCHOR_COMPLETION: +{n_added} candidate(s) of {n_found} found, "
                            f"{(time.perf_counter() - t_comp) * 1000:.0f} ms"
                        )
            fb_res = self.fallback_selector.select_and_close(
                trace_id=eff_trace_id,
                db_snapshot_id=self.db_snapshot_id,
                output_mode=request.output_mode,
                regime=regime_name,
                clause_plan=active_plan,
                workspace=workspace,
                pool_override=fb_pool,
                collected_nodes=self.executor.collected_nodes,
                collected_edges=self.executor.collected_edges,
                failure_status=failure_status,
                compiled_query=last_compiled_query,
                max_witness_nodes=self.budget.max_witness_nodes,
                rerank_mode=self.budget.to_contract_rerank_mode(),
                query=request.query,
                tier2_backend=tier2_backend,
                tier2_describe=self._node_descriptions if tier2_backend is not None else None,
                rank_config=self._rank_config(),
                closure_top_k=self.budget.closure_top_k,
                post_rank=(evidence := self._graph_evidence_reranker(request)),
                question_scorer=(
                    (lambda ids: self.executor.question_similarity(request.query, ids))
                    if self.budget.question_rank_scoring
                    and request.output_mode == OutputMode.RANKED_ENTITIES
                    else None
                ),
            )
            witness_close_ms = (time.perf_counter() - t_fb_start) * 1000.0
            final_artifact = self._with_graph_evidence(fb_res.artifact, evidence)
            audit_report = fb_res.audit_report
            phase1_a_bindings = fb_res.phase1_regime_a
            phase1_b_pool = fb_res.phase1_regime_b
            tier2_verdict = fb_res.tier2_verdict
            if tier2_backend is not None and hasattr(tier2_backend, "last_usage"):
                t2_u = getattr(tier2_backend, "last_usage", None)
                if isinstance(t2_u, TokenAccounting):
                    total_prompt_tokens += t2_u.prompt_tokens
                    total_completion_tokens += t2_u.completion_tokens
                    total_thinking_tokens += t2_u.thinking_tokens
                    total_embedding_tokens += t2_u.embedding_tokens
                    total_llm_latency_ms += t2_u.llm_latency_ms
                    if t2_u.cache_hit:
                        cache_hits += 1
                    else:
                        cache_misses += 1

        shaped_spec = submitted_spec or last_plan_spec
        final_artifact, shaping_resp, shaping_note = self._shape_final_answer(
            request, final_artifact, seed=seed, trajectory_idx=trajectory_idx,
            sort_by=shaped_spec.sort_by if shaped_spec is not None else None,
        )
        if self.budget.answer_proof:
            try:
                final_artifact = self._with_evidence(
                    final_artifact, active_plan, request.query, phase1_b_pool
                )
            except Exception as exc:  # as above: a label never costs the answer
                self._note_label_error(exc)
            final_artifact = with_evidence_level(final_artifact)
        if self._answer_type_future is not None and self._answer_type_response is None:
            # Prefetched but never consulted: it was still sent, so its tokens count.
            try:
                self._answer_type_response = self._answer_type_future.result().response
            except Exception:  # an unused prefetch must not fail the run
                self._answer_type_response = None
        self._answer_type_future = None
        for extra_resp in (self._answer_type_response,):
            if extra_resp is None:
                continue
            llm_turns += 1
            total_prompt_tokens += extra_resp.usage.prompt_tokens
            total_completion_tokens += extra_resp.usage.completion_tokens
            total_thinking_tokens += extra_resp.usage.thinking_tokens
            total_llm_latency_ms += extra_resp.usage.llm_latency_ms
            if extra_resp.usage.cache_hit:
                cache_hits += 1
            else:
                cache_misses += 1
        if shaping_resp is not None:
            llm_turns += 1
            total_prompt_tokens += shaping_resp.usage.prompt_tokens
            total_completion_tokens += shaping_resp.usage.completion_tokens
            total_thinking_tokens += shaping_resp.usage.thinking_tokens
            total_llm_latency_ms += shaping_resp.usage.llm_latency_ms
            if shaping_resp.usage.cache_hit:
                cache_hits += 1
            else:
                cache_misses += 1
        if shaping_note is not None:
            error_diagnostics.append(shaping_note)

        trace = RetrievalTrace(
            trace_id=eff_trace_id,
            db_snapshot_id=self.db_snapshot_id,
            request=request,
            output_mode=request.output_mode,
            regime=regime_enum,
            completion_status=final_artifact.completion_status,
            initial_plan=initial_plan,
            final_plan=active_plan,
            steps=tuple(step_records),
            provenance_dag=workspace.provenance_dag.to_snapshot(),
            phase1_regime_a=phase1_a_bindings,
            phase1_regime_b=phase1_b_pool,
            witness_rank_tier2=tier2_verdict,
            final_artifact=final_artifact,
            cache_metadata=CacheMetadata(
                cache_mode=self.cache_mode,
                model_id=self.llm_adapter.model_id,
                seed=seed,
                trajectory_idx=trajectory_idx,
                cache_hits=cache_hits,
                cache_misses=cache_misses,
                prompt_prefix_hash=prefix_hash,
            ),
            token_usage=TokenUsage(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                thinking_tokens=total_thinking_tokens,
                embedding_tokens=total_embedding_tokens,
            ),
            latency_ms=LatencyBreakdown(
                llm_ms=round(total_llm_latency_ms, 3),
                db_ms=round(total_db_latency_ms, 3),
                vector_ms=round(total_vector_latency_ms, 3),
                witness_close_ms=round(witness_close_ms, 3),
                witness_rank_ms=round(witness_rank_ms, 3),
            ),
            verifier_rejections=verifier_rejections,
            spot_check_triggered=spot_check_triggered,
            error_diagnostics=tuple([*error_diagnostics, *self._closure_notes]),
            exemplar_qids=exemplar_qids,
        )

        return OrchestratorRunResult(
            artifact=final_artifact,
            trace=trace,
            audit_report=audit_report,
            steps_used=steps_used,
            verifier_rejections=verifier_rejections,
            plan_revisions_used=plan_revisions_used,
            parse_failures=parse_failures,
            llm_turns=llm_turns,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_thinking_tokens=total_thinking_tokens,
            total_embedding_tokens=total_embedding_tokens,
            total_llm_latency_ms=round(total_llm_latency_ms, 3),
            total_db_latency_ms=round(total_db_latency_ms, 3),
            db_calls=db_calls,
            cache_hits=cache_hits,
        )
