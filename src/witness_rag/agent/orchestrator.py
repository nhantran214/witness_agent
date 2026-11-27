"""Verifier-gated Hybrid LPG Retrieval Agent Orchestrator implementing F2 FSM (U6, AE4)."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.agent.answer_shaper import AnswerShaper
from witness_rag.agent.answer_type import AnswerTypeResolver
from witness_rag.agent.clause_planner import (
    RESPONSE_FORMAT as CLAUSE_PLAN_RESPONSE_FORMAT,
)
from witness_rag.agent.clause_planner import (
    ClausePlanningError,
    build_planning_prompt,
    is_output_only_clause,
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
from witness_rag.llm.adapter import (
    CachedListwiseRerankerBackend,
    LLMAdapter,
    LLMResponse,
    TokenAccounting,
)
from witness_rag.llm.parser import (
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
from witness_rag.witness.minimality_audit import (
    MinimalityAuditReport,
    audit_witness_minimality,
)
from witness_rag.witness.regime_a import (
    RegimeAPhase1Extractor,
    close_regime_a_offline,
)
from witness_rag.witness.regime_b import close_regime_b_offline_with_audit
from witness_rag.witness.verifier import (
    ClauseVerifier,
    VerificationFeedback,
    route_regime,
)
from witness_rag.witness.witness_rank import ListwiseRerankerBackend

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


_FORCE_AGGREGATE_PROJECT: dict[str, Any] = {
    "type": "function",
    "function": {"name": OperatorName.AGGREGATE_PROJECT.value},
}


class AgentBudgetConfig(BaseModel):
    """Hard execution budget enforced by WitnessAgentOrchestrator (F2, U6)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: int = Field(default=10, ge=1, le=30)
    max_verifier_rejections: int = Field(default=2, ge=0, le=5)
    max_plan_revisions: int = Field(default=2, ge=0, le=10)
    max_parse_retries: int = Field(default=2, ge=0, le=5)
    max_nodes_touched: int = Field(default=5000, ge=50)
    max_total_tokens: int = Field(default=32000, ge=1000)
    # Per-request prompt ceiling (messages + tool schemas), e.g. max_model_len - max_tokens.
    # None disables context-window management (unbounded API models).
    max_prompt_tokens: int | None = Field(default=None, ge=1)
    # PLAN_CLAUSES: "llm" decomposes the question with one structured-output call when the
    # caller supplies no ClausePlan; "default" starts from a single generic HARD clause.
    clause_planning: Literal["default", "llm"] = "default"
    # Regime A compile-first: the first tool turn of an EXACT_TABLE query is constrained to
    # AGGREGATE_PROJECT so the whole question is written as one AST (guarded by the same
    # Clause-to-AST / lineage / spot-check verification) instead of a long operator chain.
    regime_a_compile_first: bool = False
    # With compile-first, list question spans that are exact node names (and their labels) in
    # the first prompt, so filters land on the right node type (value linking, no LLM call).
    mention_grounding: bool = False
    # EXACT_TABLE: project the final table onto the columns the question asks for (one short
    # constrained LLM call for multi-column tables; pools expose their nodes' properties).
    answer_shaping: bool = False
    # RANKED_ENTITIES: score every final candidate against the whole question at closure, so a
    # pool that never went through SCORE_SEMANTIC does not tie on Tier-1 (no LLM call).
    question_rank_scoring: bool = False
    # RANKED_ENTITIES: an empty answer degrades to PARTIAL_RELAXED, ranking the trajectory's
    # non-anchor pool members by the clauses they satisfy and their question similarity.
    relaxed_empty_ranking: bool = False
    # RANKED_ENTITIES: one constrained LLM call reads the node type the question asks for; a
    # final pool of another type is replaced by the trajectory's pools of that type, or by a
    # search of that type for the question (PARTIAL_RELAXED).
    answer_type_guard: bool = False
    max_witness_nodes: int = Field(default=50, ge=5)
    witness_rerank_mode: Literal["deterministic", "llm_listwise"] = "deterministic"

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


def _handle_sort_key(handle: str) -> tuple[str, int]:
    prefix, _, num = handle.partition("_")
    return (prefix, int(num) if num.isdigit() else 0)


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
    ) -> None:
        self.llm_adapter = llm_adapter
        # Conservative default (~3 chars/token); live runs pass the model's real tokenizer.
        self.token_counter: Callable[[str], int] = token_counter or (lambda t: (len(t) + 2) // 3)
        self.executor = executor
        self.verifier = verifier
        self.schema_registry = schema_registry
        self.db_snapshot_id = db_snapshot_id
        self.budget = budget or AgentBudgetConfig()
        self.cache_mode: CacheMode = cache_mode
        self.tier2_reranker = tier2_reranker
        self.domain_notes = domain_notes
        self.fallback_selector = fallback_selector or FallbackWitnessSelector()
        self._name_index: NameIndex | None = None
        self.answer_shaper = AnswerShaper(
            llm_adapter, db_snapshot_id=db_snapshot_id, cache_mode=cache_mode
        )
        self.answer_type_resolver = AnswerTypeResolver(
            llm_adapter, db_snapshot_id=db_snapshot_id, cache_mode=cache_mode
        )
        # Answer-type LLM response of the current run (counted with the run's tokens).
        self._answer_type_response: LLMResponse | None = None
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

    def _answer_labels(
        self, request: QueryRequest, *, seed: int, trajectory_idx: int
    ) -> frozenset[str] | None:
        """Node labels the question asks to be returned (None: guard off or unreadable)."""
        if (
            not self.budget.answer_type_guard
            or request.output_mode != OutputMode.RANKED_ENTITIES
        ):
            return None
        resolved = self.answer_type_resolver.resolve(
            request.query, self.schema_registry.labels, examples=self._examples_per_label(),
            seed=seed, trajectory_idx=trajectory_idx,
        )
        self._answer_type_response = resolved.response
        return frozenset(resolved.labels) if resolved.labels else None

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
        trajectory_idx: int,
    ) -> tuple[WitnessArtifact, LLMResponse | None, str | None]:
        """Project an EXACT_TABLE answer onto the asked columns (see `answer_shaper`)."""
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
        shaped = self.answer_shaper.shape(
            request.query, columns, rows, seed=seed, trajectory_idx=trajectory_idx
        )
        if shaped.rows == tuple(dict(r) for r in agg.rows):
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
        if self._name_index is None:
            self._name_index = NameIndex.from_client(
                self.executor.client, self.schema_registry, self.executor.compiler
            )
        return self._name_index.link(question)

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
        )
        witness_rank_ms = (time.perf_counter() - t_rank_start) * 1000.0
        if is_relaxed:
            artifact = _with_relaxed_unverified(artifact, clause_plan, submission)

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
        self.executor.output_mode = request.output_mode
        self.executor.question = request.query

        op_registry = OperatorRegistry(enabled_operators=request.enabled_operators)
        self.executor.operator_registry = op_registry
        parser = ToolCallParser(op_registry)

        # Static prefix-cached system prompt (100% deterministic for same snapshot + ops).
        system_prompt = build_static_system_prompt(
            self.schema_registry,
            op_registry,
            domain_notes=self.domain_notes,
        )
        prefix_hash = compute_prompt_prefix_hash(
            system_prompt,
            [op.value for op in op_registry.enabled_operators],
        )

        planning_resp: LLMResponse | None = None
        planning_error: str | None = None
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
        tool_schema_tokens = self.token_counter(json.dumps(tool_schemas))

        initial_digest = workspace.build_state_digest(
            clause_plan=active_plan,
            max_steps=self.budget.max_steps,
        )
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
                ),
            },
        ]

        steps_used = 0
        verifier_rejections = 0
        plan_revisions_used = 0
        parse_failures = 0
        consecutive_parse_failures = 0
        llm_turns = 0
        self._answer_type_response = None
        spot_check_triggered = False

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
        error_diagnostics: list[str] = []
        if planning_error is not None:
            error_diagnostics.append(planning_error)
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

        while steps_used < self.budget.max_steps and loop_turns < max_loop_turns:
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

            # 1. Strict tool-call parsing with up to `max_parse_retries` schema-repair turns.
            try:
                parsed_call = parser.parse_response(
                    tool_calls=llm_resp.tool_calls,
                    content=llm_resp.content,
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

            # Record valid assistant tool-call message.
            if llm_resp.tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": llm_resp.content,
                        "tool_calls": list(llm_resp.tool_calls),
                    }
                )
            else:
                messages.append({"role": "assistant", "content": llm_resp.content})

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
                        active_plan = parser.apply_plan_revision(active_plan, effective_revision)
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
                messages.append({"role": "user", "content": revision_warning})

            # 3. Execute operator cleanly (catching raw TimeoutError as well as sandbox timeouts).
            op_enum = parsed_call.operator
            try:
                exec_result = self.executor.execute(
                    op_enum,
                    parsed_call.arguments,
                    workspace,
                    clause_plan=active_plan,
                    max_steps=self.budget.max_steps,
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
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[OPERATOR_ERROR code=RUNTIME_LIMIT:TX_TIMEOUT] {err_msg}. "
                            "Narrow anchors or filters before retrying."
                        ),
                    }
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

                feedback = self.verifier.verify(
                    request=request,
                    clause_plan=active_plan,
                    workspace=workspace,
                    submission=submission,
                    compiled_query=sub_compiled,
                    phase1_rows=phase1_rows,
                    empty_certified=empty_ast_certified,
                )

                if feedback.accepted:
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
                    break

                # Verifier rejected submission.
                verifier_rejections += 1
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
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": _format_verifier_rejection_message(feedback),
                    }
                )
                continue

            # Regular operator observation -> append to conversation history.
            messages.append({"role": "user", "content": exec_result.observation_text})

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
                question_scorer=(
                    (lambda ids: self.executor.question_similarity(request.query, ids))
                    if self.budget.question_rank_scoring
                    and request.output_mode == OutputMode.RANKED_ENTITIES
                    else None
                ),
            )
            witness_close_ms = (time.perf_counter() - t_fb_start) * 1000.0
            final_artifact = fb_res.artifact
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

        final_artifact, shaping_resp, shaping_note = self._shape_final_answer(
            request, final_artifact, seed=seed, trajectory_idx=trajectory_idx
        )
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
            error_diagnostics=tuple(error_diagnostics),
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
