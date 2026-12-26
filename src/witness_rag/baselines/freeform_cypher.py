"""Compute-matched Freeform Text-to-Cypher baseline with self-correction & EX voting (R13, U7)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from witness_rag.baselines.common import BaselineRunResult
from witness_rag.cache.sqlite_cache import CacheMode
from witness_rag.compiler.sandbox import (
    CypherSandbox,
    ExplainCapableExecutor,
    SandboxViolationError,
)
from witness_rag.contracts.clauses import DomainId, OutputMode, QueryRequest
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import LLMAdapter
from witness_rag.llm.prompts import (
    UNTRUSTED_DATA_SECURITY_INSTRUCTION,
    compute_prompt_prefix_hash,
)
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.executor import GraphQueryClient
from witness_rag.operators.observation import (
    truncate_to_token_budget,
    wrap_untrusted_graph_data,
)
from witness_rag.voting.consensus import (
    ERROR_TIER_STATUSES,
    canonical_ex_cluster_key,
    run_multi_trajectory,
)

_FENCED_CYPHER_RE = re.compile(
    r"```(?:cypher|sql|text)?\s*\n(.*?)```",
    re.IGNORECASE | re.DOTALL,
)
_RAW_CYPHER_START_RE = re.compile(
    r"^\s*(?:CYPHER\s+\d+\s+)?("
    r"MATCH|OPTIONAL\s+MATCH|CALL|WITH|UNWIND|RETURN|"
    r"CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|FOREACH|ALTER|GRANT|DENY|REVOKE"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _CypherTrajectoryOutcome:
    traj_idx: int
    completion_status: CompletionStatus
    exact_rows: tuple[dict[str, Any], ...]
    ranked_candidates: tuple[DomainId, ...]
    generated_cypher: str | None
    prompt_tokens: int
    completion_tokens: int
    thinking_tokens: int
    db_calls: int
    steps_used: int
    llm_latency_ms: float
    db_latency_ms: float
    sandbox_violations: tuple[dict[str, str], ...]
    diagnostics: tuple[str, ...]


def extract_cypher_from_response(content: str) -> str | None:
    """Extract a Cypher query from JSON, fenced markdown, or raw Cypher response text."""
    text = content.strip()
    if not text:
        return None

    try:
        parsed = json.loads(text)
        if isinstance(parsed, Mapping):
            raw = parsed.get("cypher") or parsed.get("query")
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    fenced = _FENCED_CYPHER_RE.search(text)
    if fenced is not None:
        inner = fenced.group(1).strip()
        if inner:
            return inner

    if _RAW_CYPHER_START_RE.match(text):
        return text

    return None


def _ids_in_value(val: Any, domain_id_prop: str) -> list[DomainId]:
    """Ids in one returned value: a scalar id, a node (property map) or a list of them."""
    if isinstance(val, bool) or val is None:
        return []
    if isinstance(val, int):
        return [val]
    if isinstance(val, str):
        return [val.strip()] if val.strip() else []
    if isinstance(val, Mapping):
        return _ids_in_value(val.get(domain_id_prop), domain_id_prop)
    if isinstance(val, list | tuple):
        return [i for v in val for i in _ids_in_value(v, domain_id_prop)]
    return []


def _extract_candidate_ids_from_rows(
    rows: tuple[dict[str, Any], ...],
    domain_id_prop: str,
) -> tuple[DomainId, ...]:
    """Ranked node ids from result rows, in row order.

    Per row, the first column that carries the graph's id property wins: a column named after
    it (`node_idx`, `n.node_idx`, `drug_node_idx`, or `domain_id`), else a returned node or list
    of nodes. A generic `id` column is not used: in STaRK it is the source database's id (e.g.
    a DrugBank accession), not the node identifier the answers are scored on.
    """

    def _is_id_key(key: str) -> bool:
        k = key.lower()
        return k in (domain_id_prop, "domain_id") or k.endswith(
            (f".{domain_id_prop}", f"_{domain_id_prop}")
        )

    ids: list[DomainId] = []
    seen: set[DomainId] = set()
    for row in rows:
        keyed = [v for k, v in row.items() if _is_id_key(str(k))]
        nodes = [v for v in row.values() if isinstance(v, Mapping | list | tuple)]
        for val in keyed + nodes:
            found = _ids_in_value(val, domain_id_prop)
            if found:
                for did in found:
                    if did not in seen:
                        seen.add(did)
                        ids.append(did)
                break
    return tuple(ids)


def _ranked_answer_instruction(domain_id_prop: str) -> str:
    """Output contract for RANKED_ENTITIES questions: answers are scored by node id."""
    return (
        "Answer format: the answer is a list of nodes, scored by their identifier property "
        f"`{domain_id_prop}`. RETURN that property of the answer nodes as a column named "
        f"`{domain_id_prop}`, best answers first, e.g. "
        f"`RETURN DISTINCT n.{domain_id_prop} AS {domain_id_prop} LIMIT 100`. "
        "Names or other properties cannot be scored.\n"
    )


def _build_freeform_system_prompt(schema_registry: SchemaSymbolRegistry) -> str:
    return "\n".join(
        [
            "You are a read-only Text-to-Cypher baseline operating over a Neo4j Labeled "
            "Property Graph.",
            "RULES:",
            "1. Emit ONLY a single read-only Cypher query (MATCH / OPTIONAL MATCH / WHERE / "
            "WITH / RETURN). Writes, DDL, unbounded paths, AllNodesScan, and unsafe CALL "
            "procedures are strictly blocked by the 4-layer sandbox.",
            "2. Return JSON `{\"cypher\": \"...\"}` or a ```cypher ... ``` block.",
            "3. If the sandbox or engine returns an error, repair your Cypher query and retry.",
            "",
            UNTRUSTED_DATA_SECURITY_INSTRUCTION,
            "",
            "GRAPH SCHEMA (STATIC SNAPSHOT PROFILE):",
            schema_registry.render_schema_summary(),
        ]
    )


class FreeformCypherBaseline:
    """Compute-matched Text-to-Cypher baseline with 4-layer CypherSandbox and EX voting."""

    def __init__(
        self,
        *,
        llm_adapter: LLMAdapter,
        client: GraphQueryClient,
        schema_registry: SchemaSymbolRegistry,
        db_snapshot_id: str,
        sandbox: CypherSandbox | None = None,
        max_steps: int = 10,
        obs_token_cap: int = 2000,
        max_concurrent_trajectories: int = 1,
        cache_mode: CacheMode = "read_write",
        baseline_name: str = "freeform_cypher",
    ) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.llm_adapter = llm_adapter
        self.client = client
        self.schema_registry = schema_registry
        self.db_snapshot_id = db_snapshot_id
        self.sandbox = sandbox or CypherSandbox()
        self.max_steps = max_steps
        self.obs_token_cap = obs_token_cap
        self.max_concurrent_trajectories = max(1, max_concurrent_trajectories)
        self.cache_mode: CacheMode = cache_mode
        self.baseline_name = baseline_name

    def _run_single_trajectory(
        self,
        request: QueryRequest,
        *,
        trajectory_idx: int,
        seed: int,
        system_prompt: str,
        prefix_hash: str,
    ) -> _CypherTrajectoryOutcome:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Query ID: {request.query_id}\n"
                    f"Output Mode: {request.output_mode.value}\n"
                    f"Question: {request.query}\n"
                    + (
                        _ranked_answer_instruction(self.schema_registry.domain_id_property)
                        if request.output_mode == OutputMode.RANKED_ENTITIES
                        else ""
                    )
                    + "Generate a single read-only Cypher query to answer the question."
                ),
            },
        ]

        prompt_tokens = 0
        completion_tokens = 0
        thinking_tokens = 0
        db_calls = 0
        steps_used = 0
        llm_latency_ms = 0.0
        db_latency_ms = 0.0

        sandbox_violations: list[dict[str, str]] = []
        diagnostics: list[str] = []
        parse_errors = 0
        timeout_errors = 0

        for _step in range(self.max_steps):
            steps_used += 1
            resp = self.llm_adapter.generate(
                messages,
                seed=seed + trajectory_idx,
                trajectory_idx=trajectory_idx,
                db_snapshot_id=self.db_snapshot_id,
                cache_mode=self.cache_mode,
                prompt_prefix_hash=prefix_hash,
            )
            prompt_tokens += resp.usage.prompt_tokens
            completion_tokens += resp.usage.completion_tokens
            thinking_tokens += resp.usage.thinking_tokens
            llm_latency_ms += resp.usage.llm_latency_ms
            messages.append({"role": "assistant", "content": resp.content})

            cypher = extract_cypher_from_response(resp.content)
            if cypher is None:
                parse_errors += 1
                diagnostics.append("PARSE_ERROR: Could not extract Cypher query from response.")
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[PARSE_ERROR] Could not extract a Cypher query. "
                            "Return JSON `{\"cypher\": \"MATCH ... RETURN ...\"}`."
                        ),
                    }
                )
                continue

            # Enforce 4-layer CypherSandbox explicitly before execution.
            try:
                self.sandbox.validate_static(cypher)
                if isinstance(self.client, ExplainCapableExecutor):
                    self.sandbox.validate_and_explain(cypher, None, self.client)
            except SandboxViolationError as exc:
                fb = exc.to_feedback_dict()
                sandbox_violations.append(fb)
                diagnostics.append(f"{exc.layer}:{exc.code}: {exc.message}")
                err_obs, _ = truncate_to_token_budget(
                    "[SANDBOX_VIOLATION]\n"
                    + json.dumps(fb, ensure_ascii=False, sort_keys=True),
                    self.obs_token_cap,
                )
                messages.append({"role": "user", "content": err_obs})
                continue

            try:
                qres = self.client.execute_read_safe(cypher)
                db_calls += 1
                db_latency_ms += qres.elapsed_ms
            except SandboxViolationError as exc:
                db_calls += 1
                fb = exc.to_feedback_dict()
                sandbox_violations.append(fb)
                diagnostics.append(f"{exc.layer}:{exc.code}: {exc.message}")
                if "TIMEOUT" in exc.code.upper():
                    timeout_errors += 1
                err_obs, _ = truncate_to_token_budget(
                    "[SANDBOX_VIOLATION]\n"
                    + json.dumps(fb, ensure_ascii=False, sort_keys=True),
                    self.obs_token_cap,
                )
                messages.append({"role": "user", "content": err_obs})
                continue
            except Exception as exc:
                db_calls += 1
                classified = self.sandbox.classify_runtime_error(exc)
                fb = classified.to_feedback_dict()
                diagnostics.append(f"{classified.layer}:{classified.code}: {classified.message}")
                if "TIMEOUT" in classified.code.upper() or isinstance(exc, TimeoutError):
                    timeout_errors += 1
                err_obs, _ = truncate_to_token_budget(
                    "[EXECUTION_ERROR]\n"
                    + json.dumps(fb, ensure_ascii=False, sort_keys=True),
                    self.obs_token_cap,
                )
                messages.append({"role": "user", "content": err_obs})
                continue

            rows = tuple(dict(r) for r in qres.rows)
            # Safely wrap any row previews with `<untrusted_graph_data>` escaping.
            preview_json = json.dumps(
                list(rows[:10]), ensure_ascii=False, sort_keys=True, default=str
            )
            safe_preview = wrap_untrusted_graph_data(preview_json)
            bounded_obs, _ = truncate_to_token_budget(
                f"[QUERY_OK row_count={len(rows)}] {safe_preview}",
                self.obs_token_cap,
            )
            messages.append({"role": "user", "content": bounded_obs})

            status = (
                CompletionStatus.VERIFIED_COMPLETE if rows else CompletionStatus.EMPTY_VERIFIED
            )
            ranked_ids = _extract_candidate_ids_from_rows(
                rows,
                self.schema_registry.domain_id_property,
            )
            return _CypherTrajectoryOutcome(
                traj_idx=trajectory_idx,
                completion_status=status,
                exact_rows=rows,
                ranked_candidates=ranked_ids,
                generated_cypher=cypher,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                thinking_tokens=thinking_tokens,
                db_calls=db_calls,
                steps_used=steps_used,
                llm_latency_ms=round(llm_latency_ms, 3),
                db_latency_ms=round(db_latency_ms, 3),
                sandbox_violations=tuple(sandbox_violations),
                diagnostics=tuple(diagnostics),
            )

        if timeout_errors > 0:
            fail_status = CompletionStatus.TIMEOUT_FALLBACK
        elif parse_errors == steps_used:
            fail_status = CompletionStatus.LLM_PARSE_FAILURE
        else:
            fail_status = CompletionStatus.EMPTY_FAILED

        return _CypherTrajectoryOutcome(
            traj_idx=trajectory_idx,
            completion_status=fail_status,
            exact_rows=(),
            ranked_candidates=(),
            generated_cypher=None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=thinking_tokens,
            db_calls=db_calls,
            steps_used=steps_used,
            llm_latency_ms=round(llm_latency_ms, 3),
            db_latency_ms=round(db_latency_ms, 3),
            sandbox_violations=tuple(sandbox_violations),
            diagnostics=tuple(diagnostics),
        )

    def run(
        self,
        request: QueryRequest,
        *,
        n_trajectories: int | None = None,
        seed: int = 42,
    ) -> BaselineRunResult:
        """Run n in {1, 3} self-correction trajectories with column-invariant EX voting."""
        eff_n = n_trajectories if n_trajectories is not None else request.n_trajectories
        if eff_n < 1:
            raise ValueError(f"n_trajectories must be >= 1, got {eff_n}")

        system_prompt = _build_freeform_system_prompt(self.schema_registry)
        prefix_hash = compute_prompt_prefix_hash(system_prompt, ("FREEFORM_CYPHER",))

        outcomes = run_multi_trajectory(
            lambda idx: self._run_single_trajectory(
                request,
                trajectory_idx=idx,
                seed=seed,
                system_prompt=system_prompt,
                prefix_hash=prefix_hash,
            ),
            eff_n,
            max_concurrent_trajectories=self.max_concurrent_trajectories,
        )

        total_prompt = sum(o.prompt_tokens for o in outcomes)
        total_completion = sum(o.completion_tokens for o in outcomes)
        total_thinking = sum(o.thinking_tokens for o in outcomes)
        total_db_calls = sum(o.db_calls for o in outcomes)
        total_steps = sum(o.steps_used for o in outcomes)
        total_llm_ms = round(sum(o.llm_latency_ms for o in outcomes), 3)
        total_db_ms = round(sum(o.db_latency_ms for o in outcomes), 3)
        all_violations = [v for o in outcomes for v in o.sandbox_violations]

        valid = [o for o in outcomes if o.completion_status not in ERROR_TIER_STATUSES]
        filtered_errors = len(outcomes) - len(valid)

        if not valid:
            winner = outcomes[0]
            vote_counts = {"ALL_ERROR_FALLBACK": len(outcomes)}
        else:
            clusters: dict[str, list[_CypherTrajectoryOutcome]] = {}
            for out in valid:
                key = canonical_ex_cluster_key(
                    out.exact_rows,
                    is_empty_verified=(
                        out.completion_status == CompletionStatus.EMPTY_VERIFIED
                    ),
                )
                clusters.setdefault(key, []).append(out)
            vote_counts = {k: len(members) for k, members in clusters.items()}

            cluster_best = {
                k: min(
                    members,
                    key=lambda o: (
                        o.steps_used,
                        len(o.generated_cypher or ""),
                        o.traj_idx,
                    ),
                )
                for k, members in clusters.items()
            }
            winning_key = min(
                clusters.keys(),
                key=lambda k: (
                    -vote_counts[k],
                    cluster_best[k].steps_used,
                    len(cluster_best[k].generated_cypher or ""),
                    cluster_best[k].traj_idx,
                ),
            )
            winner = cluster_best[winning_key]

        return BaselineRunResult(
            baseline_name=self.baseline_name,
            query_id=request.query_id,
            db_snapshot_id=self.db_snapshot_id,
            output_mode=request.output_mode,
            completion_status=winner.completion_status,
            ranked_candidates=winner.ranked_candidates,
            exact_rows=winner.exact_rows,
            generated_cypher=winner.generated_cypher,
            witness_artifact=None,
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            thinking_tokens=total_thinking,
            embedding_tokens=0,
            db_calls=total_db_calls,
            steps_used=total_steps,
            n_trajectories=eff_n,
            llm_latency_ms=total_llm_ms,
            db_latency_ms=total_db_ms,
            metadata={
                "winning_trajectory_idx": winner.traj_idx,
                "valid_trajectories": len(valid),
                "filtered_error_trajectories": filtered_errors,
                "cluster_vote_counts": vote_counts,
                "sandbox_violations": all_violations,
                "diagnostics": [d for o in outcomes for d in o.diagnostics],
            },
        )
