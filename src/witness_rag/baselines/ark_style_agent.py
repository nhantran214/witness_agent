"""Compute-matched 2-tool ARK-style agent baseline (TEXT_SEARCH + ONE_HOP_NEIGHBORS + FINISH).

Strictly compute-matched to WitnessAgentOrchestrator:
- Identical `max_steps=10`, same static `SchemaSummary`, same `<untrusted_graph_data>` escaping.
- Strictly NO `PATTERN_INTERSECT` and NO `WitnessClose` (`witness_artifact=None`).
- Supports `n in {1, 3}` trajectory voting with concurrency cap (`max_concurrent_trajectories`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from witness_rag.baselines.common import BaselineRunResult
from witness_rag.cache.sqlite_cache import CacheMode
from witness_rag.compiler.ast_compiler import AstCypherCompiler, PropertyFilter
from witness_rag.contracts.clauses import DomainId, EntityRef, OutputMode, QueryRequest
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import LLMAdapter, LLMResponse
from witness_rag.llm.prompts import (
    UNTRUSTED_DATA_SECURITY_INSTRUCTION,
    compute_prompt_prefix_hash,
)
from witness_rag.neo4j.schema_registry import SchemaRepairError, SchemaSymbolRegistry
from witness_rag.operators.executor import GraphQueryClient
from witness_rag.operators.observation import (
    count_tokens,
    sanitize_node_properties,
    truncate_to_token_budget,
    wrap_untrusted_graph_data,
)
from witness_rag.vector.protocol import Embedder, VectorChannel, VectorStore
from witness_rag.voting.consensus import (
    ERROR_TIER_STATUSES,
    canonical_ex_cluster_key,
    run_multi_trajectory,
)

ARK_TOOL_NAMES: tuple[str, ...] = ("TEXT_SEARCH", "ONE_HOP_NEIGHBORS", "FINISH")


def _build_ark_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "TEXT_SEARCH",
                "description": "Search graph nodes by text query (BM25 + optional dense RRF).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query_text": {"type": "string"},
                        "labels": {"type": "array", "items": {"type": "string"}},
                        "k": {"type": "integer", "minimum": 1, "maximum": 50},
                    },
                    "required": ["query_text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ONE_HOP_NEIGHBORS",
                "description": "Expand 1-hop neighbors around a single entity.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "domain_id": {"type": ["string", "integer"]},
                        "element_id": {"type": "string"},
                        "source_label": {"type": "string"},
                        "rel_type": {"type": "string"},
                        "direction": {"type": "string", "enum": ["AUTO", "OUT", "IN", "BOTH"]},
                        "target_label": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "FINISH",
                "description": "Finish exploration and return final ranked_ids or exact rows.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ranked_ids": {
                            "type": "array",
                            "items": {"type": ["string", "integer"]},
                        },
                        "rows": {"type": "array", "items": {"type": "object"}},
                        "rationale": {"type": "string"},
                    },
                },
            },
        },
    ]


def _build_ark_system_prompt(schema_registry: SchemaSymbolRegistry) -> str:
    return "\n".join(
        [
            "You are a 2-tool graph retrieval agent (TEXT_SEARCH, ONE_HOP_NEIGHBORS, FINISH).",
            "RULES:",
            "1. Use ONLY TEXT_SEARCH, ONE_HOP_NEIGHBORS, and FINISH.",
            "2. Do not invent entity IDs not observed in tool outputs.",
            "3. Call FINISH once you have gathered enough evidence to answer the question.",
            "",
            UNTRUSTED_DATA_SECURITY_INSTRUCTION,
            "",
            "GRAPH SCHEMA (STATIC SNAPSHOT PROFILE):",
            schema_registry.render_schema_summary(),
        ]
    )


def _extract_display_name(props: Mapping[str, Any], domain_id: DomainId) -> str:
    for key in ("name", "title", "canonical_name", "label", "identity_text"):
        val = props.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:200]
    return str(domain_id)


def _parse_ark_tool_call(resp: LLMResponse) -> tuple[str, dict[str, Any]] | None:
    if resp.tool_calls:
        first = resp.tool_calls[0]
        fn = first.get("function")
        if isinstance(fn, Mapping):
            name = str(fn.get("name") or "").strip()
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, Mapping):
                return name, dict(raw_args)
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args) if raw_args.strip() else {}
                    if isinstance(parsed, Mapping):
                        return name, dict(parsed)
                except (json.JSONDecodeError, TypeError, ValueError):
                    return None
    text = resp.content.strip()
    if text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, Mapping):
                name = str(parsed.get("tool") or parsed.get("name") or "").strip()
                args = parsed.get("arguments", {})
                if name and isinstance(args, Mapping):
                    return name, dict(args)
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return None


@dataclass(frozen=True)
class _ArkTrajectoryOutcome:
    traj_idx: int
    completion_status: CompletionStatus
    ranked_candidates: tuple[DomainId, ...]
    exact_rows: tuple[dict[str, Any], ...]
    prompt_tokens: int
    completion_tokens: int
    thinking_tokens: int
    embedding_tokens: int
    db_calls: int
    steps_used: int
    llm_latency_ms: float
    db_latency_ms: float
    observations: tuple[str, ...]


class ArkStyleAgentBaseline:
    """Compute-matched 2-tool agent (TEXT_SEARCH + ONE_HOP_NEIGHBORS + FINISH, no WitnessClose)."""

    def __init__(
        self,
        *,
        llm_adapter: LLMAdapter,
        client: GraphQueryClient,
        schema_registry: SchemaSymbolRegistry,
        db_snapshot_id: str,
        vector_store: VectorStore | None = None,
        embedder: Embedder | None = None,
        compiler: AstCypherCompiler | None = None,
        max_steps: int = 10,
        obs_token_cap: int = 2000,
        max_concurrent_trajectories: int = 1,
        k_rrf: float = 60.0,
        cache_mode: CacheMode = "read_write",
        baseline_name: str = "ark_style_agent",
    ) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.llm_adapter = llm_adapter
        self.client = client
        self.schema_registry = schema_registry
        self.db_snapshot_id = db_snapshot_id
        self.vector_store = vector_store
        self.embedder = embedder
        self.compiler = compiler or AstCypherCompiler(schema_registry)
        self.max_steps = max_steps
        self.obs_token_cap = obs_token_cap
        self.max_concurrent_trajectories = max(1, max_concurrent_trajectories)
        self.k_rrf = k_rrf
        self.cache_mode: CacheMode = cache_mode
        self.baseline_name = baseline_name

    def _exec_text_search(
        self,
        args: Mapping[str, Any],
        did_to_meta: dict[DomainId, tuple[str, tuple[str, ...]]],
    ) -> tuple[str, int, float, int, list[DomainId]]:
        query_text = str(args.get("query_text") or "").strip()
        if not query_text:
            return "[ERROR] TEXT_SEARCH requires non-empty `query_text`.", 0, 0.0, 0, []

        raw_labels = args.get("labels")
        norm_labels: tuple[str, ...] | None = None
        if isinstance(raw_labels, Sequence) and not isinstance(raw_labels, str):
            norm_labels = tuple(
                self.schema_registry.resolve_label(str(lbl)) for lbl in raw_labels
            )
        k = max(1, min(50, int(args.get("k", 15))))

        db_calls = 0
        db_ms = 0.0
        emb_tokens = 0

        ranks: dict[str, dict[str, int]] = {}
        meta_by_key: dict[str, dict[str, Any]] = {}

        for ch_name, ch_lit in (("bm25_identity", "identity"), ("bm25_context", "context")):
            ch_typed: Literal["identity", "context"] = (
                "identity" if ch_lit == "identity" else "context"
            )
            compiled = self.compiler.compile_fulltext_search(
                query_text,
                channel=ch_typed,
                labels=norm_labels,
                limit=k * 2,
            )
            qres = self.client.execute_compiled(compiled)
            db_calls += 1
            db_ms += qres.elapsed_ms
            for rank_i, row in enumerate(qres.rows, start=1):
                eid = str(row["element_id"])
                did: DomainId = row["domain_id"]
                lbls = tuple(str(x) for x in row.get("labels", ()))
                meta_by_key.setdefault(eid, {"element_id": eid, "domain_id": did, "labels": lbls})
                ranks.setdefault(eid, {})[ch_name] = rank_i

        if self.vector_store is not None and self.embedder is not None:
            emb_tokens = count_tokens(query_text)
            qvec = self.embedder.encode([query_text], is_query=True)[0]
            allowed_lbls = set(norm_labels) if norm_labels else None
            for ch_name, vch in (
                ("dense_identity", VectorChannel.IDENTITY),
                ("dense_context", VectorChannel.CONTEXT),
            ):
                hits = self.vector_store.search(
                    qvec,
                    channel=vch,
                    top_k=k * 2,
                    allowed_labels=allowed_lbls,
                )
                for rank_i, hit in enumerate(hits, start=1):
                    hit_eid = hit.element_id
                    if hit_eid is None:
                        looked = self.vector_store.lookup_element(hit.domain_id)
                        if looked is not None and looked[0]:
                            hit_eid = looked[0]
                    if hit_eid is None:
                        continue
                    meta_by_key.setdefault(
                        hit_eid,
                        {
                            "element_id": hit_eid,
                            "domain_id": hit.domain_id,
                            "labels": hit.labels,
                        },
                    )
                    ranks.setdefault(hit_eid, {})[ch_name] = rank_i

        scored = sorted(
            (
                (
                    sum(1.0 / (self.k_rrf + float(r)) for r in ranks[eid].values()),
                    eid,
                )
                for eid in meta_by_key
            ),
            key=lambda pair: (-pair[0], str(meta_by_key[pair[1]]["domain_id"])),
        )[:k]

        top_eids = [eid for _, eid in scored]
        hyd_map: dict[str, dict[str, Any]] = {}
        if top_eids:
            hres = self.client.hydrate_nodes_by_element_ids(top_eids)
            db_calls += 1
            db_ms += hres.elapsed_ms
            for row in hres.rows:
                hyd_map[str(row["element_id"])] = dict(row)

        lines: list[str] = [f"[TEXT_SEARCH count={len(scored)}]"]
        found_dids: list[DomainId] = []
        for idx, (score_v, eid) in enumerate(scored, start=1):
            m = meta_by_key[eid]
            did = m["domain_id"]
            item_lbls: tuple[str, ...] = m["labels"]
            did_to_meta[did] = (eid, item_lbls)
            found_dids.append(did)

            hyd = hyd_map.get(eid)
            raw_props = (
                dict(hyd["props"])
                if hyd is not None and isinstance(hyd.get("props"), Mapping)
                else {}
            )
            clean_props = sanitize_node_properties(raw_props, max_list_len=64, max_str_len=300)
            disp = _extract_display_name(clean_props, did)
            props_str = json.dumps(clean_props, ensure_ascii=False, sort_keys=True, default=str)
            lines.append(
                f"{idx}. id={did} eid={eid} labels={list(item_lbls)} score={score_v:.4f} "
                f"name={wrap_untrusted_graph_data(disp)} "
                f"props={wrap_untrusted_graph_data(props_str)}"
            )

        obs, _ = truncate_to_token_budget("\n".join(lines), self.obs_token_cap)
        return obs, db_calls, db_ms, emb_tokens, found_dids

    def _exec_one_hop_neighbors(
        self,
        args: Mapping[str, Any],
        did_to_meta: dict[DomainId, tuple[str, tuple[str, ...]]],
    ) -> tuple[str, int, float, list[DomainId]]:
        raw_did = args.get("domain_id")
        raw_eid = str(args.get("element_id") or "").strip() or None
        raw_src_lbl = str(args.get("source_label") or "").strip() or None
        raw_rel = str(args.get("rel_type") or "").strip() or None
        raw_tgt_lbl = str(args.get("target_label") or "").strip() or None
        raw_dir = str(args.get("direction") or "AUTO").upper()
        direction: Literal["AUTO", "OUT", "IN", "BOTH"] = (
            "OUT"
            if raw_dir == "OUT"
            else ("IN" if raw_dir == "IN" else ("BOTH" if raw_dir == "BOTH" else "AUTO"))
        )
        limit = max(1, min(50, int(args.get("limit", 25))))

        db_calls = 0
        db_ms = 0.0

        source_ref: EntityRef | None = None
        source_eids: tuple[str, ...] = ()
        eff_src_lbl = (
            self.schema_registry.resolve_label(raw_src_lbl) if raw_src_lbl else None
        )

        if raw_eid:
            source_eids = (raw_eid,)
        elif raw_did is not None:
            if raw_did in did_to_meta:
                cached_eid, cached_lbls = did_to_meta[raw_did]
                source_eids = (cached_eid,)
                if eff_src_lbl is None and cached_lbls:
                    eff_src_lbl = cached_lbls[0]
            elif eff_src_lbl is not None:
                source_ref = EntityRef(label=eff_src_lbl, domain_id=raw_did)
            elif self.vector_store is not None:
                looked = self.vector_store.lookup_element(raw_did)
                if looked is not None and looked[0]:
                    source_eids = (looked[0],)
                    if looked[1]:
                        eff_src_lbl = looked[1][0]
            else:
                # Probe across labels to locate domain_id safely.
                for lbl in self.schema_registry.labels:
                    compiled_find = self.compiler.compile_exact_prop_search(
                        lbl,
                        (
                            PropertyFilter(
                                prop=self.schema_registry.domain_id_property,
                                op="=",
                                value=raw_did,
                            ),
                        ),
                        limit=1,
                    )
                    fres = self.client.execute_compiled(compiled_find)
                    db_calls += 1
                    db_ms += fres.elapsed_ms
                    if fres.rows:
                        found_eid = str(fres.rows[0]["element_id"])
                        source_eids = (found_eid,)
                        eff_src_lbl = lbl
                        did_to_meta[raw_did] = (found_eid, (lbl,))
                        break

        if source_ref is None and not source_eids:
            return (
                "[ERROR] ONE_HOP_NEIGHBORS could not resolve source entity. "
                "Provide `element_id` or a previously observed `domain_id`.",
                db_calls,
                db_ms,
                [],
            )

        rels_to_expand: tuple[str, ...]
        if raw_rel:
            rels_to_expand = (self.schema_registry.resolve_rel(raw_rel),)
        else:
            candidate_rels: list[str] = []
            for rp in self.schema_registry.profile.relation_profiles:
                matches_src = (
                    eff_src_lbl is None
                    or rp.src_label == eff_src_lbl
                    or rp.dst_label == eff_src_lbl
                )
                if matches_src and rp.rel_type not in candidate_rels:
                    candidate_rels.append(rp.rel_type)
            rels_to_expand = tuple(candidate_rels) or self.schema_registry.rel_types

        neighbor_rows: list[tuple[str, dict[str, Any]]] = []
        seen_eids: set[str] = set()
        for rel_t in rels_to_expand:
            if len(neighbor_rows) >= limit:
                break
            compiled = self.compiler.compile_typed_expand(
                rel_type=rel_t,
                source_entity_ref=source_ref,
                source_element_ids=source_eids,
                source_label=eff_src_lbl,
                target_label=raw_tgt_lbl,
                direction=direction,
                max_hops=1,
                limit=limit - len(neighbor_rows),
            )
            qres = self.client.execute_compiled(compiled)
            db_calls += 1
            db_ms += qres.elapsed_ms
            for row in qres.rows:
                neid = str(row["element_id"])
                if neid in seen_eids:
                    continue
                seen_eids.add(neid)
                neighbor_rows.append((rel_t, dict(row)))
                if len(neighbor_rows) >= limit:
                    break

        hyd_map: dict[str, dict[str, Any]] = {}
        if neighbor_rows:
            hres = self.client.hydrate_nodes_by_element_ids(
                [str(r["element_id"]) for _, r in neighbor_rows]
            )
            db_calls += 1
            db_ms += hres.elapsed_ms
            for row in hres.rows:
                hyd_map[str(row["element_id"])] = dict(row)

        lines: list[str] = [f"[ONE_HOP_NEIGHBORS count={len(neighbor_rows)}]"]
        found_dids: list[DomainId] = []
        for idx, (rel_t, row) in enumerate(neighbor_rows, start=1):
            neid = str(row["element_id"])
            ndid: DomainId = row["domain_id"]
            nlbls = tuple(str(x) for x in row.get("labels", ()))
            did_to_meta[ndid] = (neid, nlbls)
            found_dids.append(ndid)

            hyd = hyd_map.get(neid)
            raw_props = (
                dict(hyd["props"])
                if hyd is not None and isinstance(hyd.get("props"), Mapping)
                else {}
            )
            clean_props = sanitize_node_properties(raw_props, max_list_len=64, max_str_len=300)
            disp = _extract_display_name(clean_props, ndid)
            props_str = json.dumps(clean_props, ensure_ascii=False, sort_keys=True, default=str)
            lines.append(
                f"{idx}. rel={rel_t} id={ndid} eid={neid} labels={list(nlbls)} "
                f"name={wrap_untrusted_graph_data(disp)} "
                f"props={wrap_untrusted_graph_data(props_str)}"
            )

        obs, _ = truncate_to_token_budget("\n".join(lines), self.obs_token_cap)
        return obs, db_calls, db_ms, found_dids

    def _run_single_trajectory(
        self,
        request: QueryRequest,
        *,
        trajectory_idx: int,
        seed: int,
        system_prompt: str,
        prefix_hash: str,
        tool_schemas: list[dict[str, Any]],
    ) -> _ArkTrajectoryOutcome:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Query ID: {request.query_id}\n"
                    f"Output Mode: {request.output_mode.value}\n"
                    f"Question: {request.query}\n"
                    "Use TEXT_SEARCH and ONE_HOP_NEIGHBORS to explore, then call FINISH."
                ),
            },
        ]

        did_to_meta: dict[DomainId, tuple[str, tuple[str, ...]]] = {}
        observed_order: list[DomainId] = []
        observations: list[str] = []

        prompt_tokens = 0
        completion_tokens = 0
        thinking_tokens = 0
        embedding_tokens = 0
        db_calls = 0
        steps_used = 0
        llm_latency_ms = 0.0
        db_latency_ms = 0.0
        parse_errors = 0

        t0 = time.perf_counter()
        del t0

        for _step in range(self.max_steps):
            steps_used += 1
            resp = self.llm_adapter.generate(
                messages,
                tools=tool_schemas,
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

            parsed = _parse_ark_tool_call(resp)
            if parsed is None:
                parse_errors += 1
                messages.append({"role": "assistant", "content": resp.content})
                obs = (
                    "[PARSE_ERROR] Call one of TEXT_SEARCH, ONE_HOP_NEIGHBORS, or FINISH "
                    "with valid JSON arguments."
                )
                observations.append(obs)
                messages.append({"role": "user", "content": obs})
                continue

            tool_name, tool_args = parsed
            if resp.tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.content,
                        "tool_calls": list(resp.tool_calls),
                    }
                )
            else:
                messages.append({"role": "assistant", "content": resp.content})

            if tool_name == "FINISH":
                raw_ranked = tool_args.get("ranked_ids")
                ranked_ids: list[DomainId] = []
                if isinstance(raw_ranked, list):
                    for item in raw_ranked:
                        if isinstance(item, int) and not isinstance(item, bool):
                            if item not in ranked_ids:
                                ranked_ids.append(item)
                        elif isinstance(item, str) and item.strip():
                            s = item.strip()
                            if s not in ranked_ids:
                                ranked_ids.append(s)

                raw_rows = tool_args.get("rows")
                exact_rows: tuple[dict[str, Any], ...] = ()
                if isinstance(raw_rows, list) and all(isinstance(r, Mapping) for r in raw_rows):
                    exact_rows = tuple(dict(r) for r in raw_rows)

                has_answer = bool(ranked_ids) or bool(exact_rows)
                status = (
                    CompletionStatus.VERIFIED_COMPLETE
                    if has_answer
                    else CompletionStatus.EMPTY_VERIFIED
                )
                return _ArkTrajectoryOutcome(
                    traj_idx=trajectory_idx,
                    completion_status=status,
                    ranked_candidates=tuple(ranked_ids),
                    exact_rows=exact_rows,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    thinking_tokens=thinking_tokens,
                    embedding_tokens=embedding_tokens,
                    db_calls=db_calls,
                    steps_used=steps_used,
                    llm_latency_ms=round(llm_latency_ms, 3),
                    db_latency_ms=round(db_latency_ms, 3),
                    observations=tuple(observations),
                )

            if tool_name == "TEXT_SEARCH":
                try:
                    obs, c_db, t_db, t_emb, found = self._exec_text_search(tool_args, did_to_meta)
                    db_calls += c_db
                    db_latency_ms += t_db
                    embedding_tokens += t_emb
                    for did in found:
                        if did not in observed_order:
                            observed_order.append(did)
                except SchemaRepairError as exc:
                    obs = f"[SCHEMA_ERROR] {exc}"
                observations.append(obs)
                messages.append({"role": "user", "content": obs})
                continue

            if tool_name == "ONE_HOP_NEIGHBORS":
                try:
                    obs, c_db, t_db, found = self._exec_one_hop_neighbors(tool_args, did_to_meta)
                    db_calls += c_db
                    db_latency_ms += t_db
                    for did in found:
                        if did not in observed_order:
                            observed_order.append(did)
                except SchemaRepairError as exc:
                    obs = f"[SCHEMA_ERROR] {exc}"
                observations.append(obs)
                messages.append({"role": "user", "content": obs})
                continue

            obs = (
                f"[ERROR] Unsupported tool '{tool_name}'. "
                f"Allowed tools: {list(ARK_TOOL_NAMES)}."
            )
            observations.append(obs)
            messages.append({"role": "user", "content": obs})

        # Max steps reached without FINISH -> fallback to observed candidates if any.
        if parse_errors == steps_used:
            fail_status = CompletionStatus.LLM_PARSE_FAILURE
        elif observed_order:
            fail_status = CompletionStatus.PARTIAL_BUDGET_EXHAUSTED
        else:
            fail_status = CompletionStatus.EMPTY_FAILED

        return _ArkTrajectoryOutcome(
            traj_idx=trajectory_idx,
            completion_status=fail_status,
            ranked_candidates=tuple(observed_order),
            exact_rows=(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=thinking_tokens,
            embedding_tokens=embedding_tokens,
            db_calls=db_calls,
            steps_used=steps_used,
            llm_latency_ms=round(llm_latency_ms, 3),
            db_latency_ms=round(db_latency_ms, 3),
            observations=tuple(observations),
        )

    def run(
        self,
        request: QueryRequest,
        *,
        n_trajectories: int | None = None,
        seed: int = 42,
    ) -> BaselineRunResult:
        """Run n in {1, 3} 2-tool agent trajectories with consensus voting (no WitnessClose)."""
        eff_n = n_trajectories if n_trajectories is not None else request.n_trajectories
        if eff_n < 1:
            raise ValueError(f"n_trajectories must be >= 1, got {eff_n}")

        system_prompt = _build_ark_system_prompt(self.schema_registry)
        prefix_hash = compute_prompt_prefix_hash(system_prompt, ARK_TOOL_NAMES)
        tool_schemas = _build_ark_tool_schemas()

        outcomes = run_multi_trajectory(
            lambda idx: self._run_single_trajectory(
                request,
                trajectory_idx=idx,
                seed=seed,
                system_prompt=system_prompt,
                prefix_hash=prefix_hash,
                tool_schemas=tool_schemas,
            ),
            eff_n,
            max_concurrent_trajectories=self.max_concurrent_trajectories,
        )

        total_prompt = sum(o.prompt_tokens for o in outcomes)
        total_completion = sum(o.completion_tokens for o in outcomes)
        total_thinking = sum(o.thinking_tokens for o in outcomes)
        total_embedding = sum(o.embedding_tokens for o in outcomes)
        total_db_calls = sum(o.db_calls for o in outcomes)
        total_steps = sum(o.steps_used for o in outcomes)
        total_llm_ms = round(sum(o.llm_latency_ms for o in outcomes), 3)
        total_db_ms = round(sum(o.db_latency_ms for o in outcomes), 3)

        valid = [o for o in outcomes if o.completion_status not in ERROR_TIER_STATUSES]
        filtered_errors = len(outcomes) - len(valid)

        vote_counts: dict[str, int] = {}
        if not valid:
            winner = outcomes[0]
            final_ranked = winner.ranked_candidates
            final_rows = winner.exact_rows
            final_status = winner.completion_status
            vote_counts = {"ALL_ERROR_FALLBACK": len(outcomes)}
        elif request.output_mode == OutputMode.EXACT_TABLE:
            clusters: dict[str, list[_ArkTrajectoryOutcome]] = {}
            for out in valid:
                key = canonical_ex_cluster_key(
                    out.exact_rows,
                    is_empty_verified=(
                        out.completion_status == CompletionStatus.EMPTY_VERIFIED
                    ),
                )
                clusters.setdefault(key, []).append(out)
            vote_counts = {k: len(m) for k, m in clusters.items()}
            cluster_best = {
                k: min(m, key=lambda o: (o.steps_used, o.traj_idx))
                for k, m in clusters.items()
            }
            winning_key = min(
                clusters.keys(),
                key=lambda k: (
                    -vote_counts[k],
                    cluster_best[k].steps_used,
                    cluster_best[k].traj_idx,
                ),
            )
            winner = cluster_best[winning_key]
            final_ranked = winner.ranked_candidates
            final_rows = winner.exact_rows
            final_status = winner.completion_status
        else:
            # Regime B: RRF fusion over ranked_candidates across valid trajectories.
            rrf_scores: dict[DomainId, float] = {}
            for out in valid:
                if out.ranked_candidates:
                    top_k = f"TOP1:{out.ranked_candidates[0]}"
                    vote_counts[top_k] = vote_counts.get(top_k, 0) + 1
                else:
                    vote_counts["EMPTY"] = vote_counts.get("EMPTY", 0) + 1
                for rank_i, did in enumerate(out.ranked_candidates, start=1):
                    rrf_scores[did] = rrf_scores.get(did, 0.0) + (
                        1.0 / (self.k_rrf + float(rank_i))
                    )

            final_ranked = tuple(
                sorted(rrf_scores.keys(), key=lambda did: (-rrf_scores[did], str(did)))
            )
            top1 = final_ranked[0] if final_ranked else None
            winner = min(
                valid,
                key=lambda o: (
                    not (top1 is not None and top1 in o.ranked_candidates),
                    o.steps_used,
                    o.traj_idx,
                ),
            )
            final_rows = winner.exact_rows
            final_status = (
                CompletionStatus.VERIFIED_COMPLETE
                if final_ranked
                else CompletionStatus.EMPTY_VERIFIED
            )

        return BaselineRunResult(
            baseline_name=self.baseline_name,
            query_id=request.query_id,
            db_snapshot_id=self.db_snapshot_id,
            output_mode=request.output_mode,
            completion_status=final_status,
            ranked_candidates=final_ranked,
            exact_rows=final_rows,
            generated_cypher=None,
            witness_artifact=None,
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            thinking_tokens=total_thinking,
            embedding_tokens=total_embedding,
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
                "tools": list(ARK_TOOL_NAMES),
                "observations": list(winner.observations),
            },
        )
