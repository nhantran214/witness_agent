"""STaRK's official LLM reranker baseline (`stark_qa/models/llm_reranker.py`), on our backbone.

Protocol of the STaRK paper (Table 6, "Claude3/GPT-4 reranker"): take the top-k (k=20)
candidates of a dense retriever (VSS), ask the LLM for a 0.0-1.0 score of each candidate with
the official prompt over the candidate's document (text plus relations, `add_rel=True`), and
rank by `llm_score + 0.1 * (k - idx) / k`. If any reply has no parsable score, the official
code falls back to the VSS ranking; this does the same.

Differences from the official code: the first stage is Qwen3-Embedding instead of ada-002 (over
the STaRK documents when the split sets `stark_protocol_index`, else over our identity and
context channels), and the scored document is the node's name, type, bounded context text and
up to 10 neighbour names per relation, so 20 documents fit the local model's context window.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from witness_rag.baselines.common import BaselineRunResult
from witness_rag.baselines.hybrid_rag import HybridRAGBaseline
from witness_rag.baselines.stark_protocol import StarkProtocolRetriever
from witness_rag.cache.sqlite_cache import CacheMode
from witness_rag.contracts.clauses import DomainId, QueryRequest
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import LLMAdapter
from witness_rag.operators.executor import GraphQueryClient

_FLOAT_RE = re.compile(r"0\.\d+|1\.0")
SIM_WEIGHT = 0.1


def find_floating_number(text: str) -> list[float]:
    """Official parser: numbers like 0.xx or 1.0, at most 1.1."""
    return [round(float(m), 4) for m in _FLOAT_RE.findall(text or "") if float(m) <= 1.1]


def official_rerank_prompt(node_type: str, query: str, doc_info: str) -> str:
    return (
        f"You are a helpful assistant that examines if a {node_type} "
        f"satisfies the requirements in a given query and assigns a score from 0.0 to 1.0. "
        f"If the {node_type} does not satisfy any requirement in the query, the score should "
        f"be 0.0. "
        f"If there is explicit and strong evidence supporting that {node_type} "
        f"satisfies all aspects mentioned by the query, the score should be 1.0. If partial "
        f"or weak "
        f"evidence exists, the score should be between 0.0 and 1.0.\n"
        f'Here is the query:\n"{query}"\n'
        f"Here is the information about the {node_type}:\n" + doc_info + "\n\n"
        f"Please score the {node_type} based on how well it satisfies the query. "
        f"ONLY output the floating point score WITHOUT anything else. "
        f"Output: The numeric score of this {node_type} is: "
    )


def render_doc_info(
    props: dict[str, Any], node_type: str, relations: Sequence[dict[str, Any]]
) -> str:
    name = props.get("name") or props.get("title") or ""
    lines = [f"- name: {name}", f"- type: {node_type}"]
    context = str(props.get("context_text") or "").strip()
    if context:
        lines.append(f"- details: {context}")
    if relations:
        lines.append("- relations:")
        for rel in relations:
            names = ", ".join(str(n) for n in rel.get("nbr_names") or () if n)
            more = int(rel.get("nbr_total") or 0) - len(rel.get("nbr_names") or ())
            arrow = "->" if rel.get("outgoing") else "<-"
            suffix = f" (+{more} more)" if more > 0 else ""
            lines.append(f"  {arrow} {rel.get('rel_type')}: {names}{suffix}")
    return "\n".join(lines)


class StarkLLMRerankerBaseline:
    """VSS top-k, then one pointwise LLM score per candidate."""

    def __init__(
        self,
        *,
        vss: HybridRAGBaseline | StarkProtocolRetriever,
        llm_adapter: LLMAdapter,
        client: GraphQueryClient,
        compiler: Any,
        db_snapshot_id: str,
        top_k: int = 20,
        max_tries: int = 3,
        cache_mode: CacheMode = "read_write",
        baseline_name: str = "vss_llm_reranker",
    ) -> None:
        self.vss = vss
        self.llm_adapter = llm_adapter
        self.client = client
        self.compiler = compiler
        self.db_snapshot_id = db_snapshot_id
        self.top_k = top_k
        self.max_tries = max_tries
        self.cache_mode: CacheMode = cache_mode
        self.baseline_name = baseline_name

    def _documents(self, ids: Sequence[DomainId]) -> tuple[dict[DomainId, tuple[str, str]], int]:
        """domain_id -> (node_type, doc_info) and the number of DB calls."""
        lookup = getattr(self.vss.vector_store, "lookup_element", None)
        eid_of: dict[DomainId, str] = {}
        for did in ids:
            found = lookup(did) if lookup is not None else None
            if found is not None and found[0]:
                eid_of[did] = str(found[0])
        db_calls = 0
        props_by_eid: dict[str, tuple[dict[str, Any], str]] = {}
        if eid_of:
            hres = self.client.hydrate_nodes_by_element_ids(list(eid_of.values()))
            db_calls += 1
            for row in hres.rows:
                labels = row.get("labels") or ()
                props_by_eid[str(row["element_id"])] = (
                    dict(row.get("props") or {}),
                    str(labels[0]) if labels else "entity",
                )
        docs: dict[DomainId, tuple[str, str]] = {}
        for did in ids:
            eid = eid_of.get(did)
            props, node_type = props_by_eid.get(eid or "", ({}, "entity"))
            relations: list[dict[str, Any]] = []
            if eid is not None:
                nres = self.client.execute_compiled(self.compiler.compile_neighbor_summary(eid))
                db_calls += 1
                relations = list(nres.rows)
            docs[did] = (node_type, render_doc_info(props, node_type, relations))
        return docs, db_calls

    def run(self, request: QueryRequest, *, seed: int = 42) -> BaselineRunResult:
        first = self.vss.run(request, top_k=self.top_k)
        cands = list(first.ranked_candidates[: self.top_k])
        docs, db_calls = self._documents(cands)
        prompt_tokens = completion_tokens = 0
        llm_ms = 0.0
        scores: dict[DomainId, float] = {}
        fell_back = False
        for idx, did in enumerate(cands):
            node_type, doc = docs[did]
            prompt = official_rerank_prompt(node_type, request.query, doc)
            parsed: list[float] = []
            for attempt in range(self.max_tries):
                resp = self.llm_adapter.generate(
                    [{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=5,
                    seed=seed,
                    trajectory_idx=attempt,
                    db_snapshot_id=self.db_snapshot_id,
                    cache_mode=self.cache_mode,
                )
                prompt_tokens += resp.usage.prompt_tokens
                completion_tokens += resp.usage.completion_tokens
                llm_ms += resp.usage.llm_latency_ms
                parsed = find_floating_number(resp.content)
                if len(parsed) == 1:
                    break
            if len(parsed) != 1:
                fell_back = True
                break
            scores[did] = parsed[0] + SIM_WEIGHT * (len(cands) - idx) / len(cands)
        if fell_back or not cands:
            ranked = cands
        else:
            ranked = sorted(cands, key=lambda d: (-scores[d], cands.index(d)))
        return BaselineRunResult(
            baseline_name=self.baseline_name,
            query_id=request.query_id,
            db_snapshot_id=self.db_snapshot_id,
            output_mode=request.output_mode,
            completion_status=(
                CompletionStatus.VERIFIED_COMPLETE if ranked else CompletionStatus.EMPTY_VERIFIED
            ),
            ranked_candidates=tuple(ranked),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            db_calls=first.db_calls + db_calls,
            steps_used=len(cands),
            llm_latency_ms=round(llm_ms, 3),
            db_latency_ms=first.db_latency_ms,
            metadata={"vss_fallback": fell_back},
        )
