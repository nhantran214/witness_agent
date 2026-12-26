"""Port of ARK, the breadth-depth agent of Polonuer et al. (ACL 2026, 2026.acl-long.714).

No code is released, so this follows the paper (Sec. 3, App. A.2) and its published system prompt
(App. A.3, stored verbatim in `prompts/ark_system_prompt.md`):

- `search_in_graph(query, size=20)`: BM25 over the text of every node;
- `search_in_neighborhood(node_index, query, node_type, edge_type)`: the 1-hop neighbours that pass
  the type filters, the best 20 by BM25 against `query`;
- `add_to_answer(answer_nodes)`: appends nodes to an ordered answer list, kept even when the agent
  runs out of steps; `finish(comment)`;
- up to 20 steps per agent, 3 agents, fused by vote count, then by the earliest position.

Choices the paper leaves open: node text = the STaRK documents our BM25 baseline indexes;
neighbours without a `query` come in node order; temperature 0.7, the only value the paper gives
(at temperature 0 the three agents would be copies); when the prompt outgrows the context window,
the oldest tool results are dropped first. Edges carry no arrow: PRIME stores each in both
directions.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from witness_rag.baselines.common import BaselineRunResult
from witness_rag.baselines.stark_protocol import StarkPrimeDocuments, StarkProtocolIndex
from witness_rag.cache.sqlite_cache import CacheMode
from witness_rag.contracts.clauses import DomainId, OutputMode, QueryRequest
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import LLMAdapter, LLMResponse
from witness_rag.operators.observation import count_tokens

PROMPT_PATH = Path(__file__).parent / "prompts" / "ark_system_prompt.md"
ARK_MAX_STEPS = 20
ARK_AGENTS = 3
ARK_TEMPERATURE = 0.7
NEIGHBOURHOOD_K = 20
DEFAULT_SEARCH_SIZE = 20
MAX_SEARCH_SIZE = 50
SNIPPET_CHARS = 240
STORED_SNIPPET_CHARS = 400
_OMITTED = "[older tool result omitted to fit the context window]"


def _tool(
    name: str, description: str, props: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


ARK_TOOLS: list[dict[str, Any]] = [
    _tool(
        "search_in_graph",
        "Broad BM25 search across the entire graph to identify relevant entities.",
        {
            "query": {"type": "string",
                      "description": "Keywords, entity names, or descriptive terms"},
            "size": {"type": "integer", "description": "Number of results (default 20)"},
        },
        ["query"],
    ),
    _tool(
        "search_in_neighborhood",
        "Explore the immediate neighborhood (1 hop) of a node found through a search.",
        {
            "node_index": {"type": "integer", "description": "The node index to explore around"},
            "query": {"type": "string", "description": "Keywords to filter the neighborhood"},
            "node_type": {"type": "string", "description": "Filter by entity type"},
            "edge_type": {"type": "string", "description": "Filter by relation type"},
        },
        ["node_index"],
    ),
    _tool(
        "add_to_answer",
        "Add relevant entities to the answer, with justifications.",
        {
            "answer_nodes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "node_index": {"type": "integer"},
                        "reasoning": {"type": "string"},
                    },
                    "required": ["node_index", "reasoning"],
                },
            }
        },
        ["answer_nodes"],
    ),
    _tool(
        "finish",
        "Finish when all relevant nodes are found or useful exploration paths are exhausted.",
        {"comment": {"type": "string"}},
        [],
    ),
]


@dataclass(frozen=True)
class Neighbour:
    idx: int
    edge_types: tuple[str, ...]
    score: float


def build_ark_graph(docs: StarkPrimeDocuments, out_dir: Path) -> None:
    """Write the adjacency (CSR), node names, node types and text snippets of PRIME."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(docs.candidate_ids)
    order = np.lexsort((docs._et, docs._dst, docs._src))
    src = docs._src[order]
    np.savez(
        out_dir / "adjacency.npz",
        indptr=np.searchsorted(src, np.arange(n + 1)).astype(np.int64),
        dst=docs._dst[order].astype(np.int32),
        et=docs._et[order].astype(np.int16),
        node_types=docs.node_types.astype(np.int16),
    )
    snippets = []
    for i in range(n):
        details = docs.get_doc_info(i, compact=True).partition("details:")[2]
        snippets.append(re.sub(r"\s+", " ", details).strip()[:STORED_SNIPPET_CHARS])
    (out_dir / "nodes.json").write_text(
        json.dumps(
            {
                "names": [str(docs.node_info[i].get("name")) for i in range(n)],
                "snippets": snippets,
                "node_type_dict": {str(k): v for k, v in docs.node_type_dict.items()},
                "edge_type_dict": {str(k): v for k, v in docs.edge_type_dict.items()},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


class ArkGraph:
    """Read-only graph view behind ARK's two retrieval tools; safe to share across threads."""

    def __init__(self, graph_dir: Path, index: StarkProtocolIndex) -> None:
        arrays = np.load(graph_dir / "adjacency.npz")
        self.indptr: NDArray[np.int64] = arrays["indptr"]
        self._dst: NDArray[np.int32] = arrays["dst"]
        self._et: NDArray[np.int16] = arrays["et"]
        self._node_types: NDArray[np.int16] = arrays["node_types"]
        meta = json.loads((graph_dir / "nodes.json").read_text(encoding="utf-8"))
        self._names: list[str] = meta["names"]
        self._snippets: list[str] = meta["snippets"]
        self._nt = {int(k): str(v) for k, v in meta["node_type_dict"].items()}
        self._ett = {int(k): str(v) for k, v in meta["edge_type_dict"].items()}
        self.index = index

    @property
    def node_types(self) -> tuple[str, ...]:
        return tuple(sorted(self._nt.values()))

    @property
    def edge_types(self) -> tuple[str, ...]:
        return tuple(sorted(self._ett.values()))

    def __contains__(self, idx: int) -> bool:
        return 0 <= idx < len(self._names)

    def name(self, idx: int) -> str:
        return self._names[idx]

    def node_type(self, idx: int) -> str:
        return self._nt[int(self._node_types[idx])]

    def snippet(self, idx: int) -> str:
        return self._snippets[idx][:SNIPPET_CHARS]

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        return [(i, s) for i, s in self.index.bm25_top(query, k) if s > 0]

    def neighborhood(
        self,
        idx: int,
        *,
        query: str | None,
        node_type: str | None,
        edge_type: str | None,
        k: int = NEIGHBOURHOOD_K,
    ) -> list[Neighbour]:
        """The k best neighbours that pass the filters (unknown filter values raise ValueError)."""
        lo, hi = int(self.indptr[idx]), int(self.indptr[idx + 1])
        dst, et = self._dst[lo:hi], self._et[lo:hi]
        keep = np.ones(len(dst), dtype=bool)
        if node_type:
            keep &= self._node_types[dst] == _type_id(self._nt, node_type, "node_type")
        if edge_type:
            keep &= et == _type_id(self._ett, edge_type, "edge_type")
        rels: dict[int, set[str]] = {}
        for d, t in zip(dst[keep].tolist(), et[keep].tolist(), strict=True):
            rels.setdefault(d, set()).add(self._ett[t])
        ids = sorted(rels)
        scores = dict.fromkeys(ids, 0.0)
        if query and ids:
            allscores = self._bm25_scores(query)
            scores = {i: float(allscores[i]) for i in ids}
        ids.sort(key=lambda i: (-scores[i], i))
        return [Neighbour(i, tuple(sorted(rels[i])), scores[i]) for i in ids[:k]]

    def _bm25_scores(self, query: str) -> NDArray[np.float32]:
        import bm25s

        tokens = bm25s.tokenize(query, return_ids=False, show_progress=False)[0]
        known = [t for t in tokens if t in self.index.bm25.vocab_dict]
        if not known:
            return np.zeros(len(self._names), dtype=np.float32)
        scores: NDArray[np.float32] = self.index.bm25.get_scores(known)
        return scores


def _type_id(names: Mapping[int, str], wanted: str, what: str) -> int:
    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

    for k, v in names.items():
        if norm(v) == norm(wanted):
            return k
    raise ValueError(f"unknown {what} '{wanted}'; use one of {sorted(names.values())}")


def fuse_by_votes(answers: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Votes first, then the earliest position in any agent's list, then agent order."""
    votes: dict[int, int] = {}
    best: dict[int, tuple[int, int]] = {}
    for a, ids in enumerate(answers):
        for pos, i in enumerate(dict.fromkeys(ids)):
            votes[i] = votes.get(i, 0) + 1
            best[i] = min(best.get(i, (pos, a)), (pos, a))
    return tuple(sorted(votes, key=lambda i: (-votes[i], best[i])))


@dataclass
class _AgentRun:
    answers: list[int] = field(default_factory=list)
    steps: int = 0
    finished: bool = False
    parse_errors: int = 0
    omitted: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_ms: float = 0.0


class ArkAgentBaseline:
    def __init__(
        self,
        llm_adapter: LLMAdapter,
        graph: ArkGraph,
        *,
        db_snapshot_id: str,
        max_steps: int = ARK_MAX_STEPS,
        temperature: float = ARK_TEMPERATURE,
        cache_mode: CacheMode = "read_write",
        token_counter: Callable[[str], int] | None = None,
        max_prompt_tokens: int | None = None,
        baseline_name: str = "ark_agent",
    ) -> None:
        self.llm = llm_adapter
        self.graph = graph
        self.db_snapshot_id = db_snapshot_id
        self.max_steps = max_steps
        self.temperature = temperature
        self.cache_mode: CacheMode = cache_mode
        self.count = token_counter or count_tokens
        self.max_prompt_tokens = max_prompt_tokens
        self.baseline_name = baseline_name
        self.single_call = bool(
            getattr(getattr(llm_adapter, "profile", None), "single_tool_call_per_message", False)
        )
        self.system_prompt = (
            PROMPT_PATH.read_text(encoding="utf-8")
            .replace("{node_types}", ", ".join(graph.node_types))
            .replace("{edge_types}", ", ".join(graph.edge_types))
        )
        self._fixed_tokens = self.count(json.dumps(ARK_TOOLS))

    # -- tools ------------------------------------------------------------------------------

    def _line(self, idx: int, rel: str = "") -> str:
        g = self.graph
        text = g.snippet(idx)
        return f"{idx} | {g.node_type(idx)} | {g.name(idx)}{rel}" + (f" | {text}" if text else "")

    def _exec(self, name: str, args: Mapping[str, Any], run: _AgentRun) -> str:
        g = self.graph
        if name == "search_in_graph":
            query = str(args.get("query") or "").strip()
            if not query:
                return "[ERROR] search_in_graph needs a non-empty query."
            size = min(MAX_SEARCH_SIZE, max(1, _as_int(args.get("size")) or DEFAULT_SEARCH_SIZE))
            hits = g.search(query, size)
            return "\n".join([f"{len(hits)} results (index | type | name | text)",
                              *(self._line(i) for i, _ in hits)])
        if name == "search_in_neighborhood":
            idx = _as_int(args.get("node_index"))
            if idx is None or idx not in g:
                return "[ERROR] search_in_neighborhood needs a valid node_index."
            try:
                nbrs = g.neighborhood(
                    idx, query=str(args.get("query") or "").strip() or None,
                    node_type=str(args.get("node_type") or "").strip() or None,
                    edge_type=str(args.get("edge_type") or "").strip() or None,
                )
            except ValueError as exc:
                return f"[ERROR] {exc}"
            return "\n".join([
                f"{len(nbrs)} neighbors of {idx} ({g.name(idx)}) (index | type | name | text)",
                *(self._line(h.idx, f" <-[{', '.join(h.edge_types)}]-> {idx}") for h in nbrs),
            ])
        if name == "add_to_answer":
            raw = args.get("answer_nodes")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except json.JSONDecodeError:
                    raw = None
            items = raw if isinstance(raw, list) else []
            ids = [_as_int(x.get("node_index") if isinstance(x, Mapping) else x) for x in items]
            good = [i for i in ids if i is not None and i in g]
            run.answers.extend(i for i in dict.fromkeys(good) if i not in run.answers)
            bad = len(ids) - len(good)
            note = f" {bad} item(s) had no valid node_index." if bad or not ids else ""
            return f"The answer now holds {len(run.answers)} nodes.{note}"
        if name == "finish":
            run.finished = True
            return "Finished."
        return f"[ERROR] Unknown tool '{name}'."

    # -- loop -------------------------------------------------------------------------------

    def _fit(self, messages: list[dict[str, Any]], run: _AgentRun) -> None:
        if self.max_prompt_tokens is None:
            return

        def size() -> int:
            return self._fixed_tokens + self.count(
                "\n".join(str(m.get("content") or "") + json.dumps(m.get("tool_calls") or "")
                          for m in messages)
            )

        tool_msgs = [m for m in messages if m["role"] == "tool" and m["content"] != _OMITTED]
        while tool_msgs[:-1] and size() > self.max_prompt_tokens:
            tool_msgs.pop(0)["content"] = _OMITTED
            run.omitted += 1

    def _run_agent(self, request: QueryRequest, agent: int, seed: int) -> _AgentRun:
        run = _AgentRun()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": request.query},
        ]
        while run.steps < self.max_steps and not run.finished:
            run.steps += 1
            self._fit(messages, run)
            resp: LLMResponse = self.llm.generate(
                messages, tools=ARK_TOOLS, temperature=self.temperature,
                seed=seed + agent, trajectory_idx=agent,
                db_snapshot_id=self.db_snapshot_id, cache_mode=self.cache_mode,
            )
            run.prompt_tokens += resp.usage.prompt_tokens
            run.completion_tokens += resp.usage.completion_tokens
            run.llm_ms += resp.usage.llm_latency_ms
            calls = list(resp.tool_calls[:1] if self.single_call else resp.tool_calls)
            if not calls:
                run.parse_errors += 1
                messages += [
                    {"role": "assistant", "content": resp.content},
                    {"role": "user", "content": "Call one of the tools, or finish."},
                ]
                continue
            clean = []
            results = []
            for k, call in enumerate(calls):
                fn = call.get("function") or {}
                name = str(fn.get("name") or "").strip()
                args = _parse_args(fn.get("arguments"))
                cid = str(call.get("id") or f"call_{run.steps}_{k}")
                clean.append({"id": cid, "type": "function",
                              "function": {"name": name, "arguments": json.dumps(args or {})}})
                if args is None:
                    run.parse_errors += 1
                    out = "[ERROR] The tool arguments are not valid JSON."
                else:
                    out = self._exec(name, args, run)
                results.append({"role": "tool", "tool_call_id": cid, "content": out})
            messages += [{"role": "assistant", "content": resp.content or "", "tool_calls": clean},
                         *results]
        return run

    def run(
        self, request: QueryRequest, *, n_agents: int = ARK_AGENTS, seed: int = 42
    ) -> BaselineRunResult:
        if request.output_mode != OutputMode.RANKED_ENTITIES:
            raise ValueError("ARK returns ranked nodes only")
        with ThreadPoolExecutor(max_workers=n_agents) as pool:
            runs = list(pool.map(lambda a: self._run_agent(request, a, seed), range(n_agents)))
        ranked = fuse_by_votes([r.answers for r in runs])
        if ranked:
            status = CompletionStatus.VERIFIED_COMPLETE
        elif all(r.parse_errors == r.steps for r in runs):
            status = CompletionStatus.LLM_PARSE_FAILURE
        else:
            status = CompletionStatus.EMPTY_FAILED
        return BaselineRunResult(
            baseline_name=self.baseline_name,
            query_id=request.query_id,
            db_snapshot_id=self.db_snapshot_id,
            output_mode=request.output_mode,
            completion_status=status,
            ranked_candidates=tuple[DomainId, ...](ranked),
            prompt_tokens=sum(r.prompt_tokens for r in runs),
            completion_tokens=sum(r.completion_tokens for r in runs),
            steps_used=sum(r.steps for r in runs),
            n_trajectories=n_agents,
            llm_latency_ms=round(sum(r.llm_ms for r in runs), 3),
            metadata={
                "agent_answers": [r.answers for r in runs],
                "finished": [r.finished for r in runs],
                "parse_errors": sum(r.parse_errors for r in runs),
                "omitted_results": sum(r.omitted for r in runs),
            },
        )


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        return int(value)
    return None


def _parse_args(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, Mapping):
        return dict(raw)
    try:
        parsed = json.loads(raw) if isinstance(raw, str) and raw.strip() else {}
    except json.JSONDecodeError:
        return None
    return dict(parsed) if isinstance(parsed, Mapping) else None
