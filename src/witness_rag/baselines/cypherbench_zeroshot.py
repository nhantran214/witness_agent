"""CypherBench's official zero-shot Text-to-Cypher baseline, run on our backbone.

Reproduces `cypherbench/baseline/zero_shot_nl2cypher.py` (megagonlabs/cypherbench): the same
prompt, the same schema string (`PropertyGraphSchema.from_json(...).to_sorted().to_str(
exclude_description=True)` with a `name: str` meta property on every entity), one LLM call at
temperature 0, the first line of the reply stripped of ``` fences, executed once. This is the
protocol of the paper's Table 3, so its EX is comparable to the published per-model numbers.

With `official_limits` the query runs as in the paper: 120 s and no plan rules (the database is
still read-only and caps the memory of one query). Without it, execution goes through the same
sandbox and server timeout as every other method here. A failed query scores 0.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from witness_rag.baselines.common import BaselineRunResult
from witness_rag.cache.sqlite_cache import CacheMode
from witness_rag.contracts.clauses import QueryRequest
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import LLMAdapter
from witness_rag.neo4j.client import QueryExecutionResult
from witness_rag.operators.executor import GraphQueryClient

OFFICIAL_TIMEOUT_S = 120.0

NL2CYPHER_PROMPT_DEFAULT = """Translate the question to Cypher query based on the schema of a Neo4j knowledge graph.
- Output the Cypher query in a single line, without any additional output or explanation. Do not wrap the query with any formatting like ```.
- Perform graph pattern matching in the `MATCH` clause if possible.
- Avoid listing the same entity multiple times in the results. However, if multiple distinct entities share the same name, their names should be repeated as separate entries.
- Do not return node objects. Instead, return entity names or properties.

Graph Schema:
{schema}

Question: {question}
Cypher: """  # noqa: E501  (verbatim official prompt)


@runtime_checkable
class SupportsUnrestricted(Protocol):
    def execute_unrestricted(self, cypher: str, *, timeout_s: float) -> QueryExecutionResult: ...


def official_schema_string(schema_json: Mapping[str, Any]) -> str:
    """`PropertyGraphSchema.from_json(data).to_sorted().to_str(exclude_description=True)`."""
    entities = []
    for ent in sorted(schema_json["entities"], key=lambda e: e["label"]):
        props = {"name": "str", **{k: v for k, v in ent["properties"].items() if k != "name"}}
        entities.append({"label": ent["label"], "properties": dict(sorted(props.items()))})
    relations = [
        {
            "label": rel["label"],
            "subj_label": rel["subj_label"],
            "obj_label": rel["obj_label"],
            "properties": dict(sorted(rel.get("properties", {}).items())),
        }
        for rel in sorted(
            schema_json["relations"],
            key=lambda r: (r["label"], r["subj_label"], r["obj_label"]),
        )
    ]
    return json.dumps(
        {"name": schema_json["name"], "entities": entities, "relations": relations}, indent=2
    )


def clean_official_reply(content: str) -> str:
    """The official chain stops at '\\n```' and strips ```cypher / ``` fences."""
    text = (content or "").split("\n```", 1)[0]
    return text.replace("```cypher", "").replace("```", "").strip()


class CypherBenchZeroShotBaseline:
    """One prompt, one query, one execution (CypherBench paper protocol)."""

    def __init__(
        self,
        *,
        llm_adapter: LLMAdapter,
        client: GraphQueryClient,
        db_snapshot_id: str,
        schema_json_path: Path,
        cache_mode: CacheMode = "read_write",
        baseline_name: str = "cypherbench_zeroshot",
        official_limits: bool = False,
    ) -> None:
        self.llm_adapter = llm_adapter
        self.client = client
        self.db_snapshot_id = db_snapshot_id
        self.schema_text = official_schema_string(
            json.loads(schema_json_path.read_text(encoding="utf-8"))
        )
        self.cache_mode: CacheMode = cache_mode
        self.baseline_name = baseline_name
        self.official_limits = official_limits

    def run(self, request: QueryRequest, *, seed: int = 42) -> BaselineRunResult:
        prompt = NL2CYPHER_PROMPT_DEFAULT.format(schema=self.schema_text, question=request.query)
        resp = self.llm_adapter.generate(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            seed=seed,
            db_snapshot_id=self.db_snapshot_id,
            cache_mode=self.cache_mode,
        )
        cypher = clean_official_reply(resp.content)
        rows: tuple[dict[str, Any], ...] = ()
        db_ms = 0.0
        error: str | None = None
        if not cypher:
            status = CompletionStatus.LLM_PARSE_FAILURE
        else:
            try:
                qres = (
                    self.client.execute_unrestricted(cypher, timeout_s=OFFICIAL_TIMEOUT_S)
                    if self.official_limits and isinstance(self.client, SupportsUnrestricted)
                    else self.client.execute_read_safe(cypher)
                )
            except Exception as exc:  # sandbox block, syntax error or timeout: scores 0
                status = CompletionStatus.EMPTY_FAILED
                error = f"{type(exc).__name__}: {exc}"[:300]
            else:
                rows = tuple(dict(r) for r in qres.rows)
                db_ms = qres.elapsed_ms
                status = (
                    CompletionStatus.VERIFIED_COMPLETE if rows else CompletionStatus.EMPTY_VERIFIED
                )
        return BaselineRunResult(
            baseline_name=self.baseline_name,
            query_id=request.query_id,
            db_snapshot_id=self.db_snapshot_id,
            output_mode=request.output_mode,
            completion_status=status,
            exact_rows=rows,
            generated_cypher=cypher or None,
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
            thinking_tokens=resp.usage.thinking_tokens,
            db_calls=1 if cypher else 0,
            steps_used=1,
            llm_latency_ms=resp.usage.llm_latency_ms,
            db_latency_ms=round(db_ms, 3),
            metadata={"error": error} if error else {},
        )
