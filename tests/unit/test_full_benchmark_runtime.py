"""Full-benchmark runtime: published-protocol baselines, resumable sweeps, concurrent workers."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture
from witness_rag.baselines.common import BaselineRunResult
from witness_rag.baselines.cypherbench_zeroshot import (
    CypherBenchZeroShotBaseline,
    clean_official_reply,
    official_schema_string,
)
from witness_rag.baselines.hybrid_rag import HybridRAGBaseline
from witness_rag.baselines.stark_llm_reranker import (
    StarkLLMRerankerBaseline,
    find_floating_number,
)
from witness_rag.contracts.clauses import OutputMode, QueryRequest
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import DeterministicMockLLMAdapter, LLMResponse, TokenAccounting
from witness_rag.runtime.live_runner import QueryOutcome

_SCHEMA = {
    "name": "nba",
    "entities": [
        {"label": "Team", "description": "a team", "properties": {"z_year": "int", "city": "str"}},
        {"label": "Player", "description": None, "properties": {"height_cm": "float"}},
    ],
    "relations": [
        {"label": "playsFor", "subj_label": "Player", "obj_label": "Team", "properties": {}},
        {"label": "coaches", "subj_label": "Player", "obj_label": "Team",
         "properties": {"start": "date"}},
    ],
}


def _request(query: str, mode: OutputMode = OutputMode.EXACT_TABLE) -> QueryRequest:
    return QueryRequest(query_id="q1", query=query, output_mode=mode)


# ---------------------------------------------------------------------------
# CypherBench zero-shot (official protocol)
# ---------------------------------------------------------------------------


def test_official_schema_string_matches_the_cypherbench_reference_algorithm() -> None:
    out = json.loads(official_schema_string(_SCHEMA))
    assert [e["label"] for e in out["entities"]] == ["Player", "Team"]
    assert out["entities"][1] == {
        "label": "Team",
        "properties": {"city": "str", "name": "str", "z_year": "int"},
    }
    assert [r["label"] for r in out["relations"]] == ["coaches", "playsFor"]
    assert "description" not in official_schema_string(_SCHEMA)
    assert official_schema_string(_SCHEMA).startswith('{\n  "name": "nba",')


def test_official_reply_cleaning_strips_fences_like_the_reference_chain() -> None:
    assert clean_official_reply("```cypher\nMATCH (n) RETURN n.name\n```") == (
        "MATCH (n) RETURN n.name"
    )
    assert clean_official_reply("MATCH (n) RETURN n\n```\nexplanation") == "MATCH (n) RETURN n"


class _RowsClient:
    def __init__(self, rows: list[dict[str, Any]] | Exception) -> None:
        self.rows = rows
        self.seen: list[str] = []

    def execute_read_safe(self, cypher: str, params: Mapping[str, Any] | None = None) -> Any:
        self.seen.append(cypher)
        if isinstance(self.rows, Exception):
            raise self.rows

        class _Res:
            rows = self.rows
            elapsed_ms = 1.0

        return _Res()


def _zeroshot(tmp_path: Path, reply: str, client: _RowsClient, **kw: Any) -> Any:
    schema_path = tmp_path / "nba_schema.json"
    schema_path.write_text(json.dumps(_SCHEMA))
    llm = DeterministicMockLLMAdapter(script=[reply], model_id="mock")
    base = CypherBenchZeroShotBaseline(
        llm_adapter=llm, client=client,  # type: ignore[arg-type]
        db_snapshot_id="snap", schema_json_path=schema_path, **kw,
    )
    return base.run(_request("Which teams?")), llm


def test_zeroshot_sends_the_official_prompt_once_and_returns_rows(tmp_path: Path) -> None:
    client = _RowsClient([{"name": "Lakers"}])
    res, llm = _zeroshot(tmp_path, "MATCH (t:Team) RETURN t.name AS name", client)
    assert res.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert res.exact_rows == ({"name": "Lakers"},)
    (call,) = llm.calls
    prompt = call["messages"][-1]["content"]
    assert prompt.startswith("Translate the question to Cypher query")
    assert prompt.endswith("Question: Which teams?\nCypher: ")
    assert client.seen == ["MATCH (t:Team) RETURN t.name AS name"]


def test_zeroshot_can_run_under_the_limits_of_the_paper(tmp_path: Path) -> None:
    """120 s and no plan rules: the baseline must not lose points to limits it was not made for."""
    class Official(_RowsClient):
        def execute_unrestricted(self, cypher: str, *, timeout_s: float) -> Any:
            assert timeout_s == 120.0
            return _RowsClient.execute_read_safe(self, cypher)

        def execute_read_safe(self, cypher: str, params: Any = None) -> Any:
            raise AssertionError("the sandbox was used")

    client = Official([{"name": "Lakers"}])
    res, _ = _zeroshot(tmp_path, "MATCH (t) RETURN t.name", client, official_limits=True)
    assert res.exact_rows == ({"name": "Lakers"},) and client.seen == ["MATCH (t) RETURN t.name"]
    assert res.generated_cypher == "MATCH (t) RETURN t.name"


def test_zeroshot_execution_error_scores_as_failed_not_crash(tmp_path: Path) -> None:
    res, _ = _zeroshot(tmp_path, "MATCH (", _RowsClient(RuntimeError("syntax")))
    assert res.completion_status == CompletionStatus.EMPTY_FAILED
    assert res.exact_rows == () and "syntax" in res.metadata["error"]


# ---------------------------------------------------------------------------
# Retrieval channels and the STaRK LLM reranker
# ---------------------------------------------------------------------------


def _diamond() -> InMemoryMicroGraphClient:
    fx = build_diamond_symmetric_fixture()
    return InMemoryMicroGraphClient(fx.graph, fx.manifest)


def test_retriever_channels_select_bm25_only_and_reject_unknown() -> None:
    client = _diamond()
    bm25 = HybridRAGBaseline(client=client, schema_registry=client.registry,
                             db_snapshot_id="s", compiler=client.compiler,
                             channels=("bm25_identity",))
    res = bm25.run(_request("Alice", OutputMode.RANKED_ENTITIES))
    assert res.ranked_candidates[0] == "a1"
    assert res.metadata["channels_used"] == ["bm25_identity"]
    with pytest.raises(ValueError):
        HybridRAGBaseline(client=client, schema_registry=client.registry, db_snapshot_id="s",
                          channels=("bm25_everything",))


def test_neighbor_summary_groups_relations_by_type_and_direction() -> None:
    client = _diamond()
    rows = client.execute_compiled(
        client.compiler.compile_neighbor_summary(client.element_id_for("a1"))
    ).rows
    assert rows and all({"rel_type", "outgoing", "nbr_names", "nbr_total"} <= set(r) for r in rows)
    assert all(r["outgoing"] for r in rows if r["rel_type"] == "LEADS")


def test_official_float_parser() -> None:
    assert find_floating_number("The score is 0.85") == [0.85]
    assert find_floating_number("1.0") == [1.0]
    assert find_floating_number("high") == []


class _StubVss:
    def __init__(self, client: InMemoryMicroGraphClient, ranked: Sequence[str]) -> None:
        self.ranked = tuple(ranked)
        self.client = client

        class _Store:
            def lookup_element(_s, did: str) -> tuple[str, tuple[str, ...]] | None:
                return (client.element_id_for(did), ())

        self.vector_store = _Store()

    def run(self, request: QueryRequest, *, top_k: int | None = None) -> BaselineRunResult:
        return BaselineRunResult(
            baseline_name="vss", query_id=request.query_id, db_snapshot_id="s",
            output_mode=request.output_mode, completion_status=CompletionStatus.VERIFIED_COMPLETE,
            ranked_candidates=self.ranked[: top_k or len(self.ranked)],
        )


def _score_by_name(scores: Mapping[str, str]) -> Any:
    def _turn(_idx: int, messages: Sequence[Mapping[str, Any]], _tools: Any) -> LLMResponse:
        prompt = str(messages[-1]["content"])
        reply = next((v for k, v in scores.items() if f"- name: {k}\n" in prompt), "0.0")
        return LLMResponse(content=reply, model_id="mock",
                           usage=TokenAccounting(prompt_tokens=50, completion_tokens=2))

    return _turn


def _reranker(scores: Mapping[str, str], ranked: Sequence[str]) -> Any:
    client = _diamond()
    llm = DeterministicMockLLMAdapter(script=[_score_by_name(scores)], model_id="mock")
    rr = StarkLLMRerankerBaseline(
        vss=_StubVss(client, ranked), llm_adapter=llm, client=client,  # type: ignore[arg-type]
        compiler=client.compiler, db_snapshot_id="s", top_k=3,
    )
    return rr.run(_request("Which project won an award?", OutputMode.RANKED_ENTITIES)), llm


def test_reranker_orders_vss_top_k_by_llm_score_with_official_prompt() -> None:
    res, llm = _reranker({"Alice": "0.1", "NoiseOne": "0.2", "TargetPrize": "0.9"},
                         ["a1", "n1", "t1", "n2"])
    names = {"a1", "n1", "t1"}
    assert set(res.ranked_candidates) == names and res.ranked_candidates[0] == "t1"
    prompt = llm.calls[0]["messages"][-1]["content"]
    assert "assigns a score from 0.0 to 1.0" in prompt and "- relations:" in prompt
    assert len(llm.calls) == 3  # one pointwise score per VSS candidate


def test_reranker_falls_back_to_vss_order_on_unparsable_reply() -> None:
    res, _ = _reranker({"Alice": "0.1", "NoiseOne": "no idea", "TargetPrize": "0.9"},
                       ["a1", "n1", "t1"])
    assert res.ranked_candidates == ("a1", "n1", "t1") and res.metadata["vss_fallback"]


# ---------------------------------------------------------------------------
# Resumable, concurrent sweeps
# ---------------------------------------------------------------------------


def _outcome(qid: str, status: str = "VERIFIED_COMPLETE", method: str = "bm25") -> QueryOutcome:
    return QueryOutcome(query_id=qid, split="s", benchmark="stark", status=status,
                        scores={"hit@1": 1.0}, method=method)


def test_resume_keeps_finished_queries_and_drops_crashed_ones(tmp_path: Path) -> None:
    from witness_rag.runtime.experiment import _prepare_outcomes, read_outcomes

    path = tmp_path / "outcomes.jsonl"
    rows = [_outcome("1"), _outcome("2", "RUNTIME_ERROR"), _outcome("3", "EMPTY_VERIFIED")]
    path.write_text("".join(json.dumps(o.to_record()) + "\n" for o in rows))
    done = _prepare_outcomes(path, resume=True)
    assert done == {("s", "bm25", "1"), ("s", "bm25", "3")}
    assert [o.query_id for o in read_outcomes(path)] == ["1", "3"]
    assert _prepare_outcomes(path, resume=False) == set() and not path.exists()


def test_resume_of_one_split_keeps_the_crashes_of_the_others(tmp_path: Path) -> None:
    """Runs that do one split per process must not lose crashed rows silently."""
    from witness_rag.runtime.experiment import _prepare_outcomes, read_outcomes

    path = tmp_path / "outcomes.jsonl"
    path.write_text(json.dumps(_outcome("1", "RUNTIME_ERROR").to_record()) + "\n")
    assert _prepare_outcomes(path, resume=True, rerun=lambda o: o.split == "other") == set()
    assert [o.query_id for o in read_outcomes(path)] == ["1"]
    assert _prepare_outcomes(path, resume=True, rerun=lambda o: o.split == "s") == set()
    assert read_outcomes(path) == []


def test_parallel_runner_covers_every_query_once_across_workers() -> None:
    from witness_rag.runtime.experiment import _run_parallel
    from witness_rag.runtime.query_sets import EvalQuery

    queries = [EvalQuery(query_id=str(i), benchmark="stark",
                         request=_request(str(i), OutputMode.RANKED_ENTITIES)) for i in range(7)]
    threads: set[int] = set()

    def _chunk(chunk: list[EvalQuery]) -> list[QueryOutcome]:
        threads.add(threading.get_ident())
        time.sleep(0.05)
        return [_outcome(q.query_id) for q in chunk]

    out = _run_parallel(queries, 2, _chunk)
    assert sorted(o.query_id for o in out) == [str(i) for i in range(7)]
    assert len(threads) == 2


def test_serialized_proxy_never_runs_two_calls_at_once() -> None:
    from witness_rag.runtime.experiment import _Serialized

    class _Counter:
        active = 0
        peak = 0
        size = 3

        def work(self) -> None:
            self.active += 1
            self.peak = max(self.peak, self.active)
            time.sleep(0.01)
            self.active -= 1

    target = _Counter()
    proxy = _Serialized(target, threading.RLock())
    ts = [threading.Thread(target=proxy.work) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert target.peak == 1 and proxy.size == 3


def test_split_without_num_queries_means_the_whole_split(tmp_path: Path) -> None:
    from witness_rag.runtime.experiment import PhaseASplit, _load_queries

    root = tmp_path / "qa"
    (root / "stark_qa").mkdir(parents=True)
    (root / "split").mkdir()
    (root / "stark_qa" / "stark_qa.csv").write_text(
        "id,query,answer_ids_source\n" + "".join(f'{i},q{i},"[{i}]"\n' for i in range(5))
    )
    (root / "split" / "test.index").write_text("0\n1\n2\n3\n4\n")
    split = PhaseASplit(name="t", benchmark="stark", dataset="prime", split="test",
                        graph_profile="stark_prime", qa_path=str(root), artifacts_dir="x")
    assert len(_load_queries(split, seed=1, limit=None, allow_test_eval=True)) == 5
    assert len(_load_queries(split, seed=1, limit=2, allow_test_eval=True)) == 2
