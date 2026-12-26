"""Unit tests for the live Phase-A runtime: vLLM server lifecycle, query sets, scoring."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tests.fixtures.budgets import legacy_budget
from witness_rag.contracts.clauses import OutputMode
from witness_rag.llm.adapter import load_models_config
from witness_rag.runtime.query_sets import (
    HeldOutSplitError,
    load_cypherbench_eval_queries,
    load_stark_eval_queries,
)
from witness_rag.runtime.scoring import score_cypherbench_rows, score_stark_ranking
from witness_rag.runtime.vllm_server import VllmServer

REPO = Path(__file__).resolve().parents[2]
MODELS_YAML = REPO / "configs" / "models.yaml"
VLLM_BIN = REPO / ".venv-vllm" / "bin" / "vllm"


def _local_profiles() -> list:  # type: ignore[type-arg]
    cfg = load_models_config(MODELS_YAML)
    return [p for p in cfg.profiles.values() if p.tier == "local_vllm"]


def test_local_vllm_launch_args_are_safe_and_current() -> None:
    for prof in _local_profiles():
        args = list(prof.vllm_launch_args)
        assert args[args.index("--host") + 1] == "127.0.0.1", prof.profile_name
        # The API key must come from the environment (VLLM_API_KEY), never argv.
        assert "--api-key" not in args, prof.profile_name
        # Removed in recent vLLM; structured outputs are configured server-side instead.
        assert "--guided-decoding-backend" not in args, prof.profile_name
        assert "--structured-outputs-config" in args, prof.profile_name
        # gpt-oss keeps vLLM's default (unquantized) KV cache; every other profile pins fp8.
        if not prof.model_id.startswith("openai/gpt-oss"):
            assert "--kv-cache-dtype" in args, prof.profile_name


@pytest.mark.skipif(not VLLM_BIN.exists(), reason="isolated .venv-vllm not installed")
def test_local_vllm_launch_flags_exist_in_installed_vllm() -> None:
    help_text = subprocess.run(
        [str(VLLM_BIN), "serve", "--help=all"], capture_output=True, text=True, timeout=300
    ).stdout
    for prof in _local_profiles():
        for arg in prof.vllm_launch_args:
            if arg.startswith("--"):
                assert f"{arg} " in help_text or f"{arg}," in help_text, (prof.profile_name, arg)


def test_vllm_server_command_and_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    prof = load_models_config(MODELS_YAML).get_profile("qwen3_14b_awq")
    monkeypatch.delenv(prof.api_key_env, raising=False)
    server = VllmServer(prof, vllm_bin=Path("/opt/v/bin/vllm"), log_path=tmp_path / "v.log")
    with pytest.raises(RuntimeError, match=prof.api_key_env):
        server.build_env()

    monkeypatch.setenv(prof.api_key_env, "k-123")
    env = server.build_env()
    assert env["VLLM_API_KEY"] == "k-123"
    # Tools vLLM shells out to (ninja for FlashInfer JIT) live in the isolated venv's bin/.
    assert env["PATH"].split(":")[0] == "/opt/v/bin"
    cmd = server.build_command()
    assert cmd[:3] == ["/opt/v/bin/vllm", "serve", prof.model_id]
    assert "k-123" not in " ".join(cmd)


# ---------------------------------------------------------------------------
# Query sets
# ---------------------------------------------------------------------------


def _write_stark_qa(root: Path) -> None:
    (root / "stark_qa").mkdir(parents=True)
    (root / "split").mkdir()
    rows = "\n".join(f'{i},"question {i}","[{i}]"' for i in range(20))
    (root / "stark_qa" / "stark_qa.csv").write_text(f"id,query,answer_ids\n{rows}\n")
    (root / "split" / "val.index").write_text("\n".join(str(i) for i in range(10)))
    (root / "split" / "test.index").write_text("\n".join(str(i) for i in range(10, 20)))


def test_stark_eval_queries_are_deterministic_and_split_guarded(tmp_path: Path) -> None:
    _write_stark_qa(tmp_path)
    a = load_stark_eval_queries(tmp_path, split="val", num_queries=4, seed=7)
    b = load_stark_eval_queries(tmp_path, split="val", num_queries=4, seed=7)
    assert [q.query_id for q in a] == [q.query_id for q in b]
    assert len(a) == 4 and all(int(q.query_id) < 10 for q in a)
    assert all(q.request.output_mode == OutputMode.RANKED_ENTITIES for q in a)
    assert all(q.gold_answer_ids == (int(q.query_id),) for q in a)
    assert a[0].request.query_id == a[0].query_id

    with pytest.raises(HeldOutSplitError):
        load_stark_eval_queries(tmp_path, split="test", num_queries=2, seed=7)
    assert len(load_stark_eval_queries(tmp_path, split="test", num_queries=2, seed=7,
                                       allow_test_eval=True)) == 2


def test_stark_eval_queries_can_exclude_tuned_ids(tmp_path: Path) -> None:
    """A fresh slice never reuses a query the method was developed on."""
    _write_stark_qa(tmp_path)
    tuned = [q.query_id for q in load_stark_eval_queries(tmp_path, split="val",
                                                         num_queries=4, seed=7)]
    fresh = load_stark_eval_queries(tmp_path, split="val", num_queries=4, seed=7,
                                    exclude_query_ids=frozenset(tuned))
    assert len(fresh) == 4 and not {q.query_id for q in fresh} & set(tuned)
    rest = load_stark_eval_queries(tmp_path, split="val", num_queries=None, seed=7,
                                   exclude_query_ids=frozenset(tuned))
    assert len(rest) == 6


def test_split_config_reads_excluded_ids_from_a_file(tmp_path: Path) -> None:
    from witness_rag.runtime.experiment import PhaseASplit, _load_queries

    qa = tmp_path / "qa"
    _write_stark_qa(qa)
    ids_file = tmp_path / "tuned.txt"
    ids_file.write_text("# used while tuning\n0\n1\n2\n3\n4\n")
    split = PhaseASplit(name="s", benchmark="stark", dataset="prime", split="val",
                        graph_profile="g", num_queries=5, qa_path=str(qa),
                        artifacts_dir=str(tmp_path), exclude_query_ids_path=str(ids_file))
    got = _load_queries(split, seed=1, limit=None, allow_test_eval=False)
    assert sorted(q.query_id for q in got) == ["5", "6", "7", "8", "9"]


def test_cypherbench_eval_queries_carry_gold_rows(tmp_path: Path) -> None:
    items = [
        {
            "qid": f"q{i}",
            "graph": "terrorist_attack" if i < 6 else "art",
            "gold_cypher": "MATCH (n:A) RETURN n.name",
            "nl_question": f"question {i}",
            "answer_json": json.dumps([[f"x{i}"]]),
            "from_template": {"match_category": "basic", "return_pattern_id": "n_name"},
        }
        for i in range(8)
    ]
    path = tmp_path / "train.json"
    path.write_text(json.dumps(items))
    qs = load_cypherbench_eval_queries(path, graph="terrorist_attack", num_queries=3, seed=1)
    assert len(qs) == 3
    assert all(q.request.output_mode == OutputMode.EXACT_TABLE for q in qs)
    assert all(q.gold_rows == ((f"x{q.query_id[1:]}",),) for q in qs)
    with pytest.raises(HeldOutSplitError):
        load_cypherbench_eval_queries(path, graph="nba", num_queries=1, seed=1)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def test_score_stark_ranking_matches_official_definitions() -> None:
    s = score_stark_ranking([5, 3, 9, 3, 1], gold_answer_ids=(9, 1))
    assert s["hit@1"] == 0.0 and s["hit@5"] == 1.0
    assert s["mrr"] == pytest.approx(1 / 3)  # duplicate 3 does not shift ranks
    assert s["recall@20"] == pytest.approx(1.0)
    failed = score_stark_ranking([], gold_answer_ids=(9,))
    assert failed == {"hit@1": 0.0, "hit@5": 0.0, "recall@20": 0.0, "mrr": 0.0}


def test_score_cypherbench_rows_uses_official_ex() -> None:
    gold = (("Alice", 2), ("Bob", 1))
    assert score_cypherbench_rows([{"c": 1, "n": "Bob"}, {"c": 2, "n": "Alice"}], gold,
                                  gold_cypher="MATCH (n) RETURN n.name, n.c")["ex"] == 1.0
    assert score_cypherbench_rows([], gold, gold_cypher="MATCH (n) RETURN n")["ex"] == 0.0


# ---------------------------------------------------------------------------
# Live runner (agent over an evaluation query set)
# ---------------------------------------------------------------------------


def _diamond_components():  # type: ignore[no-untyped-def]
    from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
    from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture
    from witness_rag.runtime.live_runner import GraphComponents

    bundle = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(bundle.graph, bundle.manifest)
    return GraphComponents(
        client=client,
        registry=client.registry,
        compiler=client.compiler,
        db_snapshot_id=bundle.manifest.db_snapshot_id,
    )


def _call(op: str, args: dict, call_id: str) -> dict:  # type: ignore[type-arg]
    return {
        "tool_calls": [
            {"id": call_id, "type": "function",
             "function": {"name": op, "arguments": json.dumps(args, sort_keys=True)}}
        ],
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "llm_latency_ms": 5.0,
    }


def test_run_agent_on_queries_scores_and_persists(tmp_path: Path) -> None:
    from witness_rag.contracts.clauses import QueryRequest
    from witness_rag.llm.adapter import DeterministicMockLLMAdapter
    from witness_rag.runtime.live_runner import run_agent_on_queries
    from witness_rag.runtime.query_sets import EvalQuery

    script = [
        _call("ANCHOR_SEARCH", {"mode": "exact_prop", "labels": ["Person"],
                                "prop_filters": [{"prop": "name", "op": "=", "value": "Alice"}],
                                "clause_ids": ["c1"]}, "1"),
        _call("TYPED_EXPAND", {"source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT",
                               "target_label": "Project", "clause_ids": ["c1"]}, "2"),
        _call("TYPED_EXPAND", {"source_handle": "p_2", "rel_type": "WON", "direction": "OUT",
                               "target_label": "Award", "clause_ids": ["c1"]}, "3"),
        _call("SUBMIT_WITNESS", {"target_handle": "p_3", "claimed_clause_ids": ["c1"]}, "4"),
    ]
    q = EvalQuery(
        query_id="q1",
        benchmark="stark",
        request=QueryRequest(query_id="q1", query="Which award did Alice's project win?",
                             output_mode=OutputMode.RANKED_ENTITIES),
        gold_answer_ids=("t1",),
    )
    outcomes = run_agent_on_queries(
        _diamond_components(),
        [q],
        llm_adapter=DeterministicMockLLMAdapter(script=script, model_id="mock"),
        budget=legacy_budget(max_steps=10),
        split_name="dev",
        seed=42,
        outcomes_jsonl=tmp_path / "outcomes.jsonl",
        traces_jsonl=tmp_path / "traces.jsonl",
    )
    (o,) = outcomes
    assert o.status == "VERIFIED_COMPLETE"
    assert o.scores["hit@1"] == 1.0
    assert o.llm_turns == 4 and o.valid_tool_turns == 4 and o.parse_failures == 0
    assert o.audit_passed is True
    rec = json.loads((tmp_path / "outcomes.jsonl").read_text().splitlines()[0])
    assert rec["query_id"] == "q1" and rec["split"] == "dev" and rec["scores"]["hit@1"] == 1.0
    assert (tmp_path / "traces.jsonl").read_text().strip()


def test_run_agent_on_queries_records_oom_without_crashing(tmp_path: Path) -> None:
    from witness_rag.contracts.clauses import QueryRequest
    from witness_rag.runtime.live_runner import run_agent_on_queries
    from witness_rag.runtime.query_sets import EvalQuery

    class _OomAdapter:
        model_id = "oom"

        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            def _boom(*a: object, **k: object) -> None:
                raise RuntimeError("CUDA out of memory while allocating KV cache")
            return _boom

    q = EvalQuery(
        query_id="q1", benchmark="stark",
        request=QueryRequest(query_id="q1", query="x", output_mode=OutputMode.RANKED_ENTITIES),
        gold_answer_ids=("t1",),
    )
    (o,) = run_agent_on_queries(
        _diamond_components(), [q], llm_adapter=_OomAdapter(),  # type: ignore[arg-type]
        budget=legacy_budget(max_steps=3), split_name="dev", seed=1,
    )
    assert o.status == "OOM_ERROR" and o.oom is True
    assert o.scores["hit@1"] == 0.0


def test_run_baseline_on_queries_scores_hybrid_rag(tmp_path: Path) -> None:
    from witness_rag.baselines.hybrid_rag import HybridRAGBaseline
    from witness_rag.contracts.clauses import QueryRequest
    from witness_rag.runtime.live_runner import run_baseline_on_queries
    from witness_rag.runtime.query_sets import EvalQuery

    comps = _diamond_components()
    baseline = HybridRAGBaseline(
        client=comps.client, schema_registry=comps.registry,
        db_snapshot_id=comps.db_snapshot_id, compiler=comps.compiler,
    )
    q = EvalQuery(
        query_id="q1", benchmark="stark",
        request=QueryRequest(query_id="q1", query="Alice", output_mode=OutputMode.RANKED_ENTITIES),
        gold_answer_ids=("a1",),
    )
    (o,) = run_baseline_on_queries(
        "hybrid_rag", lambda req: baseline.run(req), [q], split_name="dev",
        outcomes_jsonl=tmp_path / "o.jsonl",
    )
    assert o.status == "VERIFIED_COMPLETE"
    assert o.scores["hit@1"] == 1.0
    assert json.loads((tmp_path / "o.jsonl").read_text())["method"] == "hybrid_rag"


def _o(method: str, qid: str, hit: float, mrr: float, split: str = "prime_val"):  # type: ignore[no-untyped-def]
    from witness_rag.runtime.live_runner import QueryOutcome

    return QueryOutcome(
        query_id=qid, split=split, benchmark="stark", status="VERIFIED_COMPLETE",
        scores={"hit@1": hit, "hit@5": hit, "recall@20": hit, "mrr": mrr}, method=method,
        prompt_tokens=10,
    )


def test_summarize_outcomes_by_split_and_method() -> None:
    from witness_rag.runtime.experiment import summarize_outcomes

    outs = [_o("witness_agent", "1", 1, 1), _o("witness_agent", "2", 0, 0.5),
            _o("hybrid_rag", "1", 0, 0.5), _o("hybrid_rag", "2", 0, 0.25)]
    summ = summarize_outcomes(outs)
    wa = summ["prime_val"]["witness_agent"]
    assert wa["n"] == 2 and wa["hit@1"] == 0.5 and wa["mrr"] == 0.75
    assert wa["avg_prompt_tokens"] == 10
    assert summ["prime_val"]["hybrid_rag"]["hit@1"] == 0.0


def test_paired_comparisons_use_only_shared_queries() -> None:
    from witness_rag.runtime.experiment import paired_comparisons

    outs = [_o("witness_agent", str(i), 1, 1) for i in range(12)]
    outs += [_o("hybrid_rag", str(i), 0, 0.2) for i in range(12)]
    outs.append(_o("hybrid_rag", "extra", 1, 1))  # unmatched query must be ignored
    (cmp_,) = paired_comparisons(outs, reference="witness_agent")
    assert cmp_["split"] == "prime_val" and cmp_["baseline"] == "hybrid_rag"
    assert cmp_["n_paired"] == 12
    assert cmp_["binary_metric"] == "hit@1"
    assert cmp_["mcnemar"]["a_only"] == 12 and cmp_["mcnemar"]["p_value"] < 0.01
    assert cmp_["randomization"]["metric"] == "mrr"
    assert cmp_["randomization"]["observed_diff"] == pytest.approx(0.8)


def test_vllm_server_path_entry_is_absolute(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """JIT builds run in other working dirs, so a relative PATH entry silently breaks."""
    prof = load_models_config(MODELS_YAML).get_profile("qwen3_14b_awq")
    monkeypatch.setenv(prof.api_key_env, "k")
    monkeypatch.chdir(tmp_path)
    server = VllmServer(prof, vllm_bin=Path(".venv-vllm/bin/vllm"), log_path=tmp_path / "l")
    first = server.build_env()["PATH"].split(":")[0]
    assert Path(first).is_absolute() and first == str(tmp_path / ".venv-vllm" / "bin")
    assert Path(server.build_command()[0]).is_absolute()


def test_adapter_http_errors_include_server_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM explains 400s in the response body; dropping it makes failures undiagnosable."""
    import httpx

    from witness_rag.llm.adapter import LLMHTTPError, OpenAICompatibleLLMAdapter

    prof = load_models_config(MODELS_YAML).get_profile("qwen3_14b_awq")
    monkeypatch.setenv(prof.api_key_env, "secret-key-value")

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400, json={"error": {"message": "This model's maximum context length is 16384"}}
        )

    adapter = OpenAICompatibleLLMAdapter(
        prof, http_client=httpx.Client(transport=httpx.MockTransport(_handler))
    )
    with pytest.raises(LLMHTTPError) as exc_info:
        adapter.generate([{"role": "user", "content": "hi"}])
    msg = str(exc_info.value)
    assert "400" in msg and "maximum context length is 16384" in msg
    assert "secret-key-value" not in msg


def test_prompt_budget_for_local_profile_uses_model_tokenizer() -> None:
    from witness_rag.runtime.live_runner import PROMPT_TEMPLATE_MARGIN, prompt_budget_for

    prof = load_models_config(MODELS_YAML).get_profile("qwen3_14b_awq")
    loaded: list[str] = []

    class _Tok:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [0] * len(text.split())

    def _loader(model_id: str) -> _Tok:
        loaded.append(model_id)
        return _Tok()

    budget, counter = prompt_budget_for(prof, tokenizer_loader=_loader)
    assert loaded == [prof.model_id]
    assert prof.max_model_len is not None
    assert budget == prof.max_model_len - prof.max_tokens - PROMPT_TEMPLATE_MARGIN
    assert counter is not None and counter("a b c") == 3

    api = load_models_config(MODELS_YAML).get_profile("gpt-4.1")
    no_budget, no_counter = prompt_budget_for(
        api.model_copy(update={"max_model_len": None}), tokenizer_loader=_loader
    )
    assert no_budget is None and no_counter is None
    # API models (128k context, no HF tokenizer) never load a tokenizer nor cap prompts.
    assert prompt_budget_for(api, tokenizer_loader=_loader) == (None, None)
    assert loaded == [prof.model_id]
