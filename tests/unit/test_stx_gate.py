"""Round 9 stx gate (docs/superpowers/specs/2026-12-22-stark-trajectory-exemplars-design.md)."""

from __future__ import annotations

from typing import Any

from witness_rag.eval.paired import paired_summary, stx_gate


def _o(h1: float, h5: float, *, turns: int = 5, prompt: int = 1000) -> dict[str, Any]:
    return {"scores": {"hit@1": h1, "hit@5": h5}, "status": "VERIFIED_COMPLETE",
            "llm_turns": turns, "prompt_tokens": prompt, "completion_tokens": 100,
            "split": "stark_prime_val"}


def _pairs(*, wins: int = 30, losses: int = 10, h5_losses: int = 0) -> list[tuple[Any, Any]]:
    pairs = [(_o(0, 1), _o(1, 1)) for _ in range(wins)]
    pairs += [(_o(1, 1), _o(0, 1)) for _ in range(losses)]
    pairs += [(_o(0, 1), _o(0, 0)) for _ in range(h5_losses)]
    pairs += [(_o(0, 1), _o(0, 1)) for _ in range(200 - len(pairs))]
    return pairs


def _gate(pairs: list[tuple[Any, Any]]) -> tuple[bool, list[str]]:
    return stx_gate(paired_summary(pairs, "hit@1"), paired_summary(pairs, "hit@5"))


def test_stx_gate_passes_and_blocks_on_each_criterion() -> None:
    ok, why = _gate(_pairs())
    assert ok and why == [], why
    cases = {
        "mcnemar": _pairs(wins=12, losses=10),
        "hit@5": _pairs(h5_losses=3),  # 3/200 = -1.5 pts
        "llm turns": [(b, {**t, "llm_turns": 6}) for b, t in _pairs()],
        "prompt tokens": [(b, {**t, "prompt_tokens": 1300}) for b, t in _pairs()],
    }
    for name, pairs in cases.items():
        ok, why = _gate(pairs)
        assert not ok and len(why) == 1 and name in why[0], (name, why)


def test_stx_gate_allows_one_point_hit5_drop() -> None:
    ok, why = _gate(_pairs(h5_losses=2))  # 2/200 = -1.0 pts
    assert ok, why
