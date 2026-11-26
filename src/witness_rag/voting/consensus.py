"""Multi-trajectory consensus voting and concurrency-capped runner (R9, KTD6, U7).

Implements:
- Error-tier filtering (`LLM_PARSE_FAILURE`, `EMPTY_FAILED`, `TIMEOUT_FALLBACK`) prior to voting.
- Regime A (`EXACT_TABLE`): Column-permutation-invariant EX clustering reusing
  `canonicalize_ex_rows` from `parity_gate.py`, breaking ties by smallest witness
  cardinality `|W*| = |V(W*)| + |E(W*)|` then canonical trajectory index.
- Regime B (`RANKED_ENTITIES`): Weighted Reciprocal Rank Fusion (W-RRF) weighted by
  per-trajectory clause coverage ratio `verified_ratio / (k_rrf + rank)`, selecting ONLY
  a single best minimal `WitnessArtifact` (NEVER unioning witness subgraphs across
  trajectories so strict subset_f-minimality is preserved per R9).
- Concurrency-capped trajectory execution (`max_concurrent_trajectories=1` sequential on local
  vLLM / RTX 5070 Ti 16 GiB VRAM to prevent KV-cache OOM per KTD6).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.agent.orchestrator import OrchestratorRunResult
from witness_rag.contracts.clauses import ClausePlan, ClauseStatus, DomainId, OutputMode
from witness_rag.contracts.witness import (
    CompletionStatus,
    RankedCandidate,
    WitnessArtifact,
)
from witness_rag.ingest.parity_gate import canonicalize_ex_rows

ERROR_TIER_STATUSES: frozenset[CompletionStatus] = frozenset(
    {
        CompletionStatus.LLM_PARSE_FAILURE,
        CompletionStatus.EMPTY_FAILED,
        CompletionStatus.TIMEOUT_FALLBACK,
    }
)

_ERROR_FALLBACK_PRIORITY: dict[CompletionStatus, int] = {
    CompletionStatus.TIMEOUT_FALLBACK: 0,
    CompletionStatus.EMPTY_FAILED: 1,
    CompletionStatus.LLM_PARSE_FAILURE: 2,
}

TrajectoryInput = OrchestratorRunResult | WitnessArtifact


class ConsensusVoteResult(BaseModel):
    """Immutable outcome of multi-trajectory consensus voting across n in {1, 2, 3} runs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    winning_artifact: WitnessArtifact
    winning_trajectory_idx: int = Field(ge=0)
    n_trajectories: int = Field(ge=1)
    valid_trajectories: int = Field(ge=0)
    filtered_error_trajectories: int = Field(ge=0)
    cluster_vote_counts: dict[str, int] = Field(default_factory=dict)
    merged_ranked_ids: tuple[DomainId, ...] = Field(default=())
    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    total_thinking_tokens: int = Field(default=0, ge=0)
    total_db_calls: int = Field(default=0, ge=0)
    total_llm_latency_ms: float = Field(default=0.0, ge=0.0)


@dataclass(frozen=True)
class _NormalizedTrajectory:
    traj_idx: int
    artifact: WitnessArtifact
    clause_plan: ClausePlan | None
    prompt_tokens: int
    completion_tokens: int
    thinking_tokens: int
    db_calls: int
    llm_latency_ms: float


def witness_cardinality(artifact: WitnessArtifact) -> int:
    """Return witness graph cardinality `|W*| = |V(W*)| + |E(W*)|`."""
    return len(artifact.witness_subgraph.nodes) + len(artifact.witness_subgraph.edges)


def to_hashable_ex_multiset(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[tuple[tuple[str, ...], int], ...]:
    """Convert rows to a deterministic, column-permutation-invariant hashable multiset."""
    multiset = canonicalize_ex_rows(rows)
    return tuple(sorted(multiset.items()))


def canonical_ex_cluster_key(
    rows: Sequence[Mapping[str, Any]],
    *,
    is_empty_verified: bool = False,
) -> str:
    """Return a deterministic cluster key matching CypherBench column-invariant EX equivalence."""
    if not rows and is_empty_verified:
        return "EMPTY_VERIFIED"
    hashable = to_hashable_ex_multiset(rows)
    if not hashable:
        return "EX_EMPTY"
    serialized = json.dumps(
        [[list(sig), cnt] for sig, cnt in hashable],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
    return f"EX:{digest}"


def extract_artifact_rows(artifact: WitnessArtifact) -> tuple[dict[str, Any], ...]:
    """Extract canonical Regime A rows from a WitnessArtifact for EX clustering."""
    if artifact.clause_proofs.aggregate_results is not None:
        return artifact.clause_proofs.aggregate_results.rows
    if artifact.completion_status == CompletionStatus.EMPTY_VERIFIED:
        return ()
    if artifact.ranked_candidates:
        return tuple({"domain_id": c.domain_id} for c in artifact.ranked_candidates)
    if artifact.witness_subgraph.nodes:
        return tuple({"domain_id": n.domain_id} for n in artifact.witness_subgraph.nodes)
    return ()


def compute_clause_coverage_ratio(
    artifact: WitnessArtifact,
    *,
    clause_plan: ClausePlan | None = None,
) -> float:
    """Compute per-trajectory verified clause coverage ratio in `[0.0, 1.0]` for W-RRF."""
    proofs = artifact.clause_proofs
    unverified = set(proofs.unverified_clauses)

    proof_cids: set[str] = {b.clause_id for b in proofs.positive_bindings}
    proof_cids.update(c.clause_id for c in proofs.absence_certificates)
    if proofs.aggregate_results is not None:
        proof_cids.update(gw.clause_id for gw in proofs.aggregate_results.group_witnesses)
        proof_cids.update(oc.clause_id for oc in proofs.aggregate_results.optimality_certificates)

    if clause_plan is not None and clause_plan.clauses:
        total = len(clause_plan.clauses)
        if artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE and not unverified:
            return 1.0
        grounded = {
            c.clause_id for c in clause_plan.clauses if c.status == ClauseStatus.GROUNDED
        }
        covered = len((grounded | proof_cids) - unverified)
        if covered == 0 and not unverified:
            return 1.0 if artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE else 0.5
        return max(0.0, min(1.0, covered / float(total)))

    mask_keys: set[str] = {
        k for cand in artifact.ranked_candidates for k in cand.clause_satisfaction_mask
    }
    known_cids = proof_cids | unverified | mask_keys

    if unverified:
        denom = max(len(known_cids), len(proof_cids) + len(unverified))
        if denom <= 0:
            return 0.0
        covered = max(0, denom - len(unverified))
        return max(0.0, min(1.0, covered / float(denom)))

    if artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE:
        return 1.0

    if artifact.ranked_candidates and mask_keys:
        top = artifact.ranked_candidates[0]
        if top.clause_satisfaction_mask:
            sat = sum(1 for v in top.clause_satisfaction_mask.values() if v)
            return max(0.0, min(1.0, sat / float(len(top.clause_satisfaction_mask))))

    return 0.5


def _normalize_trajectory(idx: int, item: TrajectoryInput) -> _NormalizedTrajectory:
    if isinstance(item, OrchestratorRunResult):
        return _NormalizedTrajectory(
            traj_idx=idx,
            artifact=item.artifact,
            clause_plan=item.trace.final_plan,
            prompt_tokens=item.total_prompt_tokens,
            completion_tokens=item.total_completion_tokens,
            thinking_tokens=item.total_thinking_tokens,
            db_calls=item.db_calls,
            llm_latency_ms=item.total_llm_latency_ms,
        )
    return _NormalizedTrajectory(
        traj_idx=idx,
        artifact=item,
        clause_plan=None,
        prompt_tokens=0,
        completion_tokens=0,
        thinking_tokens=0,
        db_calls=0,
        llm_latency_ms=0.0,
    )


def run_multi_trajectory[T](
    runner_fn: Callable[[int], T],
    n_trajectories: int,
    *,
    max_concurrent_trajectories: int = 1,
) -> list[T]:
    """Execute `n_trajectories` runs respecting `ModelProfile.max_concurrent_trajectories`.

    Runs strictly sequentially when `max_concurrent_trajectories == 1` (preventing KV-cache
    OOM on RTX 5070 Ti 16 GiB VRAM per KTD6), and uses a bounded `ThreadPoolExecutor` when
    `max_concurrent_trajectories > 1`. Results are always returned in deterministic index order.
    """
    if n_trajectories < 1:
        raise ValueError(f"n_trajectories must be >= 1, got {n_trajectories}")
    if max_concurrent_trajectories < 1:
        raise ValueError(
            f"max_concurrent_trajectories must be >= 1, got {max_concurrent_trajectories}"
        )
    if max_concurrent_trajectories == 1 or n_trajectories == 1:
        return [runner_fn(i) for i in range(n_trajectories)]

    workers = min(max_concurrent_trajectories, n_trajectories)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(runner_fn, i) for i in range(n_trajectories)]
        return [fut.result() for fut in futures]


class ConsensusVoter:
    """Multi-trajectory consensus voter for Regime A (EX) and Regime B (W-RRF) (R9, U7)."""

    def __init__(self, *, k_rrf: float = 60.0) -> None:
        if k_rrf <= 0.0:
            raise ValueError(f"k_rrf must be > 0, got {k_rrf}")
        self.k_rrf = k_rrf

    def vote(
        self,
        trajectories: Sequence[TrajectoryInput],
        *,
        output_mode: OutputMode | None = None,
    ) -> ConsensusVoteResult:
        """Select the winning minimal WitnessArtifact across `n in {1, 2, 3}` trajectories."""
        if not trajectories:
            raise ValueError("ConsensusVoter.vote requires at least one trajectory")

        normalized = [_normalize_trajectory(i, t) for i, t in enumerate(trajectories)]
        n_total = len(normalized)

        total_prompt = sum(t.prompt_tokens for t in normalized)
        total_completion = sum(t.completion_tokens for t in normalized)
        total_thinking = sum(t.thinking_tokens for t in normalized)
        total_db_calls = sum(t.db_calls for t in normalized)
        total_llm_ms = round(sum(t.llm_latency_ms for t in normalized), 3)

        # Step 1: Error-tier filtering prior to voting.
        valid = [
            t for t in normalized if t.artifact.completion_status not in ERROR_TIER_STATUSES
        ]
        filtered_count = n_total - len(valid)

        if not valid:
            # All trajectories errored -> deterministically choose the least-bad fallback.
            fallback = min(
                normalized,
                key=lambda t: (
                    _ERROR_FALLBACK_PRIORITY.get(t.artifact.completion_status, 99),
                    -len(t.artifact.ranked_candidates),
                    -len(extract_artifact_rows(t.artifact)),
                    witness_cardinality(t.artifact),
                    t.traj_idx,
                ),
            )
            return ConsensusVoteResult(
                winning_artifact=fallback.artifact,
                winning_trajectory_idx=fallback.traj_idx,
                n_trajectories=n_total,
                valid_trajectories=0,
                filtered_error_trajectories=filtered_count,
                cluster_vote_counts={"ALL_ERROR_FALLBACK": n_total},
                merged_ranked_ids=tuple(
                    c.domain_id for c in fallback.artifact.ranked_candidates
                ),
                total_prompt_tokens=total_prompt,
                total_completion_tokens=total_completion,
                total_thinking_tokens=total_thinking,
                total_db_calls=total_db_calls,
                total_llm_latency_ms=total_llm_ms,
            )

        # If all valid trajectories verified empty, return EMPTY_VERIFIED cleanly.
        if all(t.artifact.completion_status == CompletionStatus.EMPTY_VERIFIED for t in valid):
            best_empty = min(
                valid,
                key=lambda t: (witness_cardinality(t.artifact), t.traj_idx),
            )
            return ConsensusVoteResult(
                winning_artifact=best_empty.artifact,
                winning_trajectory_idx=best_empty.traj_idx,
                n_trajectories=n_total,
                valid_trajectories=len(valid),
                filtered_error_trajectories=filtered_count,
                cluster_vote_counts={"EMPTY_VERIFIED": len(valid)},
                merged_ranked_ids=(),
                total_prompt_tokens=total_prompt,
                total_completion_tokens=total_completion,
                total_thinking_tokens=total_thinking,
                total_db_calls=total_db_calls,
                total_llm_latency_ms=total_llm_ms,
            )

        eff_mode = output_mode if output_mode is not None else valid[0].artifact.output_mode
        if eff_mode == OutputMode.EXACT_TABLE:
            return self._vote_regime_a(
                valid=valid,
                n_total=n_total,
                filtered_count=filtered_count,
                total_prompt=total_prompt,
                total_completion=total_completion,
                total_thinking=total_thinking,
                total_db_calls=total_db_calls,
                total_llm_ms=total_llm_ms,
            )

        return self._vote_regime_b(
            valid=valid,
            n_total=n_total,
            filtered_count=filtered_count,
            total_prompt=total_prompt,
            total_completion=total_completion,
            total_thinking=total_thinking,
            total_db_calls=total_db_calls,
            total_llm_ms=total_llm_ms,
        )

    def _vote_regime_a(
        self,
        *,
        valid: list[_NormalizedTrajectory],
        n_total: int,
        filtered_count: int,
        total_prompt: int,
        total_completion: int,
        total_thinking: int,
        total_db_calls: int,
        total_llm_ms: float,
    ) -> ConsensusVoteResult:
        """Regime A (EXACT_TABLE): column-permutation-invariant EX clustering + |W*| tie-break."""
        clusters: dict[str, list[_NormalizedTrajectory]] = {}
        for traj in valid:
            rows = extract_artifact_rows(traj.artifact)
            key = canonical_ex_cluster_key(
                rows,
                is_empty_verified=(
                    traj.artifact.completion_status == CompletionStatus.EMPTY_VERIFIED
                ),
            )
            clusters.setdefault(key, []).append(traj)

        vote_counts = {k: len(members) for k, members in clusters.items()}

        # Pick best representative inside each cluster by smallest |W*| then traj_idx.
        cluster_best: dict[str, _NormalizedTrajectory] = {
            k: min(members, key=lambda t: (witness_cardinality(t.artifact), t.traj_idx))
            for k, members in clusters.items()
        }

        # Select winning cluster: largest vote count, tie-break by smallest |W*| then traj_idx.
        winning_key = min(
            clusters.keys(),
            key=lambda k: (
                -vote_counts[k],
                witness_cardinality(cluster_best[k].artifact),
                cluster_best[k].traj_idx,
            ),
        )
        winner = cluster_best[winning_key]

        return ConsensusVoteResult(
            winning_artifact=winner.artifact,
            winning_trajectory_idx=winner.traj_idx,
            n_trajectories=n_total,
            valid_trajectories=len(valid),
            filtered_error_trajectories=filtered_count,
            cluster_vote_counts=vote_counts,
            merged_ranked_ids=tuple(c.domain_id for c in winner.artifact.ranked_candidates),
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            total_thinking_tokens=total_thinking,
            total_db_calls=total_db_calls,
            total_llm_latency_ms=total_llm_ms,
        )

    def _vote_regime_b(
        self,
        *,
        valid: list[_NormalizedTrajectory],
        n_total: int,
        filtered_count: int,
        total_prompt: int,
        total_completion: int,
        total_thinking: int,
        total_db_calls: int,
        total_llm_ms: float,
    ) -> ConsensusVoteResult:
        """Regime B (RANKED_ENTITIES): W-RRF fusion + single minimal witness selection (R9)."""
        weights: dict[int, float] = {
            t.traj_idx: compute_clause_coverage_ratio(t.artifact, clause_plan=t.clause_plan)
            for t in valid
        }
        if all(w <= 0.0 for w in weights.values()):
            weights = {t.traj_idx: 1.0 for t in valid}

        wrrf_scores: dict[DomainId, float] = {}
        top1_votes: dict[str, int] = {}

        for traj in valid:
            w = weights[traj.traj_idx]
            cands = traj.artifact.ranked_candidates
            if cands:
                top1_key = f"TOP1:{cands[0].domain_id}"
                top1_votes[top1_key] = top1_votes.get(top1_key, 0) + 1
            else:
                top1_votes["EMPTY"] = top1_votes.get("EMPTY", 0) + 1

            seen_in_traj: set[DomainId] = set()
            for idx_pos, cand in enumerate(cands, start=1):
                if cand.domain_id in seen_in_traj:
                    continue
                seen_in_traj.add(cand.domain_id)
                eff_rank = max(1, cand.rank if cand.rank >= 1 else idx_pos)
                wrrf_scores[cand.domain_id] = wrrf_scores.get(cand.domain_id, 0.0) + (
                    w / (self.k_rrf + float(eff_rank))
                )

        merged_ranked_ids = tuple(
            sorted(
                wrrf_scores.keys(),
                key=lambda did: (-wrrf_scores[did], str(did)),
            )
        )
        top_consensus_id: DomainId | None = merged_ranked_ids[0] if merged_ranked_ids else None

        # Select ONLY a single best minimal WitnessArtifact (NEVER union subgraphs across runs).
        def _trajectory_selection_key(traj: _NormalizedTrajectory) -> tuple[Any, ...]:
            cands = traj.artifact.ranked_candidates
            cand_dids = {c.domain_id for c in cands}
            contains_top1 = top_consensus_id is not None and top_consensus_id in cand_dids
            wrrf_mass = sum(wrrf_scores.get(did, 0.0) for did in cand_dids)
            return (
                not traj.artifact.minimality_audit.passed,
                not contains_top1,
                -round(weights[traj.traj_idx], 6),
                -round(wrrf_mass, 9),
                witness_cardinality(traj.artifact),
                traj.traj_idx,
            )

        winner = min(valid, key=_trajectory_selection_key)

        # Reorder ONLY the winning artifact's ranked_candidates by W-RRF while leaving
        # witness_subgraph and every candidate's minimal witness_slice 100% untouched.
        if winner.artifact.ranked_candidates and wrrf_scores:
            reordered_raw = sorted(
                winner.artifact.ranked_candidates,
                key=lambda c: (-wrrf_scores.get(c.domain_id, 0.0), c.rank, str(c.domain_id)),
            )
            reordered_candidates: tuple[RankedCandidate, ...] = tuple(
                cand.model_copy(
                    update={
                        "rank": new_rank,
                        "score": round(wrrf_scores.get(cand.domain_id, cand.score), 6),
                    }
                )
                for new_rank, cand in enumerate(reordered_raw, start=1)
            )
            winning_artifact = winner.artifact.model_copy(
                update={"ranked_candidates": reordered_candidates}
            )
        else:
            winning_artifact = winner.artifact

        return ConsensusVoteResult(
            winning_artifact=winning_artifact,
            winning_trajectory_idx=winner.traj_idx,
            n_trajectories=n_total,
            valid_trajectories=len(valid),
            filtered_error_trajectories=filtered_count,
            cluster_vote_counts=top1_votes,
            merged_ranked_ids=merged_ranked_ids,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            total_thinking_tokens=total_thinking,
            total_db_calls=total_db_calls,
            total_llm_latency_ms=total_llm_ms,
        )
