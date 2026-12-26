"""Two-Phase Regime B Deterministic Witness Closure (KTD5, AE2, U5).

Phase 1 (`Phase1RegimeBPayload` / `Phase1RegimeBPool`):
    Captures bounded candidate subgraph `G_pool` (nodes, edges, properties, per-candidate
    multi-field & structural scores, anchor clause nodes, and Phase-1 soft thresholds) into
    `RetrievalTrace` so Phase 2 is 100% offline.

Phase 2 (`close_regime_b_offline`):
    100% PURE PYTHON, ZERO NEO4J, BIT-IDENTICAL DETERMINISTIC.
    Supports `mode` in `{"fine_grained", "coarse", "full_trace"}` for U8 offline ablations:
    - For each top-K candidate a_i:
      1. Extract local r-hop neighborhood around a_i and anchor terminals from G_pool.
      2. Solve minimum clause-covering witness subgraph:
         - Exact branch-and-bound / shortest-path cover when `|V_local| <= 50` (guaranteed
           optimal 1-branch witness on symmetric diamond fixtures!).
         - Deterministic `igraph` directed Steiner-tree approximation when `|V_local| > 50`.
      3. Run deterministic leave-one-out pruning in canonical order:
         `(edge_cost DESC, edge_relevance ASC, canonical_edge_key ASC)`
         where `canonical_edge_key = (str(src_id), rel_type, str(dst_id), edge_id)`,
         preserving full structural clause coverage AND Phase-1 SOFT clause thresholds.
      4. Apply slim property projection pi_{S(Phi)} (in `fine_grained` mode).
    - Rank candidates via Two-Tier `WitnessRank` (Tier 1 deterministic; optional Tier 2 listwise
      with live backend or 0-LLM replay from `RetrievalTrace`).
    - Run class-specific `audit_witness_minimality` across MONOTONIC_POSITIVE,
      NON_MONOTONIC_CERTIFICATE, and REGIME_B_SOFT classes.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, cast

import igraph as ig
from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.clauses import (
    ClauseMode,
    ClausePlan,
    ClauseStatus,
    ClauseType,
    OutputMode,
    WitnessRerankMode,
)
from witness_rag.contracts.trace import (
    CandidateEvidenceRecord,
    Phase1RegimeBPool,
    WitnessRankTier2Verdict,
)
from witness_rag.contracts.witness import (
    AbsenceCertificate,
    ClauseProofs,
    CompletionStatus,
    PositiveBinding,
    RankedCandidate,
    Regime,
    WitnessArtifact,
    WitnessEdge,
    WitnessNode,
    WitnessSubgraph,
)
from witness_rag.witness.minimality_audit import (
    DEFAULT_IDENTITY_PROPS,
    MinimalityAuditReport,
    SoftScoreEvaluator,
    audit_witness_minimality,
)
from witness_rag.witness.witness_rank import (
    ListwiseRerankerBackend,
    WitnessRankConfig,
    apply_tier2_listwise_rerank,
    rank_candidates_tier1,
)

WitnessClosureMode = Literal["fine_grained", "coarse", "full_trace"]


class Phase1RegimeBPayload(BaseModel):
    """Self-contained Phase-1 Regime B payload convertible to/from `Phase1RegimeBPool`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pool_nodes: tuple[WitnessNode, ...] = Field(default=())
    pool_edges: tuple[WitnessEdge, ...] = Field(default=())
    candidates: tuple[CandidateEvidenceRecord, ...] = Field(default=())
    anchor_clause_nodes: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    clause_prop_map: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    soft_thresholds: dict[str, float] = Field(default_factory=dict)
    soft_required_nodes: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    edge_costs: dict[str, float] = Field(default_factory=dict)
    edge_relevance: dict[str, float] = Field(default_factory=dict)
    absence_certificates: tuple[AbsenceCertificate, ...] = Field(default=())
    trace_node_ids: tuple[str, ...] = Field(default=())
    trace_edge_ids: tuple[str, ...] = Field(default=())

    def to_trace_pool(self) -> Phase1RegimeBPool:
        """Convert to canonical U1 `Phase1RegimeBPool` stored inside `RetrievalTrace`."""
        return Phase1RegimeBPool(
            pool_nodes=self.pool_nodes,
            pool_edges=self.pool_edges,
            candidates=self.candidates,
            clause_prop_map=dict(self.clause_prop_map),
            soft_thresholds=dict(self.soft_thresholds),
            anchor_clause_nodes=dict(self.anchor_clause_nodes),
            soft_required_nodes=dict(self.soft_required_nodes),
            edge_costs=dict(self.edge_costs),
            edge_relevance=dict(self.edge_relevance),
            absence_certificates=self.absence_certificates,
            trace_node_ids=self.trace_node_ids,
            trace_edge_ids=self.trace_edge_ids,
        )

    @classmethod
    def from_trace_pool(
        cls,
        pool: Phase1RegimeBPool,
        *,
        anchor_clause_nodes: Mapping[str, tuple[str, ...]] | None = None,
        absence_certificates: Sequence[AbsenceCertificate] = (),
    ) -> Phase1RegimeBPayload:
        # Explicit arguments override the persisted values (kept for older traces).
        return cls(
            pool_nodes=pool.pool_nodes,
            pool_edges=pool.pool_edges,
            candidates=pool.candidates,
            anchor_clause_nodes=dict(
                anchor_clause_nodes if anchor_clause_nodes is not None else pool.anchor_clause_nodes
            ),
            clause_prop_map=dict(pool.clause_prop_map),
            soft_thresholds=dict(pool.soft_thresholds),
            soft_required_nodes=dict(pool.soft_required_nodes),
            edge_costs=dict(pool.edge_costs),
            edge_relevance=dict(pool.edge_relevance),
            absence_certificates=(
                tuple(absence_certificates) if absence_certificates else pool.absence_certificates
            ),
            trace_node_ids=pool.trace_node_ids or tuple(n.element_id for n in pool.pool_nodes),
            trace_edge_ids=pool.trace_edge_ids or tuple(e.edge_id for e in pool.pool_edges),
        )


def _canonical_node_key(node: WitnessNode) -> tuple[str, str]:
    return (str(node.domain_id), node.element_id)


def _canonical_edge_key(
    edge: WitnessEdge,
    nodes_by_eid: Mapping[str, WitnessNode],
) -> tuple[str, str, str, str]:
    src = nodes_by_eid.get(edge.src)
    dst = nodes_by_eid.get(edge.tgt)
    src_did = str(src.domain_id) if src is not None else edge.src
    dst_did = str(dst.domain_id) if dst is not None else edge.tgt
    return (src_did, edge.rel_type, dst_did, edge.edge_id)


def _extract_r_hop_local_graph(
    *,
    root_eid: str,
    nodes_by_eid: Mapping[str, WitnessNode],
    edges_by_eid: Mapping[str, WitnessEdge],
    max_hops: int,
    extra_seed_nodes: Sequence[str] = (),
) -> tuple[dict[str, WitnessNode], list[WitnessEdge]]:
    """Deterministically extract local r-hop undirected neighborhood around root_eid."""
    if root_eid not in nodes_by_eid:
        return {}, []

    adj: dict[str, list[WitnessEdge]] = {}
    sorted_edges = sorted(
        edges_by_eid.values(),
        key=lambda e: _canonical_edge_key(e, nodes_by_eid),
    )
    for e in sorted_edges:
        if e.src in nodes_by_eid and e.tgt in nodes_by_eid:
            adj.setdefault(e.src, []).append(e)
            adj.setdefault(e.tgt, []).append(e)

    visited: set[str] = {root_eid}
    queue: deque[tuple[str, int]] = deque([(root_eid, 0)])
    while queue:
        cur, dist = queue.popleft()
        if dist >= max_hops:
            continue
        for edge in adj.get(cur, ()):
            nxt = edge.tgt if edge.src == cur else edge.src
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, dist + 1))

    for s in extra_seed_nodes:
        if s in nodes_by_eid:
            visited.add(s)

    local_nodes = {nid: nodes_by_eid[nid] for nid in sorted(visited)}
    local_edges = [
        e for e in sorted_edges if e.src in local_nodes and e.tgt in local_nodes
    ]
    return local_nodes, local_edges


def _enumerate_shortest_simple_paths(
    *,
    root_eid: str,
    targets: frozenset[str],
    local_nodes: Mapping[str, WitnessNode],
    local_edges: Sequence[WitnessEdge],
    edge_costs: Mapping[str, float],
    max_paths: int = 16,
    max_extra_hops: int = 1,
) -> list[tuple[tuple[str, ...], float]]:
    """Deterministically enumerate minimal/near-minimal simple paths from root_eid to targets."""
    if root_eid in targets:
        return [((), 0.0)]

    adj: dict[str, list[WitnessEdge]] = {}
    for e in local_edges:
        adj.setdefault(e.src, []).append(e)
        adj.setdefault(e.tgt, []).append(e)

    # First compute BFS shortest hop distance to any target in targets.
    dist_map: dict[str, int] = {root_eid: 0}
    bfs_q: deque[str] = deque([root_eid])
    min_target_dist: int | None = None
    while bfs_q:
        cur = bfs_q.popleft()
        d = dist_map[cur]
        if min_target_dist is not None and d > min_target_dist:
            break
        if cur in targets:
            min_target_dist = d
            continue
        for e in adj.get(cur, ()):
            nxt = e.tgt if e.src == cur else e.src
            if nxt not in dist_map:
                dist_map[nxt] = d + 1
                bfs_q.append(nxt)

    if min_target_dist is None:
        return []

    hop_cap = min_target_dist + max_extra_hops
    found: list[tuple[tuple[str, ...], float, tuple[tuple[str, str, str, str], ...]]] = []

    def _dfs(
        cur: str,
        visited_nodes: set[str],
        path_edges: list[WitnessEdge],
        cost_so_far: float,
    ) -> None:
        if len(found) >= max_paths * 4:
            return
        if cur in targets:
            eids = tuple(e.edge_id for e in path_edges)
            ckeys = tuple(_canonical_edge_key(e, local_nodes) for e in path_edges)
            found.append((eids, cost_so_far, ckeys))
            return
        if len(path_edges) >= hop_cap:
            return
        for e in adj.get(cur, ()):
            nxt = e.tgt if e.src == cur else e.src
            if nxt in visited_nodes:
                continue
            visited_nodes.add(nxt)
            path_edges.append(e)
            _dfs(
                nxt,
                visited_nodes,
                path_edges,
                cost_so_far + float(edge_costs.get(e.edge_id, 1.0)),
            )
            path_edges.pop()
            visited_nodes.remove(nxt)

    _dfs(root_eid, {root_eid}, [], 0.0)
    found.sort(key=lambda item: (round(item[1], 9), len(item[0]), item[2]))

    # Deduplicate identical edge sets while preserving canonical ordering.
    deduped: list[tuple[tuple[str, ...], float]] = []
    seen_sets: set[frozenset[str]] = set()
    for eids, cost, _ in found:
        fs = frozenset(eids)
        if fs not in seen_sets:
            seen_sets.add(fs)
            deduped.append((eids, cost))
            if len(deduped) >= max_paths:
                break
    return deduped


def _solve_exact_branch_and_bound(
    *,
    root_eid: str,
    terminal_groups: Mapping[str, frozenset[str]],
    local_nodes: Mapping[str, WitnessNode],
    local_edges: Sequence[WitnessEdge],
    edge_costs: Mapping[str, float],
) -> set[str]:
    """Exact branch-and-bound minimum clause-covering witness edge set for |V_local| <= 50."""
    edges_by_eid = {e.edge_id: e for e in local_edges}
    clause_paths: list[tuple[str, list[tuple[tuple[str, ...], float]]]] = []
    for cid in sorted(terminal_groups.keys()):
        paths = _enumerate_shortest_simple_paths(
            root_eid=root_eid,
            targets=terminal_groups[cid],
            local_nodes=local_nodes,
            local_edges=local_edges,
            edge_costs=edge_costs,
        )
        if paths:
            clause_paths.append((cid, paths))

    if not clause_paths:
        return set()

    # Order clauses by ascending branching factor for tight pruning.
    clause_paths.sort(key=lambda pair: (len(pair[1]), pair[0]))

    best_score: tuple[float, int, tuple[tuple[str, str, str, str], ...]] | None = None
    best_edges: set[str] = set()

    def _edge_set_key(
        eids: set[str],
    ) -> tuple[float, int, tuple[tuple[str, str, str, str], ...]]:
        total_cost = round(sum(float(edge_costs.get(eid, 1.0)) for eid in eids), 9)
        ckeys = tuple(
            sorted(_canonical_edge_key(edges_by_eid[eid], local_nodes) for eid in eids)
        )
        return (total_cost, len(eids), ckeys)

    def _bnb(idx: int, current_edges: set[str], current_cost: float) -> None:
        nonlocal best_score, best_edges
        if best_score is not None and current_cost > best_score[0] + 1e-9:
            return
        if idx == len(clause_paths):
            cand_key = _edge_set_key(current_edges)
            if best_score is None or cand_key < best_score:
                best_score = cand_key
                best_edges = set(current_edges)
            return

        _, paths = clause_paths[idx]
        for path_eids, _ in paths:
            added = [eid for eid in path_eids if eid not in current_edges]
            added_cost = sum(float(edge_costs.get(eid, 1.0)) for eid in added)
            new_cost = round(current_cost + added_cost, 9)
            if best_score is not None and new_cost > best_score[0] + 1e-9:
                continue
            current_edges.update(added)
            _bnb(idx + 1, current_edges, new_cost)
            for eid in added:
                current_edges.remove(eid)

    _bnb(0, set(), 0.0)
    return best_edges


def _solve_igraph_steiner_fallback(
    *,
    root_eid: str,
    terminal_groups: Mapping[str, frozenset[str]],
    local_nodes: Mapping[str, WitnessNode],
    local_edges: Sequence[WitnessEdge],
    edge_costs: Mapping[str, float],
) -> set[str]:
    """Deterministic igraph Steiner-tree approximation fallback when |V_local| > 50."""
    sorted_nodes = sorted(local_nodes.values(), key=_canonical_node_key)
    idx_by_eid = {n.element_id: i for i, n in enumerate(sorted_nodes)}
    sorted_edges = sorted(
        local_edges, key=lambda e: _canonical_edge_key(e, local_nodes)
    )
    if root_eid not in idx_by_eid or not sorted_edges:
        return set()

    # Build deterministic directed + undirected igraph representations.
    g_dir = ig.Graph(n=len(sorted_nodes), directed=True)
    g_undir = ig.Graph(n=len(sorted_nodes), directed=False)
    ig_edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for e_idx, e in enumerate(sorted_edges):
        u = idx_by_eid[e.src]
        v = idx_by_eid[e.tgt]
        ig_edges.append((u, v))
        w = max(1e-6, float(edge_costs.get(e.edge_id, 1.0))) + (e_idx + 1) * 1e-11
        weights.append(w)
    g_dir.add_edges(ig_edges)
    g_undir.add_edges(ig_edges)

    root_idx = idx_by_eid[root_eid]
    tree_verts: set[int] = {root_idx}
    selected_edge_indices: set[int] = set()
    uncovered_clauses = {
        cid: {idx_by_eid[t] for t in targets if t in idx_by_eid}
        for cid, targets in sorted(terminal_groups.items())
    }
    # Drop clauses already covered by root_idx.
    uncovered_clauses = {
        cid: tset
        for cid, tset in uncovered_clauses.items()
        if tset and root_idx not in tset
    }

    while uncovered_clauses:
        best_dist = float("inf")
        best_cid: str | None = None
        best_epath: list[int] = []
        best_tie: tuple[str, int] = ("", 0)

        sorted_tree = sorted(tree_verts)
        for cid in sorted(uncovered_clauses.keys()):
            targets = sorted(uncovered_clauses[cid])
            # Prefer directed shortest path (anchor->root or root->anchor), fallback undirected.
            for graph_obj in (g_dir, g_undir):
                dmat = cast(
                    list[list[float]],
                    graph_obj.distances(
                        source=sorted_tree, target=targets, weights=weights
                    ),
                )
                found_local = False
                for s_row, s_v in enumerate(sorted_tree):
                    for t_col, t_v in enumerate(targets):
                        d = dmat[s_row][t_col]
                        if d == float("inf"):
                            continue
                        found_local = True
                        tie = (cid, t_v)
                        if d < best_dist - 1e-12 or (
                            abs(d - best_dist) <= 1e-12 and tie < best_tie
                        ):
                            epaths = cast(
                                list[list[int]],
                                graph_obj.get_shortest_paths(
                                    s_v, to=t_v, weights=weights, output="epath"
                                ),
                            )
                            if epaths and epaths[0]:
                                best_dist = d
                                best_cid = cid
                                best_epath = epaths[0]
                                best_tie = tie
                if found_local:
                    break

        if best_cid is None or not best_epath:
            break

        for ei in best_epath:
            selected_edge_indices.add(ei)
            u, v = ig_edges[ei]
            tree_verts.add(u)
            tree_verts.add(v)
        uncovered_clauses = {
            cid: tset
            for cid, tset in uncovered_clauses.items()
            if not (tset & tree_verts)
        }

    return {sorted_edges[ei].edge_id for ei in selected_edge_indices}


def _connected_nodes_from(
    root_eid: str,
    edges: Sequence[WitnessEdge],
) -> set[str]:
    adj: dict[str, list[str]] = {}
    for e in edges:
        adj.setdefault(e.src, []).append(e.tgt)
        adj.setdefault(e.tgt, []).append(e.src)
    visited: set[str] = {root_eid}
    queue: deque[str] = deque([root_eid])
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited


def _leave_one_out_prune(
    *,
    root_eid: str,
    candidate_rec: CandidateEvidenceRecord,
    selected_edge_ids: set[str],
    covered_terminal_groups: Mapping[str, frozenset[str]],
    local_nodes: Mapping[str, WitnessNode],
    edges_by_eid: Mapping[str, WitnessEdge],
    edge_costs: Mapping[str, float],
    edge_relevance: Mapping[str, float],
    soft_thresholds: Mapping[str, float],
    soft_required_nodes: Mapping[str, tuple[str, ...]],
    soft_score_evaluator: SoftScoreEvaluator | None = None,
) -> tuple[set[str], set[str]]:
    """Deterministic leave-one-out pruning in canonical order:
    (edge_cost DESC, edge_relevance ASC, canonical_edge_key ASC).
    """
    active_eids = set(selected_edge_ids)
    ordered_eids = sorted(
        active_eids,
        key=lambda eid: (
            -float(edge_costs.get(eid, 1.0)),
            float(edge_relevance.get(eid, 0.0)),
            _canonical_edge_key(edges_by_eid[eid], local_nodes),
        ),
    )

    def _preserves_all_constraints(trial_eids: set[str]) -> bool:
        trial_edges = [edges_by_eid[eid] for eid in trial_eids if eid in edges_by_eid]
        reachable = _connected_nodes_from(root_eid, trial_edges)

        # 1. All initially covered structural terminal groups must remain covered.
        for targets in covered_terminal_groups.values():
            if not (reachable & targets):
                return False

        # 2. All soft-required support nodes must remain reachable.
        for cid, req_nodes in soft_required_nodes.items():
            if (
                cid in soft_thresholds
                and req_nodes
                and not any(rn in reachable for rn in req_nodes)
            ):
                return False

        # 3. Custom soft-score evaluator (if supplied) must preserve Phase-1 thresholds.
        if soft_score_evaluator is not None and soft_thresholds:
            trial_nodes = tuple(
                local_nodes[n] for n in sorted(reachable) if n in local_nodes
            )
            trial_slice = WitnessSubgraph(
                nodes=trial_nodes,
                edges=tuple(trial_edges),
            )
            for cid, tau in soft_thresholds.items():
                phase1_score = candidate_rec.clause_scores.get(cid)
                if (
                    phase1_score is not None
                    and phase1_score >= tau - 1e-9
                    and soft_score_evaluator(trial_slice, candidate_rec, cid) < tau - 1e-9
                ):
                    return False

        return True

    for eid in ordered_eids:
        if eid not in active_eids:
            continue
        trial = active_eids - {eid}
        if _preserves_all_constraints(trial):
            active_eids = trial

    final_edges = [edges_by_eid[eid] for eid in active_eids if eid in edges_by_eid]
    kept_nodes = _connected_nodes_from(root_eid, final_edges)
    return kept_nodes, active_eids


def _project_subgraph(
    *,
    node_eids: Sequence[str],
    edge_ids: Sequence[str],
    nodes_by_eid: Mapping[str, WitnessNode],
    edges_by_eid: Mapping[str, WitnessEdge],
    mode: WitnessClosureMode,
    allowed_node_props: frozenset[str],
    referenced_props: frozenset[str],
) -> WitnessSubgraph:
    kept_nodes: list[WitnessNode] = []
    valid_nids = {nid for nid in node_eids if nid in nodes_by_eid}
    for nid in sorted(valid_nids, key=lambda n: _canonical_node_key(nodes_by_eid[n])):
        orig = nodes_by_eid[nid]
        if mode == "fine_grained":
            props = {
                k: orig.projected_props[k]
                for k in sorted(orig.projected_props.keys())
                if k in allowed_node_props
            }
            kept_nodes.append(orig.model_copy(update={"projected_props": props}))
        else:
            sorted_props = {
                k: orig.projected_props[k] for k in sorted(orig.projected_props.keys())
            }
            kept_nodes.append(orig.model_copy(update={"projected_props": sorted_props}))

    kept_edges: list[WitnessEdge] = []
    valid_eids = [
        eid
        for eid in edge_ids
        if eid in edges_by_eid
        and edges_by_eid[eid].src in valid_nids
        and edges_by_eid[eid].tgt in valid_nids
    ]
    for eid in sorted(
        set(valid_eids),
        key=lambda e: _canonical_edge_key(edges_by_eid[e], nodes_by_eid),
    ):
        orig_e = edges_by_eid[eid]
        if mode == "fine_grained":
            eprops = {
                k: orig_e.projected_props[k]
                for k in sorted(orig_e.projected_props.keys())
                if k in referenced_props
            }
            kept_edges.append(orig_e.model_copy(update={"projected_props": eprops}))
        else:
            sorted_eprops = {
                k: orig_e.projected_props[k]
                for k in sorted(orig_e.projected_props.keys())
            }
            kept_edges.append(
                orig_e.model_copy(update={"projected_props": sorted_eprops})
            )

    return WitnessSubgraph(nodes=tuple(kept_nodes), edges=tuple(kept_edges))


def _infer_terminal_groups_for_candidate(
    *,
    cand: CandidateEvidenceRecord,
    clause_plan: ClausePlan,
    payload: Phase1RegimeBPayload,
    local_nodes: Mapping[str, WitnessNode],
) -> dict[str, frozenset[str]]:
    """Determine structural anchor terminal groups T_c to cover for candidate a_i."""
    groups: dict[str, frozenset[str]] = {}

    # 1. Explicit anchor_clause_nodes from Phase 1.
    for cid, anchor_eids in sorted(payload.anchor_clause_nodes.items()):
        if (
            cand.clause_satisfaction_mask
            and cid in cand.clause_satisfaction_mask
            and not cand.clause_satisfaction_mask[cid]
        ):
            continue
        present = frozenset(e for e in anchor_eids if e in local_nodes)
        if present:
            groups[cid] = present

    # 2. Pinned EntityRefs on ClausePlan clauses if not already mapped.
    eid_by_did = {str(n.domain_id): n.element_id for n in local_nodes.values()}
    for clause in clause_plan.clauses:
        if clause.clause_id in groups or not clause.pinned_entities:
            continue
        if (
            cand.clause_satisfaction_mask
            and clause.clause_id in cand.clause_satisfaction_mask
            and not cand.clause_satisfaction_mask[clause.clause_id]
        ):
            continue
        pinned_eids: set[str] = set()
        for ref in clause.pinned_entities:
            if ref.element_id and ref.element_id in local_nodes:
                pinned_eids.add(ref.element_id)
            elif str(ref.domain_id) in eid_by_did:
                pinned_eids.add(eid_by_did[str(ref.domain_id)])
        if pinned_eids:
            groups[clause.clause_id] = frozenset(pinned_eids)

    # 3. Fallback: supporting_node_ids (excluding candidate itself) when no anchors explicitly set.
    if not groups and cand.supporting_node_ids:
        other_support = frozenset(
            nid
            for nid in cand.supporting_node_ids
            if nid in local_nodes and nid != cand.element_id
        )
        if other_support:
            struct_cid = next(
                (
                    c.clause_id
                    for c in clause_plan.clauses
                    if c.type in (ClauseType.STRUCTURAL_REL, ClauseType.ANCHOR_ENTITY)
                ),
                clause_plan.clauses[0].clause_id,
            )
            groups[struct_cid] = other_support

    return groups


def _reserve_window_slots(
    ranked: Sequence[RankedCandidate], reserved_order: Mapping[str, int], m: int
) -> tuple[RankedCandidate, ...]:
    """Put reserved candidates inside the first `m` (the Tier-2 window).

    Reserved candidates already in the window keep their place; the others (by search rank)
    replace the window's last non-reserved candidates, which move just after the window.
    """
    window = list(ranked[:m])
    outside = sorted(
        (c for c in ranked[m:] if c.element_id in reserved_order),
        key=lambda c: reserved_order[c.element_id],
    )
    if not outside:
        return tuple(ranked)
    slots = max(0, m - sum(c.element_id in reserved_order for c in window))
    moved_in = outside[:slots]
    displaced: list[RankedCandidate] = []
    for _ in range(len(moved_in)):
        idx = max(i for i, c in enumerate(window) if c.element_id not in reserved_order)
        displaced.insert(0, window.pop(idx))
    moved = {c.element_id for c in moved_in}
    rest = [c for c in ranked[m:] if c.element_id not in moved]
    order = [*window, *moved_in, *displaced, *rest]
    return tuple(c.model_copy(update={"rank": i}) for i, c in enumerate(order, start=1))


def close_regime_b_offline_with_audit(
    *,
    trace_id: str,
    db_snapshot_id: str,
    clause_plan: ClausePlan,
    phase1: Phase1RegimeBPayload | Phase1RegimeBPool,
    mode: WitnessClosureMode = "fine_grained",
    top_k: int = 25,
    max_hops: int = 3,
    exact_node_limit: int = 50,
    rank_config: WitnessRankConfig | None = None,
    rerank_mode: WitnessRerankMode = WitnessRerankMode.TIER1_DETERMINISTIC,
    query: str = "",
    tier2_backend: ListwiseRerankerBackend | None = None,
    replayed_tier2_verdict: WitnessRankTier2Verdict | None = None,
    tier2_describe: Callable[[Sequence[str]], Mapping[str, str]] | None = None,
    identity_props: frozenset[str] = DEFAULT_IDENTITY_PROPS,
    soft_score_evaluator: SoftScoreEvaluator | None = None,
    completion_status: CompletionStatus | None = None,
    reserved_eids: Sequence[str] = (),
    post_rank: Callable[[tuple[RankedCandidate, ...]], tuple[RankedCandidate, ...]] | None = None,
) -> tuple[WitnessArtifact, MinimalityAuditReport]:
    """Phase 2 Regime B closure returning the artifact and its detailed spec-based audit.

    `reserved_eids` (question_search_k) are candidates without clause evidence that keep a
    place in the top_k slice and, with a Tier-2 reranker, in the last slots of its window.
    `post_rank` may reorder the final ranking; the witness and its audit follow the new order.
    """
    payload = (
        phase1
        if isinstance(phase1, Phase1RegimeBPayload)
        else Phase1RegimeBPayload.from_trace_pool(phase1)
    )

    nodes_by_eid: dict[str, WitnessNode] = {
        n.element_id: n for n in payload.pool_nodes
    }
    edges_by_eid: dict[str, WitnessEdge] = {
        e.edge_id: e for e in payload.pool_edges
    }
    all_referenced_props = frozenset(
        p for props in payload.clause_prop_map.values() for p in props
    )
    allowed_node_props = identity_props | all_referenced_props

    # Pre-sort candidates deterministically before slicing top_k.
    reserved_order = {eid: i for i, eid in enumerate(dict.fromkeys(reserved_eids))}
    presorted = sorted(
        payload.candidates,
        key=lambda c: (
            -float(c.structural_score),
            -float(c.identity_score),
            -float(c.context_score),
            str(c.domain_id),
            c.element_id,
        ),
    )
    reserved_cands = sorted(
        (c for c in presorted if c.element_id in reserved_order),
        key=lambda c: reserved_order[c.element_id],
    )[:top_k]
    ordered_candidates = [
        c for c in presorted if c.element_id not in reserved_order
    ][: top_k - len(reserved_cands)] + reserved_cands

    witness_slices: dict[str, WitnessSubgraph] = {}
    # Per-candidate clause specification (terminal groups from Phase 1), used by the audit to
    # verify W*(a) independently of the solver/pruner that produced it.
    required_groups_by_cand: dict[str, dict[str, frozenset[str]]] = {}
    all_anchor_eids: set[str] = set()
    for eids in payload.anchor_clause_nodes.values():
        all_anchor_eids.update(eids)
    for clause in clause_plan.clauses:
        for ref in clause.pinned_entities:
            if ref.element_id:
                all_anchor_eids.add(ref.element_id)

    for cand in ordered_candidates:
        if mode == "full_trace":
            witness_slices[cand.element_id] = _project_subgraph(
                node_eids=list(nodes_by_eid.keys()),
                edge_ids=list(edges_by_eid.keys()),
                nodes_by_eid=nodes_by_eid,
                edges_by_eid=edges_by_eid,
                mode="full_trace",
                allowed_node_props=allowed_node_props,
                referenced_props=all_referenced_props,
            )
            continue

        local_nodes, local_edges = _extract_r_hop_local_graph(
            root_eid=cand.element_id,
            nodes_by_eid=nodes_by_eid,
            edges_by_eid=edges_by_eid,
            max_hops=max_hops,
            extra_seed_nodes=cand.supporting_node_ids,
        )
        terminal_groups = _infer_terminal_groups_for_candidate(
            cand=cand,
            clause_plan=clause_plan,
            payload=payload,
            local_nodes=local_nodes,
        )
        for tset in terminal_groups.values():
            all_anchor_eids.update(tset)

        if len(local_nodes) <= exact_node_limit:
            covered_eids = _solve_exact_branch_and_bound(
                root_eid=cand.element_id,
                terminal_groups=terminal_groups,
                local_nodes=local_nodes,
                local_edges=local_edges,
                edge_costs=payload.edge_costs,
            )
        else:
            covered_eids = _solve_igraph_steiner_fallback(
                root_eid=cand.element_id,
                terminal_groups=terminal_groups,
                local_nodes=local_nodes,
                local_edges=local_edges,
                edge_costs=payload.edge_costs,
            )

        # Determine which terminal groups were actually covered by covered_eids.
        covered_edges_list = [
            edges_by_eid[eid] for eid in covered_eids if eid in edges_by_eid
        ]
        reachable_initial = _connected_nodes_from(cand.element_id, covered_edges_list)
        covered_groups = {
            cid: tset
            for cid, tset in terminal_groups.items()
            if reachable_initial & tset
        }
        # Only soft support that the selected edges actually reach can be preserved; requiring
        # an unreachable group would veto every removal and silently disable pruning.
        soft_required_reachable = {
            cid: req
            for cid, req in payload.soft_required_nodes.items()
            if cid in payload.soft_thresholds and req and reachable_initial & set(req)
        }
        required_groups_by_cand[cand.element_id] = {
            **covered_groups,
            **{f"soft:{cid}": frozenset(req) for cid, req in soft_required_reachable.items()},
        }

        pruned_nodes, pruned_edges = _leave_one_out_prune(
            root_eid=cand.element_id,
            candidate_rec=cand,
            selected_edge_ids=covered_eids,
            covered_terminal_groups=covered_groups,
            local_nodes=local_nodes,
            edges_by_eid=edges_by_eid,
            edge_costs=payload.edge_costs,
            edge_relevance=payload.edge_relevance,
            soft_thresholds=payload.soft_thresholds,
            soft_required_nodes=soft_required_reachable,
            soft_score_evaluator=soft_score_evaluator,
        )

        witness_slices[cand.element_id] = _project_subgraph(
            node_eids=sorted(pruned_nodes),
            edge_ids=sorted(pruned_edges),
            nodes_by_eid=nodes_by_eid,
            edges_by_eid=edges_by_eid,
            mode=mode,
            allowed_node_props=allowed_node_props,
            referenced_props=all_referenced_props,
        )

    # Rank candidates via Two-Tier WitnessRank.
    tier1_ranked, _ = rank_candidates_tier1(
        candidates=ordered_candidates,
        witness_slices=witness_slices,
        clause_plan=clause_plan,
        config=rank_config,
    )

    final_ranked: tuple[RankedCandidate, ...] = tier1_ranked
    if rerank_mode == WitnessRerankMode.LLM_LISTWISE and (
        replayed_tier2_verdict is not None or tier2_backend is not None
    ):
        if reserved_order:
            tier1_ranked = _reserve_window_slots(
                tier1_ranked, reserved_order, (rank_config or WitnessRankConfig()).top_m
            )
        final_ranked, _ = apply_tier2_listwise_rerank(
            query=query,
            tier1_candidates=tier1_ranked,
            backend=tier2_backend,
            replayed_verdict=replayed_tier2_verdict,
            config=rank_config,
            describe=tier2_describe,
            clause_descriptions={c.clause_id: c.description for c in clause_plan.clauses},
        )

    added_top = False
    if post_rank is not None:
        final_ranked = post_rank(final_ranked)
        top = final_ranked[0] if final_ranked else None
        if mode != "full_trace" and top and top.element_id not in required_groups_by_cand:
            # A node the hook added: it has no clause evidence, only the edges of its own slice,
            # so the audit asks that each other node there stays connected to it.
            added_top = True
            named = top.witness_slice.node_element_ids() - {top.element_id}
            all_anchor_eids |= named
            required_groups_by_cand[top.element_id] = {
                f"evidence:{eid}": frozenset({eid}) for eid in sorted(named)
            }

    # Overall witness_subgraph: top-ranked candidate's minimal witness W*(a_1) (Proposition 3),
    # or full G_pool in `full_trace` ablation mode.
    if mode == "full_trace":
        overall_witness = _project_subgraph(
            node_eids=list(nodes_by_eid.keys()),
            edge_ids=list(edges_by_eid.keys()),
            nodes_by_eid=nodes_by_eid,
            edges_by_eid=edges_by_eid,
            mode="full_trace",
            allowed_node_props=allowed_node_props,
            referenced_props=all_referenced_props,
        )
    elif final_ranked:
        overall_witness = final_ranked[0].witness_slice
    else:
        overall_witness = WitnessSubgraph()

    # Build positive bindings for top-1 witness_subgraph.
    positive_bindings: list[PositiveBinding] = []
    pos_clauses = [
        c
        for c in clause_plan.clauses
        if c.mode == ClauseMode.HARD
        and c.type
        in (
            ClauseType.ANCHOR_ENTITY,
            ClauseType.STRUCTURAL_REL,
            ClauseType.ATTRIBUTE_PREDICATE,
        )
    ]
    w_nids = tuple(n.element_id for n in overall_witness.nodes)
    w_eids = tuple(e.edge_id for e in overall_witness.edges)
    present_props = {k for n in overall_witness.nodes for k in n.projected_props} | {
        k for e in overall_witness.edges for k in e.projected_props
    }
    if pos_clauses and (w_nids or w_eids) and not added_top:
        for clause in pos_clauses:
            c_props = tuple(
                sorted(
                    p
                    for p in payload.clause_prop_map.get(
                        clause.clause_id, tuple(all_referenced_props)
                    )
                    if p in present_props
                )
            )
            positive_bindings.append(
                PositiveBinding(
                    clause_id=clause.clause_id,
                    node_element_ids=w_nids,
                    edge_ids=w_eids,
                    referenced_props=c_props,
                )
            )

    # Deduplicate any absence certificates deterministically.
    seen_abs: set[tuple[str, str, str, str, str | None]] = set()
    norm_abs: list[AbsenceCertificate] = []
    for cert in sorted(
        payload.absence_certificates,
        key=lambda c: (
            c.clause_id,
            str(c.subject_domain_id),
            c.subject_element_id,
            c.forbidden_rel,
            c.direction,
            c.forbidden_target_label or "",
        ),
    ):
        akey = (
            cert.clause_id,
            cert.subject_element_id,
            cert.forbidden_rel,
            cert.direction,
            cert.forbidden_target_label,
        )
        if akey not in seen_abs:
            seen_abs.add(akey)
            norm_abs.append(cert)

    clause_proofs = ClauseProofs(
        positive_bindings=tuple(positive_bindings),
        absence_certificates=tuple(norm_abs),
    )

    trace_node_count = max(
        len(set(payload.trace_node_ids) | set(nodes_by_eid.keys())),
        len(overall_witness.nodes),
    )
    trace_edge_count = max(
        len(set(payload.trace_edge_ids) | set(edges_by_eid.keys())),
        len(overall_witness.edges),
    )

    audit_report = audit_witness_minimality(
        witness_subgraph=overall_witness,
        clause_plan=clause_plan,
        clause_proofs=clause_proofs,
        ranked_candidates=final_ranked,
        phase1_pool=payload.to_trace_pool(),
        trace_nodes=trace_node_count,
        trace_edges=trace_edge_count,
        identity_props=identity_props,
        soft_score_evaluator=soft_score_evaluator,
        anchor_element_ids=frozenset(all_anchor_eids),
        allow_multiple_derivations=(mode == "full_trace"),
        allow_unreferenced_props=(mode in ("coarse", "full_trace")),
        allow_non_minimal_slices=(mode == "full_trace"),
        witness_root=(
            final_ranked[0].element_id if final_ranked and mode != "full_trace" else None
        ),
        required_terminal_groups=(
            required_groups_by_cand.get(final_ranked[0].element_id, {})
            if final_ranked and mode != "full_trace"
            else None
        ),
    )

    eff_status = completion_status
    if eff_status is None:
        eff_status = (
            CompletionStatus.VERIFIED_COMPLETE
            if final_ranked
            else CompletionStatus.EMPTY_VERIFIED
        )

    final_proofs = clause_proofs
    if (
        eff_status
        in (CompletionStatus.PARTIAL_BUDGET_EXHAUSTED, CompletionStatus.PARTIAL_RELAXED)
        and not final_proofs.unverified_clauses
    ):
        unverified = tuple(
            c.clause_id for c in clause_plan.clauses if c.status != ClauseStatus.GROUNDED
        ) or (clause_plan.clauses[0].clause_id,)
        final_proofs = final_proofs.model_copy(update={"unverified_clauses": unverified})

    artifact = WitnessArtifact(
        trace_id=trace_id,
        db_snapshot_id=db_snapshot_id,
        output_mode=OutputMode.RANKED_ENTITIES,
        regime=Regime.REGIME_B,
        completion_status=eff_status,
        witness_subgraph=overall_witness,
        clause_proofs=final_proofs,
        ranked_candidates=final_ranked,
        minimality_audit=audit_report.to_contract_audit(),
    )
    return artifact, audit_report


def close_regime_b_offline(
    *,
    trace_id: str,
    db_snapshot_id: str,
    clause_plan: ClausePlan,
    phase1: Phase1RegimeBPayload | Phase1RegimeBPool,
    mode: WitnessClosureMode = "fine_grained",
    top_k: int = 25,
    max_hops: int = 3,
    exact_node_limit: int = 50,
    rank_config: WitnessRankConfig | None = None,
    rerank_mode: WitnessRerankMode = WitnessRerankMode.TIER1_DETERMINISTIC,
    query: str = "",
    tier2_backend: ListwiseRerankerBackend | None = None,
    replayed_tier2_verdict: WitnessRankTier2Verdict | None = None,
    tier2_describe: Callable[[Sequence[str]], Mapping[str, str]] | None = None,
    identity_props: frozenset[str] = DEFAULT_IDENTITY_PROPS,
    soft_score_evaluator: SoftScoreEvaluator | None = None,
    completion_status: CompletionStatus | None = None,
) -> WitnessArtifact:
    """Phase 2 Regime B offline witness closure + WitnessRank (0 Neo4j, bit-identical)."""
    artifact, _ = close_regime_b_offline_with_audit(
        trace_id=trace_id,
        db_snapshot_id=db_snapshot_id,
        clause_plan=clause_plan,
        phase1=phase1,
        mode=mode,
        top_k=top_k,
        max_hops=max_hops,
        exact_node_limit=exact_node_limit,
        rank_config=rank_config,
        rerank_mode=rerank_mode,
        query=query,
        tier2_backend=tier2_backend,
        replayed_tier2_verdict=replayed_tier2_verdict,
        tier2_describe=tier2_describe,
        identity_props=identity_props,
        soft_score_evaluator=soft_score_evaluator,
        completion_status=completion_status,
    )
    return artifact
