"""Pure-Python / igraph Prize-Collecting Steiner Tree (PCST) witness baseline (R10, R13, KTD1).

Provides a 100% deterministic, zero-C++-extension PCST approximation with canonical tie-breaking
for offline ablation comparisons (`Full Trace` vs `PCST` vs `Coarse` vs `Fine-Grained Witness`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

import igraph as ig

from witness_rag.contracts.witness import WitnessEdge, WitnessNode, WitnessSubgraph


def _canonical_node_key(node: WitnessNode) -> tuple[str, str]:
    return (str(node.domain_id), node.element_id)


def _canonical_edge_key(
    edge: WitnessEdge,
    nodes_by_eid: Mapping[str, WitnessNode],
) -> tuple[str, str, str, str]:
    src_node = nodes_by_eid.get(edge.src)
    dst_node = nodes_by_eid.get(edge.tgt)
    src_did = str(src_node.domain_id) if src_node is not None else edge.src
    dst_did = str(dst_node.domain_id) if dst_node is not None else edge.tgt
    return (src_did, edge.rel_type, dst_did, edge.edge_id)


def build_pcst_witness(
    *,
    nodes: Sequence[WitnessNode],
    edges: Sequence[WitnessEdge],
    node_prizes: Mapping[str, float],
    edge_costs: Mapping[str, float] | None = None,
    root_element_id: str | None = None,
    default_edge_cost: float = 0.5,
) -> WitnessSubgraph:
    """Build a deterministic connected Prize-Collecting Steiner Tree subgraph using igraph.

    Objective maximized over connected tree T = (V_T, E_T):
        sum_{v in V_T} prize(v) - sum_{e in E_T} cost(e)

    All graph indexing, shortest-path selection, MST extraction, and GW-style leaf pruning
    use strict canonical ordering `(domain_id, rel_type, edge_id)` for bit-identical replay.
    """
    if not nodes:
        return WitnessSubgraph()

    # Deduplicate and canonically order nodes.
    node_map: dict[str, WitnessNode] = {}
    for n in nodes:
        prev = node_map.get(n.element_id)
        if prev is None or len(n.projected_props) > len(prev.projected_props):
            node_map[n.element_id] = n

    sorted_nodes = sorted(node_map.values(), key=_canonical_node_key)
    idx_by_eid: dict[str, int] = {
        n.element_id: idx for idx, n in enumerate(sorted_nodes)
    }
    n_verts = len(sorted_nodes)

    # Deduplicate and canonically order edges with both endpoints present.
    edge_map: dict[str, WitnessEdge] = {}
    for e in edges:
        if e.src in idx_by_eid and e.tgt in idx_by_eid and e.edge_id not in edge_map:
            edge_map[e.edge_id] = e
    sorted_edges = sorted(
        edge_map.values(),
        key=lambda e: _canonical_edge_key(e, node_map),
    )

    prizes: list[float] = [
        max(0.0, float(node_prizes.get(n.element_id, 0.0))) for n in sorted_nodes
    ]
    positive_indices = [i for i, p in enumerate(prizes) if p > 0.0]

    # Choose deterministic root vertex.
    if root_element_id is not None and root_element_id in idx_by_eid:
        root_idx = idx_by_eid[root_element_id]
    elif positive_indices:
        root_idx = min(
            positive_indices,
            key=lambda i: (-prizes[i], _canonical_node_key(sorted_nodes[i])),
        )
    else:
        return WitnessSubgraph()

    if not sorted_edges or (len(positive_indices) <= 1 and root_idx in positive_indices):
        return WitnessSubgraph(nodes=(sorted_nodes[root_idx],), edges=())

    # Build deterministic undirected igraph with tiny canonical tie-break epsilon on weights
    # so shortest-path and MST selections never depend on arbitrary internal tie order.
    g = ig.Graph(n=n_verts, directed=False)
    ig_edges: list[tuple[int, int]] = []
    raw_costs: list[float] = []
    perturbed_costs: list[float] = []
    for e_idx, e in enumerate(sorted_edges):
        u = idx_by_eid[e.src]
        v = idx_by_eid[e.tgt]
        ig_edges.append((u, v))
        c = max(1e-6, float((edge_costs or {}).get(e.edge_id, default_edge_cost)))
        raw_costs.append(c)
        perturbed_costs.append(c + (e_idx + 1) * 1e-11)
    g.add_edges(ig_edges)

    # Greedily grow connected prize-collecting tree from root_idx.
    tree_nodes: set[int] = {root_idx}
    tree_edge_indices: set[int] = set()
    remaining_terminals: set[int] = set(positive_indices) - tree_nodes

    while remaining_terminals:
        best_gain = 0.0
        best_target: int | None = None
        best_path_edges: list[int] = []
        best_path_nodes: list[int] = []

        # Evaluate shortest path from every current tree vertex to every remaining terminal.
        sorted_tree = sorted(tree_nodes)
        sorted_rem = sorted(remaining_terminals)
        dist_matrix = cast(
            list[list[float]],
            g.distances(source=sorted_tree, target=sorted_rem, weights=perturbed_costs),
        )

        # For each remaining terminal, find its closest attachment vertex in tree_nodes.
        for t_col, target_v in enumerate(sorted_rem):
            best_dist = float("inf")
            best_src: int | None = None
            for s_row, src_v in enumerate(sorted_tree):
                d = dist_matrix[s_row][t_col]
                if d < best_dist - 1e-12 or (
                    abs(d - best_dist) <= 1e-12
                    and (best_src is None or src_v < best_src)
                ):
                    best_dist = d
                    best_src = src_v

            if best_src is None or best_dist == float("inf"):
                continue

            epaths = cast(
                list[list[int]],
                g.get_shortest_paths(
                    best_src,
                    to=target_v,
                    weights=perturbed_costs,
                    output="epath",
                ),
            )
            if not epaths or not epaths[0]:
                continue
            epath = epaths[0]
            new_edges = [ei for ei in epath if ei not in tree_edge_indices]
            path_verts: set[int] = {best_src, target_v}
            for ei in new_edges:
                u, v = ig_edges[ei]
                path_verts.add(u)
                path_verts.add(v)
            new_verts = sorted(path_verts - tree_nodes)
            added_prize = sum(prizes[v] for v in new_verts)
            added_cost = sum(raw_costs[ei] for ei in new_edges)
            net_gain = added_prize - added_cost

            if net_gain > best_gain + 1e-12 or (
                net_gain > 1e-12
                and abs(net_gain - best_gain) <= 1e-12
                and (
                    best_target is None
                    or _canonical_node_key(sorted_nodes[target_v])
                    < _canonical_node_key(sorted_nodes[best_target])
                )
            ):
                best_gain = net_gain
                best_target = target_v
                best_path_edges = new_edges
                best_path_nodes = new_verts

        if best_target is None or best_gain <= 1e-12:
            break

        tree_nodes.update(best_path_nodes)
        tree_edge_indices.update(best_path_edges)
        remaining_terminals -= tree_nodes

    # Extract MST over selected subgraph to guarantee a cycle-free tree.
    if len(tree_edge_indices) > 1:
        sub_nodes = sorted(tree_nodes)
        sub_idx = {v: i for i, v in enumerate(sub_nodes)}
        sub_edge_orig = sorted(tree_edge_indices)
        sub_g = ig.Graph(n=len(sub_nodes), directed=False)
        sub_g.add_edges(
            [(sub_idx[ig_edges[ei][0]], sub_idx[ig_edges[ei][1]]) for ei in sub_edge_orig]
        )
        sub_weights = [perturbed_costs[ei] for ei in sub_edge_orig]
        mst = sub_g.spanning_tree(weights=sub_weights, return_tree=False)
        tree_edge_indices = {sub_edge_orig[i] for i in cast(list[int], mst)}

    # Strong GW leaf-pruning: iteratively prune any non-root leaf v with prize(v) <= cost(e).
    changed = True
    while changed:
        changed = False
        incident: dict[int, list[int]] = {v: [] for v in tree_nodes}
        for ei in sorted(tree_edge_indices):
            u, v = ig_edges[ei]
            if u in incident and v in incident:
                incident[u].append(ei)
                incident[v].append(ei)
        leaves = [
            v
            for v in sorted(tree_nodes)
            if v != root_idx and len(incident[v]) == 1
        ]
        for leaf in leaves:
            ei = incident[leaf][0]
            if prizes[leaf] <= raw_costs[ei] + 1e-12:
                tree_edge_indices.discard(ei)
                tree_nodes.discard(leaf)
                changed = True
                break

    final_nodes = tuple(sorted((sorted_nodes[v] for v in tree_nodes), key=_canonical_node_key))
    final_edges = tuple(
        sorted(
            (sorted_edges[ei] for ei in tree_edge_indices),
            key=lambda e: _canonical_edge_key(e, node_map),
        )
    )
    return WitnessSubgraph(nodes=final_nodes, edges=final_edges)
