"""Fill in the variable names a model left out of `hops` (round 11, docs/round11_notes.md §4).

A hop is `(src_var)-[rel_var:rel_type]-(dst_var)`. `rel_var` and `dst_var` are fresh names, but
`src_var` says where the hop starts, and the order of the hops does not: `playsFor`, then
`partOfLeague` is a chain from a Player and a star from a Club. So a missing `src_var` is filled
only when the graph schema leaves exactly one earlier node the hop can start from; otherwise the
plan is returned unchanged and the schema validation asks the model, as before.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from witness_rag.neo4j.schema_registry import SchemaRepairError, SchemaSymbolRegistry

# chain: every filled hop starts where the previous one ended. schema: also at an earlier node.
HopVarMode = Literal["off", "chain", "schema"]

_VARS = ("src_var", "rel_var", "dst_var")


def _other_ends(
    registry: SchemaSymbolRegistry, hop: Mapping[str, Any], start_labels: frozenset[str]
) -> frozenset[str]:
    """Labels at the far end of `hop` when it starts at one of `start_labels` (either direction:
    models get it wrong, and the AST repairs correct it later). Empty = the schema forbids it."""
    label = hop.get("dst_label")
    if label is not None and not isinstance(label, str):
        return frozenset()
    try:
        triples = registry.triples_for_rel(hop["rel_type"])
        wanted = registry.resolve_label(label) if label else None
    except SchemaRepairError:
        return frozenset()
    ends = {t.dst_label for t in triples if t.src_label in start_labels}
    ends |= {t.src_label for t in triples if t.dst_label in start_labels}
    return frozenset(e for e in ends if wanted is None or e == wanted)


def _referenced_vars(plan: Mapping[str, Any]) -> set[str]:
    """Variables the rest of the plan names (`x` of `x.prop`, target / aggregate / absence)."""
    names: list[Any] = [plan.get("agg_var")]
    if plan.get("target_var") != "n0":  # the schema default, unbound when the root is renamed
        names.append(plan.get("target_var"))
    fields: list[Any] = [plan.get("sort_by")]
    for key in ("return_fields", "group_by"):
        if isinstance(plan.get(key), list | tuple):
            fields.extend(plan[key])
    names.extend(f.split(".", 1)[0] for f in fields if isinstance(f, str) and "." in f)
    if isinstance(plan.get("absence_constraints"), list | tuple):
        names.extend(a.get("src_var") for a in plan["absence_constraints"]
                     if isinstance(a, Mapping))
    return {n for n in names if isinstance(n, str) and n}


def fill_hop_vars(
    plan: Mapping[str, Any], registry: SchemaSymbolRegistry, *, mode: HopVarMode
) -> tuple[dict[str, Any], int]:
    """`plan` with every missing hop variable filled, and how many were; all or nothing."""
    unchanged = dict(plan), 0
    raw_hops = plan.get("hops")
    root_var, root_label = plan.get("root_var") or "n0", plan.get("root_label")
    if mode == "off" or not isinstance(raw_hops, list | tuple) or not raw_hops:
        return unchanged
    if not isinstance(root_var, str) or not isinstance(root_label, str):
        return unchanged
    if not all(isinstance(h, Mapping) and isinstance(h.get("rel_type"), str) for h in raw_hops):
        return unchanged
    hops = [dict(h) for h in raw_hops]
    missing = sum(not h.get(v) for h in hops for v in _VARS)
    if not missing:
        return unchanged

    given = {root_var} | {h[v] for h in hops for v in _VARS if isinstance(h.get(v), str) and h[v]}
    fresh: set[str] = set()
    for i, hop in enumerate(hops, start=1):
        for key, name in (("rel_var", f"r{i}"), ("dst_var", f"n{i}")):
            if not hop.get(key):
                hop[key] = name
                fresh.add(name)
    if fresh & given:
        return unchanged
    unbound = _referenced_vars(plan) - given - fresh
    if unbound:
        # `target_var: "p"` with one unnamed hop end: that end is `p`. Longer paths: no guess.
        if len(unbound) > 1 or len(hops) > 1 or raw_hops[0].get("dst_var"):
            return unchanged
        hops[0]["dst_var"] = unbound.pop()

    try:
        nodes = {root_var: frozenset({registry.resolve_label(root_label)})}
    except SchemaRepairError:
        return unchanged
    previous = root_var
    for i, hop in enumerate(hops):
        if not hop.get("src_var"):
            starts = [root_var] if plan.get("match_any") else list(nodes)
            if i > 0:
                starts = [v for v in starts if _other_ends(registry, hop, nodes[v])]
                if len(starts) != 1 or (mode == "chain" and starts[0] != previous):
                    return unchanged
            hop["src_var"] = starts[0]
        if not isinstance(hop["src_var"], str) or not isinstance(hop["dst_var"], str):
            return unchanged
        ends = _other_ends(registry, hop, nodes.get(hop["src_var"], frozenset()))
        nodes.setdefault(hop["dst_var"], ends)
        previous = hop["dst_var"]
    return {**plan, "hops": hops}, missing
