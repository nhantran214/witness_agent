"""Schema-driven AST repairs for AGGREGATE_PROJECT (no database access).

Phase-A traces show the 14B model almost never recovers from a schema error message
(UNKNOWN_REL_TYPE: 1 of 14 trajectories, DEGENERATE_AGGREGATION: 1 of 11), yet the intent of
the failing AST is usually unambiguous from the schema. These rewrites map that intent onto the
schema before compiling, each leaving a note so the trace and the model see what changed:

- attribute hops: `(a)-[:number_of_injuries]->(x)` reads a property of `a`, not a relationship;
- relationship filters: `a.occursIn = 'Canada'` is a hop to the Country named 'Canada';
- `agg_prop='v.p'` is `agg_var='v', agg_prop='p'`;
- degenerate aggregates (compile error): COUNT of a relationship per group becomes COUNT of an
  OPTIONAL hop's endpoints; COUNT of an anchored variable per group counts an unfiltered twin
  hop; MIN/MAX/SUM/AVG of a node's own property per node is that property.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from witness_rag.compiler.ast_compiler import (
    AggregatePlanSpec,
    PropertyFilter,
    TraversalHopSpec,
)
from witness_rag.neo4j.schema_registry import SchemaRepairError, SchemaSymbolRegistry

_Direction = Literal["AUTO", "OUT", "IN", "BOTH"]
_IDENTITY_PROPS = frozenset({"name"})


def _try_label(registry: SchemaSymbolRegistry, name: str | None) -> str | None:
    if not name:
        return None
    try:
        return registry.resolve_label(name)
    except SchemaRepairError:
        return None


def _rel_ends(
    registry: SchemaSymbolRegistry, rel: str, label: str
) -> set[tuple[str, _Direction]]:
    """(other label, direction) for each schema triple of `rel` touching `label`."""
    out: set[tuple[str, _Direction]] = {
        (t.dst_label, "OUT") for t in registry.triples_for_rel(rel, src_label=label)
    }
    out |= {(t.src_label, "IN") for t in registry.triples_for_rel(rel, dst_label=label)}
    return out


def _try_rel(registry: SchemaSymbolRegistry, name: str) -> str | None:
    try:
        return registry.resolve_rel(name)
    except SchemaRepairError:
        return None


def _var_labels(spec: AggregatePlanSpec, registry: SchemaSymbolRegistry) -> dict[str, str]:
    out: dict[str, str] = {}
    root = _try_label(registry, spec.root_label)
    if root:
        out[spec.root_var] = root
    for hop in spec.hops:
        lbl = _try_label(registry, hop.dst_label)
        if lbl:
            out.setdefault(hop.dst_var, lbl)
    return out


def _fresh(taken: set[str], stem: str) -> str:
    n = 0
    while f"{stem}{n}" in taken:
        n += 1
    name = f"{stem}{n}"
    taken.add(name)
    return name


def _all_vars(spec: AggregatePlanSpec) -> set[str]:
    out = {spec.root_var, spec.target_var}
    for hop in spec.hops:
        out |= {hop.src_var, hop.dst_var, hop.rel_var}
    return out


def _add_node_filters(
    spec: AggregatePlanSpec,
    hops: list[TraversalHopSpec],
    var: str,
    filters: list[PropertyFilter],
) -> tuple[tuple[PropertyFilter, ...], list[TraversalHopSpec]]:
    """Attach node filters to `var` (root or the hop that binds it)."""
    if not filters:
        return spec.root_filters, hops
    if var == spec.root_var:
        return (*spec.root_filters, *filters), hops
    for idx, hop in enumerate(hops):
        if hop.dst_var == var:
            hops[idx] = hop.model_copy(update={"dst_filters": (*hop.dst_filters, *filters)})
            break
    return spec.root_filters, hops


def fold_attribute_hops(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """Drop hops whose rel_type is no relationship and that read an attribute of their source
    (rel_type is a source property, or the destination label is the source's or unknown)."""
    labels = _var_labels(spec, registry)
    all_vars = _all_vars(spec)
    folded: dict[str, tuple[str, str | None]] = {}
    notes: list[str] = []
    kept: list[TraversalHopSpec] = []
    moved: dict[str, list[PropertyFilter]] = {}
    for hop in spec.hops:
        src = folded[hop.src_var][0] if hop.src_var in folded else hop.src_var
        if src != hop.src_var:
            hop = hop.model_copy(update={"src_var": src})
        if _try_rel(registry, hop.rel_type) is not None:
            kept.append(hop)
            continue
        src_label = labels.get(src)
        if src_label is None:
            kept.append(hop)
            continue
        dst_label = _try_label(registry, hop.dst_label)
        attr = hop.rel_type if registry.label_has_property(src_label, hop.rel_type) else None
        if not (attr or dst_label is None or dst_label == src_label):
            kept.append(hop)
            continue
        folded[hop.dst_var] = (src, attr)
        for f in (*hop.dst_filters, *hop.edge_filters):
            prop = f.prop if registry.label_has_property(src_label, f.prop) else attr
            if prop is None or (isinstance(f.value, str) and f.value in all_vars):
                notes.append(
                    f"[AST_REPAIR] dropped filter {f.prop} {f.op} {f.value!r} of the "
                    f"attribute hop -[{hop.rel_type}]->: {src_label} has no such property."
                )
                continue
            moved.setdefault(src, []).append(f.model_copy(update={"prop": prop}))
        what = f"{src}.{attr}" if attr else f"properties of {src}"
        notes.append(
            f"[AST_REPAIR] '{hop.rel_type}' is not a relationship type; the hop "
            f"({src})-[{hop.rel_type}]->({hop.dst_var}) was read as {what}. Return or filter "
            "node properties directly as 'var.prop', never through a hop."
        )
    if not folded:
        return spec, ()

    def remap(ref: str | None) -> str | None:
        if ref is None:
            return None
        var, dot, prop = ref.partition(".")
        if var not in folded:
            return ref
        src, attr = folded[var]
        src_label = labels.get(src)
        if dot and src_label and registry.label_has_property(src_label, prop):
            return f"{src}.{prop}"
        if attr:
            return f"{src}.{attr}"
        return f"{src}{dot}{prop}"

    agg_var, agg_prop = spec.agg_var, spec.agg_prop
    if agg_var in folded:
        src, attr = folded[agg_var]
        src_label = labels.get(src)
        if not (agg_prop and src_label and registry.label_has_property(src_label, agg_prop)):
            agg_prop = attr
        agg_var = src
    root_filters = spec.root_filters
    for var, filters in moved.items():
        root_filters, kept = _add_node_filters(
            spec.model_copy(update={"root_filters": root_filters}), kept, var, filters
        )
    update: dict[str, Any] = {
        "hops": tuple(kept),
        "root_filters": root_filters,
        "return_fields": tuple(remap(f) or f for f in spec.return_fields),
        "group_by": tuple(remap(g) or g for g in spec.group_by),
        "sort_by": remap(spec.sort_by),
        "agg_var": agg_var,
        "agg_prop": agg_prop,
        "target_var": (
            folded[spec.target_var][0] if spec.target_var in folded else spec.target_var
        ),
    }
    return spec.model_copy(update=update), tuple(notes)


def relationship_filters_to_hops(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """A node filter on a relationship type (`a.occursIn = 'Canada'`) names the entity at the
    other end: put it as a name filter on that hop, adding the hop if the AST lacks it."""
    labels = _var_labels(spec, registry)
    taken = _all_vars(spec)
    notes: list[str] = []
    hops = list(spec.hops)
    root_filters: list[PropertyFilter] = []

    def convert(var: str, f: PropertyFilter) -> bool:
        label = labels.get(var)
        if label is None or registry.label_has_property(label, f.prop) is not False:
            return False
        rel = _try_rel(registry, f.prop)
        if rel is None or f.op not in ("=", "IN"):
            return False
        ends = _rel_ends(registry, rel, label)
        if len(ends) != 1:
            return False
        other, direction = next(iter(ends))
        name_f = PropertyFilter(prop="name", op=f.op, value=f.value)
        for idx, hop in enumerate(hops):
            if hop.src_var == var and _try_rel(registry, hop.rel_type) == rel:
                names = [g for g in hop.dst_filters if g.prop == "name"]
                if not names:
                    hops[idx] = hop.model_copy(
                        update={"dst_filters": (*hop.dst_filters, name_f)}
                    )
                notes.append(
                    f"[AST_REPAIR] {var}.{f.prop} is a relationship, not a property; "
                    f"matched it as {hop.dst_var}.name {f.op} {f.value!r} on that hop."
                )
                return True
        dst = _fresh(taken, "x")
        hops.append(TraversalHopSpec(
            src_var=var, rel_var=_fresh(taken, "rx"), dst_var=dst, rel_type=rel,
            direction=direction, src_label=label, dst_label=other, dst_filters=(name_f,),
        ))
        notes.append(
            f"[AST_REPAIR] {var}.{f.prop} is a relationship, not a property; added the hop "
            f"({var})-[:{rel}]-({dst}:{other}) with {dst}.name {f.op} {f.value!r}."
        )
        return True

    for f in spec.root_filters:
        if not convert(spec.root_var, f):
            root_filters.append(f)
    for idx in range(len(spec.hops)):
        hop = hops[idx]
        keep = [f for f in hop.dst_filters if not convert(hop.dst_var, f)]
        if len(keep) != len(hop.dst_filters):
            hops[idx] = hops[idx].model_copy(update={"dst_filters": tuple(keep)})
    if not notes:
        return spec, ()
    return (
        spec.model_copy(update={"root_filters": tuple(root_filters), "hops": tuple(hops)}),
        tuple(notes),
    )


def split_qualified_agg_prop(
    spec: AggregatePlanSpec,
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """`agg_prop='n1.name'` names both the variable and the property."""
    if not spec.agg_prop or "." not in spec.agg_prop:
        return spec, ()
    var, _, prop = spec.agg_prop.partition(".")
    if var not in _all_vars(spec) or not prop or "." in prop:
        return spec, ()
    return spec.model_copy(update={"agg_var": var, "agg_prop": prop}), (
        f"[AST_REPAIR] agg_prop {spec.agg_prop!r} read as agg_var={var!r}, agg_prop={prop!r}.",
    )


def _grouped_vars(spec: AggregatePlanSpec, bound: set[str]) -> list[str]:
    out: list[str] = []
    for gb in spec.group_by:
        var, dot, prop = gb.partition(".")
        if (dot and prop in _IDENTITY_PROPS) or (not dot and gb in bound):
            out.append(var)
    return out


def rewrite_degenerate_aggregation(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry
) -> tuple[AggregatePlanSpec, tuple[str, ...]] | None:
    """Give a DEGENERATE_AGGREGATION AST the meaning its shape implies, or None."""
    labels = _var_labels(spec, registry)
    bound = set(labels)
    grouped = _grouped_vars(spec, bound)
    if spec.agg_fn is None or not grouped:
        return None
    group_var = grouped[0]
    taken = _all_vars(spec)
    direction: _Direction
    if spec.agg_fn in ("COUNT", "COUNT_DISTINCT"):
        rel = _try_rel(registry, spec.agg_prop) if spec.agg_prop else None
        if rel is None:
            # COUNT of an anchored hop endpoint per group: count an unfiltered twin hop.
            agg_var = spec.agg_var if spec.agg_var in bound else None
            twin_of = next(
                (h for h in spec.hops
                 if h.src_var == group_var and (agg_var is None or h.dst_var == agg_var)
                 and (h.dst_filters or h.dst_entity_ref is not None)),
                None,
            )
            if twin_of is None:
                return None
            rel, direction, other = twin_of.rel_type, twin_of.direction, twin_of.dst_label
            why = (f"counting the filtered {twin_of.dst_var} gives 1 per group; counted all "
                   f"{other} via an OPTIONAL twin hop")
        else:
            label = labels.get(group_var)
            if label is None:
                return None
            ends = _rel_ends(registry, rel, label)
            if len(ends) != 1:
                return None
            other, direction = next(iter(ends))
            why = f"'{spec.agg_prop}' is a relationship; counted its endpoints per group"
        dst = _fresh(taken, "c")
        hop = TraversalHopSpec(
            src_var=group_var, rel_var=_fresh(taken, "rc"), dst_var=dst, rel_type=rel,
            direction=direction, dst_label=other, optional=True,
        )
        return spec.model_copy(update={
            "hops": (*spec.hops, hop), "agg_fn": "COUNT_DISTINCT", "agg_var": dst,
            "agg_prop": None,
        }), (f"[AST_REPAIR] {spec.agg_fn} per {group_var}: {why} ({dst}).",)

    # MIN/MAX/SUM/AVG of a node's own property per node is that property.
    var = spec.agg_var if spec.agg_var in bound else group_var
    if var != group_var or not spec.agg_prop:
        return None
    label = labels.get(var)
    if label is None or not registry.label_has_property(label, spec.agg_prop):
        return None
    col = f"{var}.{spec.agg_prop}"
    alias = spec.agg_alias
    aliases = {alias, spec.agg_var or alias}
    returns = tuple(dict.fromkeys(col if r in aliases else r for r in spec.return_fields))
    sort_by = spec.sort_by
    sort_dir = spec.sort_dir
    if sort_by in aliases or sort_by == col:
        sort_by = col
        if spec.agg_fn == "MIN":
            sort_dir = "ASC"
        elif spec.agg_fn == "MAX":
            sort_dir = "DESC"
    return spec.model_copy(update={
        "agg_fn": None, "agg_var": None, "agg_prop": None, "group_by": (),
        "return_fields": returns or (col,), "sort_by": sort_by, "sort_dir": sort_dir,
        "target_var": var,
    }), (
        f"[AST_REPAIR] {spec.agg_fn}({col}) grouped by {var} itself is just {col}; returned it "
        "without aggregation. For one overall value, remove group_by instead.",
    )


def count_of_named_entity_property(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """COUNT(n.p) over one named node (no hops, no groups) is always 0 or 1: 'how many people
    died in X' asks for the value of p itself."""
    if (
        spec.agg_fn not in ("COUNT", "COUNT_DISTINCT")
        or spec.hops
        or spec.group_by
        or not spec.agg_prop
        or spec.agg_prop in _IDENTITY_PROPS
    ):
        return spec, ()
    named = spec.root_entity_ref is not None or any(
        f.op == "=" and f.prop in _IDENTITY_PROPS for f in spec.root_filters
    )
    label = _try_label(registry, spec.root_label)
    if not named or label is None or registry.label_has_property(label, spec.agg_prop) is not True:
        return spec, ()
    col = f"{spec.root_var}.{spec.agg_prop}"
    returns = tuple(
        dict.fromkeys(
            [r for r in spec.return_fields if r.startswith(f"{spec.root_var}.")] + [col]
        )
    )
    return spec.model_copy(update={
        "agg_fn": None, "agg_var": None, "agg_prop": None, "return_fields": returns,
        "sort_by": None, "having_filters": (), "target_var": spec.root_var,
    }), (
        f"[AST_REPAIR] {spec.agg_fn}({col}) over the one named {spec.root_label} is always 1; "
        f"returned {col} itself.",
    )


_OR_RE = re.compile(r"\bor\b", re.IGNORECASE)
_AND_RE = re.compile(r"\band\b", re.IGNORECASE)


def _fold(text: str) -> str:
    return text.casefold().replace("’", "'").replace("‘", "'")


def either_or_to_match_any(
    spec: AggregatePlanSpec, question: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """Filtered root hops whose values the question joins with 'or' are alternatives.

    'attacks that either took place in France or were carried out by X' is often written as
    two filtered hops, which Cypher reads as AND. When every hop starts at the root, carries
    a value the question names, the question puts 'or' (and no 'and') between those values,
    and only root fields are returned, the hops become `match_any` alternatives.
    """
    if spec.match_any or not question or len(spec.hops) < 2:
        return spec, ()
    if any(h.src_var != spec.root_var or h.optional for h in spec.hops):
        return spec, ()
    hop_vars = {v for h in spec.hops for v in (h.dst_var, h.rel_var)}
    refs = [*spec.return_fields, *spec.group_by, spec.sort_by or "", spec.agg_var or ""]
    if any(r.split(".", 1)[0] in hop_vars for r in refs if r):
        return spec, ()
    text = _fold(question)
    spans: list[tuple[int, int]] = []
    for hop in spec.hops:
        values: list[str] = []
        for f in hop.dst_filters:
            if f.op in ("=", "IN"):
                vals = f.value if isinstance(f.value, list | tuple) else [f.value]
                values.extend(str(v) for v in vals if isinstance(v, str))
        if hop.dst_entity_ref is not None and hop.dst_entity_ref.canonical_name:
            values.append(hop.dst_entity_ref.canonical_name)
        found = [
            (text.find(_fold(v)), text.find(_fold(v)) + len(v))
            for v in values
            if v.strip() and _fold(v) in text
        ]
        if not found:
            return spec, ()
        spans.append(min(found))
    spans.sort()
    gaps = [text[a_end:b_start] for (_, a_end), (b_start, _) in zip(spans, spans[1:], strict=False)]
    if not gaps or _OR_RE.search(gaps[-1]) is None or any(_AND_RE.search(g) for g in gaps):
        return spec, ()
    return spec.model_copy(update={"match_any": True}), (
        "[AST_REPAIR] the question joins the hop values with 'or': hops "
        f"{[h.dst_var for h in spec.hops]} are alternatives (match_any), not all required.",
    )
