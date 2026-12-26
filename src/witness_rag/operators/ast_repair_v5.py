"""Round 11 (ast_repair_v5, docs/round11_notes.md §6): three data-driven AST repairs.

- `date_literals`: a DATE property compared with a string or a bare year never matches.
- `relocate_name_filter`: the filtered name belongs to another node type ("portrait" on Painting
  instead of on Genre). Used by the executor only after a query returned nothing.
- `twin_answer`: "clubs in the same league as X" written so that it returns X itself. Used by
  the executor only when the query returned rows; the answer is the other end of the pattern.

Each rule reads the AST, the schema, the graph's values and the question, never the model.
"""

from __future__ import annotations

import re
from typing import Any

from witness_rag.compiler.ast_compiler import (
    AggregatePlanSpec,
    DirectionArg,
    PropertyFilter,
    TraversalHopSpec,
)
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.ast_repair import (
    _all_vars,
    _fresh,
    _name_values,
    _rel_ends,
    _try_label,
    _try_rel,
    _var_labels,
)

_FULL_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_YEAR_RE = re.compile(r"\d{4}")
_SAME_CUE_RE = re.compile(r"\b(?:same|also|share[sd]?|sharing)\b", re.IGNORECASE)
_REVERSED: dict[DirectionArg, DirectionArg] = {
    "OUT": "IN", "IN": "OUT", "AUTO": "AUTO", "BOTH": "BOTH",
}

# ---------------------------------------------------------------------------
# C1b: dates
# ---------------------------------------------------------------------------


def _date_filters(flt: PropertyFilter) -> tuple[PropertyFilter, ...] | None:
    """`flt` on a DATE property with a real date literal; None when nothing has to change."""
    if flt.is_date or isinstance(flt.value, bool) or not isinstance(flt.value, str | int):
        return None
    text = str(flt.value).strip()

    def day(op: str, value: str) -> PropertyFilter:
        return flt.model_copy(update={"op": op, "value": value, "is_date": True})

    if flt.op not in ("=", "!=", "<", "<=", ">", ">="):
        return None
    if _FULL_DATE_RE.fullmatch(text):
        return (day(flt.op, text),)
    if not _YEAR_RE.fullmatch(text) or flt.op == "!=":
        return None
    first, last = f"{text}-01-01", f"{text}-12-31"
    if flt.op == "=":
        return day(">=", first), day("<=", last)
    return (day(flt.op, last if flt.op in (">", "<=") else first),)


def date_literals(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """Compare DATE properties with dates; a bare year becomes the matching end of that year."""
    changed: list[str] = []

    def fix(label: str | None, filters: tuple[PropertyFilter, ...]) -> tuple[PropertyFilter, ...]:
        out: list[PropertyFilter] = []
        for f in filters:
            new = None
            if label and registry.node_property_type(label, f.prop) == "DATE":
                new = _date_filters(f)
            if new:
                changed.append(f"{label}.{f.prop} {f.op} {f.value!r}")
            out.extend(new or (f,))
        return tuple(out)

    root = fix(_try_label(registry, spec.root_label), spec.root_filters)
    hops = tuple(
        h.model_copy(update={"dst_filters": fix(_try_label(registry, h.dst_label), h.dst_filters)})
        for h in spec.hops
    )
    if not changed:
        return spec, ()
    return spec.model_copy(update={"root_filters": root, "hops": hops}), (
        f"[AST_REPAIR] {', '.join(changed)}: the property is a date, compared as a date.",
    )


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _output_vars(spec: AggregatePlanSpec, bound: set[str]) -> set[str]:
    """Pattern variables that the returned columns, grouping, sorting or aggregate read."""
    refs = [*spec.return_fields, *spec.group_by, spec.sort_by or "", spec.agg_var or ""]
    return {r.split(".", 1)[0] for r in refs} & bound


def _filters_of(spec: AggregatePlanSpec, var: str) -> tuple[PropertyFilter, ...]:
    own = spec.root_filters if var == spec.root_var else ()
    return (*own, *(f for h in spec.hops if h.dst_var == var for f in h.dst_filters))


def _with_filters(
    spec: AggregatePlanSpec, var: str, filters: tuple[PropertyFilter, ...]
) -> AggregatePlanSpec:
    """Make `filters` the node filters of `var`, wherever the pattern binds it."""
    placed = var == spec.root_var
    update: dict[str, Any] = {"root_filters": filters} if placed else {}
    hops = []
    for h in spec.hops:
        if h.dst_var == var:
            h = h.model_copy(update={"dst_filters": () if placed else filters})
            placed = True
        hops.append(h)
    return spec.model_copy(update={**update, "hops": tuple(hops)})


def _is_plain_pattern(spec: AggregatePlanSpec) -> bool:
    return not (
        spec.match_any or spec.is_union_plan or spec.compare is not None
        or any(h.optional for h in spec.hops)
    )


# ---------------------------------------------------------------------------
# C1a: a name on the wrong node type
# ---------------------------------------------------------------------------


def relocate_name_filter(
    spec: AggregatePlanSpec,
    registry: SchemaSymbolRegistry,
    *,
    var: str,
    flt: PropertyFilter,
    label: str,
    value: Any,
    unique: bool = True,
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """Move the name filter `flt` of `var` to the node of type `label` that really has `value`.

    In order: a `label` variable that already has the name (the copy is dropped), the one unused
    `label` neighbour of `var`, or a new hop when the schema has a single relationship between
    the two types. Anything ambiguous leaves the spec unchanged; with `unique` False (other
    types have the name too) only the first case applies.
    """
    labels = _var_labels(spec, registry)
    here = labels.get(var)
    if here is None or here == label or not _is_plain_pattern(spec):
        return spec, ()
    moved = flt.model_copy(update={"value": value})
    kept = _with_filters(spec, var, tuple(f for f in _filters_of(spec, var) if f != flt))
    head = f"[AST_REPAIR] {value!r} names a {label}, not a {here}: "

    same_type = [v for v, lb in labels.items() if lb == label]
    if any(_name_values((moved,)) <= _name_values(_filters_of(spec, v)) for v in same_type):
        return kept, (head + f"{var} no longer has to be named so.",)
    if not unique:
        return spec, ()

    near = {h.dst_var if h.src_var == var else h.src_var
            for h in spec.hops if var in (h.src_var, h.dst_var)}
    used = _output_vars(spec, set(labels))
    free = [v for v in same_type
            if v in near and v not in used and not _name_values(_filters_of(spec, v))]
    if len(free) == 1:
        target = free[0]
        done = _with_filters(kept, target, (*_filters_of(kept, target), moved))
        return done, (head + f"moved the filter from {var} to {target}.",)
    if free:
        return spec, ()

    rels = [
        r for r in registry.rel_types
        if any(other == label for other, _ in _rel_ends(registry, r, here))
    ]
    if len(rels) != 1:
        return spec, ()
    taken = _all_vars(spec)
    hop = TraversalHopSpec(
        src_var=var, rel_var=_fresh(taken, "rn"), dst_var=_fresh(taken, "nn"),
        rel_type=rels[0], dst_label=label, dst_filters=(moved,),
    )
    return kept.model_copy(update={"hops": (*kept.hops, hop)}), (
        head + f"required {var} -[{rels[0]}]- {label} with that name instead.",
    )


# ---------------------------------------------------------------------------
# C2: the query returns the entity it was given
# ---------------------------------------------------------------------------


def _swap_output(spec: AggregatePlanSpec, old: str, new: str) -> AggregatePlanSpec:
    def ref(text: str) -> str:
        head, dot, rest = text.partition(".")
        return f"{new}{dot}{rest}" if head == old else text

    return spec.model_copy(update={
        "return_fields": tuple(ref(r) for r in spec.return_fields),
        "group_by": tuple(ref(r) for r in spec.group_by),
        "sort_by": ref(spec.sort_by) if spec.sort_by else spec.sort_by,
        "agg_var": ref(spec.agg_var) if spec.agg_var else spec.agg_var,
        "target_var": new if spec.target_var == old else spec.target_var,
    })


def _move_other_filters(spec: AggregatePlanSpec, old: str, new: str) -> AggregatePlanSpec:
    """The named entity keeps its name; other conditions describe the answer."""
    filters = _filters_of(spec, old)
    names = tuple(f for f in filters if f.prop == "name")
    rest = tuple(f for f in filters if f.prop != "name")
    if not rest:
        return spec
    have = _filters_of(spec, new)
    spec = _with_filters(spec, old, names)
    return _with_filters(spec, new, (*have, *(f for f in rest if f not in have)))


def _exclude_named(spec: AggregatePlanSpec, named: str, twin: str) -> AggregatePlanSpec:
    """Keep the named node out of an aggregate over `twin`.

    Hops of one MATCH never reuse a relationship, so the pattern cannot walk back to the named
    node; the compiler gives an aggregated leaf its own MATCH, where it can.
    """
    is_leaf = twin != spec.root_var and all(h.src_var != twin for h in spec.hops)
    if spec.agg_fn is None or not is_leaf:
        return spec
    other = tuple(
        f.model_copy(update={"op": "!="})
        for f in _filters_of(spec, named) if f.prop == "name" and f.op == "="
    )
    return _with_filters(spec, twin, (*_filters_of(spec, twin), *other[:1]))


def _links(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry, var: str
) -> set[tuple[str, str]]:
    """(neighbour variable, relationship type) of `var`."""
    return {
        (h.dst_var if h.src_var == var else h.src_var, _try_rel(registry, h.rel_type) or h.rel_type)
        for h in spec.hops
        if var in (h.src_var, h.dst_var)
    }


def _unfold_cycle(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """club - player - club {name}, with one variable for both clubs: name the second apart."""
    bound = {spec.root_var}
    for i, hop in enumerate(spec.hops):
        v = hop.dst_var
        others = [h for j, h in enumerate(spec.hops) if j != i]
        rest = spec.model_copy(update={"hops": tuple(others)})
        rel = _try_rel(registry, hop.rel_type) or hop.rel_type
        if (
            v in bound
            and _name_values(hop.dst_filters)
            and not _name_values(_filters_of(rest, v))
            and (hop.src_var, rel) in _links(rest, registry, v)
        ):
            named = _fresh(_all_vars(spec), "nn")
            hops = list(spec.hops)
            hops[i] = hop.model_copy(update={"dst_var": named})
            return spec.model_copy(update={"hops": tuple(hops)}), (
                f"[AST_REPAIR] {v} stood for both the named {hop.dst_label} and the asked-for "
                "one; they are now two nodes.",
            )
        bound.add(v)
    return spec, ()


def twin_answer(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry, question: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """'Clubs in the same league as X' asks for the other clubs, not for X.

    When everything returned belongs to one node that is fixed by its name, the answer moves to
    the unnamed node of the same type at the other end of the shared relationship. Without such
    a node it is added, provided the query returns nothing but the name it was given or the
    question says 'same', 'also' or 'share'.
    """
    if not spec.hops or not _is_plain_pattern(spec):
        return spec, ()
    unfolded, notes = _unfold_cycle(spec, registry)
    if notes:
        return unfolded, notes
    labels = _var_labels(spec, registry)
    used = _output_vars(spec, set(labels))
    if len(used) != 1:
        return spec, ()
    named = next(iter(used))
    if len(_name_values(tuple(f for f in _filters_of(spec, named) if f.op == "="))) != 1:
        return spec, ()
    links = _links(spec, registry, named)
    twins = [
        v for v, lb in labels.items()
        if v != named
        and lb == labels[named]
        and not _name_values(_filters_of(spec, v))
        and links & _links(spec, registry, v)
    ]
    what = f"the other {labels[named]} nodes, not the named one"
    if len(twins) == 1:
        spec = _move_other_filters(_swap_output(spec, named, twins[0]), named, twins[0])
        spec = _exclude_named(spec, named, twins[0])
        return spec, (f"[AST_REPAIR] the question asks for {what}: returned {twins[0]}.",)
    name_only = spec.agg_fn is None and set(spec.return_fields) == {f"{named}.name"}
    if twins or len(links) != 1 or not (name_only or _SAME_CUE_RE.search(question)):
        return spec, ()
    hop = next(h for h in spec.hops if named in (h.src_var, h.dst_var))
    taken = _all_vars(spec)
    twin = _fresh(taken, "nn")
    outward = hop.dst_var == named
    added = TraversalHopSpec(
        src_var=hop.src_var if outward else hop.dst_var,
        rel_var=_fresh(taken, "rn"),
        dst_var=twin,
        rel_type=hop.rel_type,
        direction=hop.direction if outward else _REVERSED[hop.direction],
        dst_label=labels[named],
    )
    spec = spec.model_copy(update={"hops": (*spec.hops, added)})
    spec = _move_other_filters(_swap_output(spec, named, twin), named, twin)
    spec = _exclude_named(spec, named, twin)
    return spec, (
        f"[AST_REPAIR] the question asks for {what}: added a second {hop.rel_type} hop and "
        f"returned {twin}.",
    )
