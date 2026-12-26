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
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry, *, attr_first: bool = False
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """Drop hops whose rel_type is no relationship and that read an attribute of their source
    (rel_type is a source property, or the destination label is the source's or unknown).

    attr_first (Round 4, ast_repair_v2): a field of the folded endpoint (`n1.name` behind
    `(n0)-[country]->(n1)`) is the attribute `n0.country` itself, not `n0.name`; projections
    that become identical are kept once (Neo4j rejects duplicate column names).
    """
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
        if attr_first and attr:
            return f"{src}.{attr}"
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
        "return_fields": tuple(
            dict.fromkeys(remap(f) or f for f in spec.return_fields)
            if attr_first else (remap(f) or f for f in spec.return_fields)
        ),
        "group_by": tuple(
            dict.fromkeys(remap(g) or g for g in spec.group_by)
            if attr_first else (remap(g) or g for g in spec.group_by)
        ),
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
    """`agg_prop='n1.name'` names both the variable and the property; a bare node variable
    (`agg_prop='n2'`, live: 'how many terrorists were involved in each') is that variable."""
    if not spec.agg_prop:
        return spec, ()
    node_vars = {spec.root_var} | {h.dst_var for h in spec.hops}
    if spec.agg_prop in node_vars and spec.agg_var not in node_vars:
        return spec.model_copy(update={"agg_var": spec.agg_prop, "agg_prop": None}), (
            f"[AST_REPAIR] agg_prop {spec.agg_prop!r} is a variable; aggregated over it.",
        )
    if "." not in spec.agg_prop:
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


_WORD_RE = re.compile(r"[A-Za-z]+")


def _singular(word: str) -> str:
    w = word.casefold()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ses", "xes", "ches", "shes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def _label_named_by_alias(
    spec: AggregatePlanSpec,
    labels: dict[str, str],
    group_var: str,
    registry: SchemaSymbolRegistry,
) -> tuple[str, _Direction, str] | None:
    """(rel, direction, label) when the unbound agg_var/agg_alias names exactly one label that
    one relationship joins to the grouped variable's label and no hop reaches yet."""
    group_label = labels.get(group_var)
    if group_label is None:
        return None
    words = {
        _singular(w)
        for text in (spec.agg_var or "", spec.agg_alias or "")
        for w in _WORD_RE.findall(text.replace("_", " "))
    }
    reached = {labels.get(h.dst_var) for h in spec.hops if h.src_var == group_var}
    hits: list[tuple[str, _Direction, str]] = []
    for rel in registry.rel_types:
        for other, direction in _rel_ends(registry, rel, group_label):
            if other.casefold() in words and other not in reached:
                hits.append((rel, direction, other))
    return hits[0] if len(hits) == 1 else None


def rewrite_degenerate_aggregation(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry, *, count_other_end: bool = False
) -> tuple[AggregatePlanSpec, tuple[str, ...]] | None:
    """Give a DEGENERATE_AGGREGATION AST the meaning its shape implies, or None.

    count_other_end (Round 4, ast_repair_v2): COUNT of the grouped variable itself
    ('COUNT(w.name) group_by w.name' over `(a)-[employs]->(w)`) counts, per group, the one
    unanchored variable joined to it by a hop (`a`): 'how many attacks used each weapon'.
    """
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
        named = (
            None if spec.agg_var in bound
            else _label_named_by_alias(spec, labels, group_var, registry)
        )
        other: str | None
        if rel is None and named is not None:
            # 'how many terrorists in each attack' without the counted hop: the alias names
            # the counted label (count_terrorists -> Terrorist), reached by one relationship.
            rel, direction, other = named
            why = f"the alias names {other}; counted its neighbours via an OPTIONAL hop"
        elif rel is None:
            # COUNT of an anchored hop endpoint per group: count an unfiltered twin hop.
            agg_var = spec.agg_var if spec.agg_var in bound else None
            twin_of = next(
                (h for h in spec.hops
                 if h.src_var == group_var and (agg_var is None or h.dst_var == agg_var)
                 and (h.dst_filters or h.dst_entity_ref is not None)),
                None,
            )
            if twin_of is None:
                if count_other_end and agg_var in (None, group_var):
                    return _count_other_end(spec, labels, group_var)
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


def _anchored_vars(spec: AggregatePlanSpec) -> set[str]:
    named = {spec.root_var} if (
        spec.root_entity_ref is not None
        or any(f.op == "=" and f.prop in _IDENTITY_PROPS for f in spec.root_filters)
    ) else set()
    for hop in spec.hops:
        if hop.dst_entity_ref is not None or any(
            f.op == "=" and f.prop in _IDENTITY_PROPS for f in hop.dst_filters
        ):
            named.add(hop.dst_var)
    return named


def _count_other_end(
    spec: AggregatePlanSpec, labels: dict[str, str], group_var: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]] | None:
    anchored = _anchored_vars(spec)
    ends = {
        (h.dst_var if h.src_var == group_var else h.src_var)
        for h in spec.hops
        if group_var in (h.src_var, h.dst_var) and h.src_var != h.dst_var
    }
    ends = {v for v in ends if v in labels and v not in anchored and v != group_var}
    if len(ends) != 1:
        return None
    other = next(iter(ends))
    return spec.model_copy(update={
        "agg_fn": "COUNT_DISTINCT", "agg_var": other, "agg_prop": None,
    }), (
        f"[AST_REPAIR] {spec.agg_fn} of the grouped {group_var} itself is 1 per group; "
        f"counted the {labels[other]} nodes ({other}) joined to each {group_var} instead.",
    )


_ENTITY_QUESTION_RE = re.compile(r"^\s*(?:which|who)\b", re.IGNORECASE)


def aggregate_sort_refs(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry, question: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """Round 4 (ast_repair_v2): sort keys that cannot be compiled next to an aggregate.

    - sort_by naming the aggregate (its alias, or an alias-like agg_var such as 'count' or
      'max_deaths') sorts by the aggregate column; with no group_by there is one row, so the
      sort is dropped.
    - an ungrouped MIN/MAX sorted by a node property (`max(a.deaths) ORDER BY a.deaths`) is a
      compile error after aggregation. A 'which/who' question asks for the extreme entity:
      the aggregate becomes sort_by + limit 1 (arg-max); otherwise the single value is kept
      and the sort dropped.
    """
    if spec.agg_fn is None or not spec.sort_by or spec.compare is not None:
        return spec, ()
    labels = _var_labels(spec, registry)
    bound = set(labels)
    aliases = {spec.agg_alias}
    if spec.agg_var and spec.agg_var not in bound:
        aliases.add(spec.agg_var)
    target_label = labels.get(spec.target_var or spec.root_var)
    if (
        "." not in spec.sort_by
        and spec.sort_by not in bound
        and not (target_label and registry.label_has_property(target_label, spec.sort_by))
    ):
        # An alias-like name ('count', 'max_deaths') that is no variable and no property.
        aliases.add(spec.sort_by)
    if spec.sort_by in aliases:
        if spec.group_by:
            if spec.sort_by == spec.agg_alias:
                return spec, ()
            return spec.model_copy(update={"sort_by": spec.agg_alias}), (
                f"[AST_REPAIR] sort_by {spec.sort_by!r} names the aggregate; sorted by "
                f"{spec.agg_alias!r}.",
            )
        return spec.model_copy(update={"sort_by": None}), (
            f"[AST_REPAIR] sort_by {spec.sort_by!r} names the aggregate of a single row; "
            "dropped the sort.",
        )
    if spec.group_by or "." not in spec.sort_by:
        return spec, ()
    svar, _, sprop = spec.sort_by.partition(".")
    if svar not in bound:
        return spec, ()
    if spec.agg_fn in ("MIN", "MAX") and _ENTITY_QUESTION_RE.search(question):
        col = spec.sort_by
        returns = tuple(r for r in spec.return_fields if r not in aliases and r != col)
        if not returns:
            returns = (f"{svar}.name",)
        return spec.model_copy(update={
            "agg_fn": None, "agg_var": None, "agg_prop": None,
            "return_fields": returns, "sort_dir": "DESC" if spec.agg_fn == "MAX" else "ASC",
            "limit": 1, "target_var": svar,
        }), (
            f"[AST_REPAIR] {spec.agg_fn} sorted by {col} for a which/who question: returned the "
            f"entity with the {'highest' if spec.agg_fn == 'MAX' else 'lowest'} {sprop} "
            "(sort_by + limit 1) instead of the aggregate.",
        )
    return spec.model_copy(update={"sort_by": None}), (
        f"[AST_REPAIR] {spec.agg_fn} without group_by returns one row; dropped sort_by "
        f"{spec.sort_by!r}.",
    )


# Round 4 (superlative_one): 'What is the name of the oldest club ...', 'Who is the tallest
# player ...', 'Which club, ..., was founded most recently?' ask for the one extreme entity.
# On the CypherBench train split (art/biology/soccer/terrorist_attack) it matches 373 of 376
# arg-max questions and no question of another template.
_SUPERLATIVE_WORDS = (
    r"(?:most|least|highest|lowest|earliest|latest|oldest|newest|youngest|tallest|shortest|"
    r"heaviest|lightest|largest|smallest|biggest|fewest|longest|greatest|first|last)"
)
_SUPERLATIVE_ONE_RE = re.compile(
    r"^\s*(?:(?:what is the name of the|who is the|who was the)\b|which (?!\w+s\b)[\w' -]+?"
    r"(?:\b(?:is|was|has|had|did|that|with|in|from)\b|,)).*\b" + _SUPERLATIVE_WORDS + r"\b",
    re.IGNORECASE | re.DOTALL,
)
_PLURAL_ASK_RE = re.compile(
    r"\b(?:what are|who are|which are|top \d+|\d+ (?:most|least))\b", re.IGNORECASE
)
# The question also asks for the extreme value ('... and what is his height?').
_ALSO_VALUE_RE = re.compile(
    r"\b(?:and (?:what|when|how)|along with|as well as|together with|and (?:its|his|her|their))\b",
    re.IGNORECASE,
)


def is_superlative_one_question(question: str) -> bool:
    return bool(_SUPERLATIVE_ONE_RE.search(question)) and not _PLURAL_ASK_RE.search(question)


def superlative_one(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry, question: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """Round 4 (superlative_one): a question asking for the one extreme entity is an arg-max.

    - MIN/MAX of V's own property, ungrouped or grouped by V's fields ('RETURN c.name,
      MIN(c.inception_year)'), lists every V with its value: it becomes ORDER BY V.prop
      (ASC for MIN, DESC for MAX) LIMIT 1, returning V's fields without the value.
    - a plain table sorted by V.prop keeps one row (LIMIT 1) and drops the sort-key column
      when another column remains; with no return fields it returns V.name.
    Unless the question also asks for the value, the sort-key column is not returned.
    """
    if (
        spec.compare is not None
        or spec.is_union_plan
        or spec.match_any
        # An UNWIND row stream cannot be ordered by a node property after RETURN DISTINCT
        # (Neo4j: 'not possible to access variables declared before the WITH/RETURN').
        or spec.unwind_prop is not None
        or not is_superlative_one_question(question)
    ):
        return spec, ()
    labels = _var_labels(spec, registry)
    keep_value = bool(_ALSO_VALUE_RE.search(question))

    def _has(var: str, prop: str) -> bool:
        label = labels.get(var)
        return label is not None and registry.label_has_property(label, prop) is True

    def _returns_of(var: str, drop: str) -> tuple[str, ...]:
        own = [r for r in spec.return_fields if r.partition(".")[0] == var and "." in r]
        if not keep_value:
            own = [r for r in own if r != drop]
        if not own and _has(var, "name"):
            own = [f"{var}.name"]
        if keep_value and drop not in own:
            own.append(drop)
        return tuple(dict.fromkeys(own))

    if spec.agg_fn in ("MIN", "MAX") and spec.agg_prop:
        if spec.agg_var in labels:
            var = spec.agg_var
        else:
            group_vars = {g.partition(".")[0] for g in spec.group_by}
            field_vars = {
                r.partition(".")[0] for r in spec.return_fields if "." in r
            }
            if len(group_vars) == 1:
                var = next(iter(group_vars))
            elif not group_vars and len(field_vars) == 1:
                var = next(iter(field_vars))
            else:
                var = spec.target_var or spec.root_var
        if any(g.partition(".")[0] != var for g in spec.group_by):
            return spec, ()  # grouped by another entity: a per-group extreme, not an arg-max
        if var not in labels or not _has(var, spec.agg_prop):
            return spec, ()
        col = f"{var}.{spec.agg_prop}"
        returns = _returns_of(var, col)
        if not returns:
            return spec, ()
        return spec.model_copy(update={
            "agg_fn": None, "agg_var": None, "agg_prop": None, "group_by": (),
            "having_filters": (), "return_fields": returns, "sort_by": col,
            "sort_dir": "DESC" if spec.agg_fn == "MAX" else "ASC", "limit": 1,
            "target_var": var,
        }), (
            f"[AST_REPAIR] the question asks for the one {labels[var]} with the "
            f"{'highest' if spec.agg_fn == 'MAX' else 'lowest'} {spec.agg_prop}: replaced "
            f"{spec.agg_fn}({col}) by ORDER BY {col} LIMIT 1.",
        )
    if spec.agg_fn is not None or not spec.sort_by or "." not in spec.sort_by:
        return spec, ()
    var = spec.sort_by.partition(".")[0]
    if var not in labels:
        return spec, ()
    returns = (
        _returns_of(var, spec.sort_by)
        if not spec.return_fields or all("." in r for r in spec.return_fields)
        else spec.return_fields
    )
    if not returns:
        return spec, ()
    update: dict[str, Any] = {}
    if spec.limit != 1:
        update["limit"] = 1
    if returns != spec.return_fields:
        update["return_fields"] = returns
    if not update:
        return spec, ()
    return spec.model_copy(update=update), (
        "[AST_REPAIR] the question asks for the one extreme entity: kept the first row "
        f"(LIMIT 1) of the table sorted by {spec.sort_by}, returning {list(returns)}.",
    )


def dedupe_return_fields(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """Round 4 (ast_repair_v2): a bare return field is the target's property, so 'name' next to
    'n0.name' (target n0) is one column; Neo4j rejects duplicate column names."""
    bound = set(_var_labels(spec, registry))
    target = spec.target_var or spec.root_var
    seen: dict[str, str] = {}
    for field in spec.return_fields:
        key = field if ("." in field or field in bound) else f"{target}.{field}"
        seen.setdefault(key, field)
    if len(seen) == len(spec.return_fields):
        return spec, ()
    return spec.model_copy(update={"return_fields": tuple(seen.values())}), (
        "[AST_REPAIR] dropped repeated return fields (the same column twice).",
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


def implicit_group_keys(
    spec: AggregatePlanSpec,
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """A COUNT returned next to `v.prop` without group_by is grouped by `v` (Cypher's implicit
    grouping), when `v` is not one named entity and has the hop whose endpoints are counted.

    Live: return_fields ['n0.name', 'attack_count'], group_by [] compiled to a single total.
    """
    if spec.agg_fn not in ("COUNT", "COUNT_DISTINCT") or spec.group_by or spec.match_any:
        return spec, ()
    named = {spec.root_var} if (
        spec.root_entity_ref is not None
        or any(f.op == "=" and f.prop in _IDENTITY_PROPS for f in spec.root_filters)
    ) else set()
    for hop in spec.hops:
        if hop.dst_entity_ref is not None or any(
            f.op == "=" and f.prop in _IDENTITY_PROPS for f in hop.dst_filters
        ):
            named.add(hop.dst_var)
    sources = {h.src_var for h in spec.hops}
    keys: list[str] = []
    for field in spec.return_fields:
        var, dot, prop = field.partition(".")
        if not dot or not prop or "." in prop or var in named or var == spec.agg_var:
            continue
        if var in sources:
            keys.append(field)
    if not keys:
        return spec, ()
    return spec.model_copy(update={"group_by": tuple(dict.fromkeys(keys))}), (
        f"[AST_REPAIR] returned {keys} next to {spec.agg_fn} without group_by; grouped by "
        "them (Cypher implicit grouping).",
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


# ---------------------------------------------------------------------------------------------
# Round 6 (ast_repair_v3, docs/round6_notes.md §0.1): rules from the CypherBench dev error
# survey (docs/round4_notes.md §9). Each reads only the AST, the schema and the question.
# ---------------------------------------------------------------------------------------------

_COUNT_CUE_RE = re.compile(r"\b(?:how many|number of|count)\b", re.IGNORECASE)
_NUM_WORDS = (
    r"(?:\d{1,3}|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty)"
)
# A question that asks for a number of rows: 'top 5', 'the first three', '10 most ...'.
_ROW_COUNT_CUE_RE = re.compile(
    rf"\b(?:top|first|last)\s+{_NUM_WORDS}\b|\b(?:the|list|name|give)\s+{_NUM_WORDS}\s+\w+"
    rf"|\b{_NUM_WORDS}\s+(?:most|least|highest|lowest|largest|smallest|biggest|oldest|youngest|"
    r"newest|earliest|latest|longest|shortest|heaviest|lightest|tallest|best|worst)\b",
    re.IGNORECASE,
)
_HOW_MANY_RE = re.compile(r"\bhow many\s+([a-z][a-z' -]*)", re.IGNORECASE)
_IN_YEAR_RE = re.compile(r"\b(?:in|during|as of)\s+(?:the\s+year\s+)?(\d{4})\b", re.IGNORECASE)
_CURRENT_RE = re.compile(r"\bcurrent(?:ly)?\b", re.IGNORECASE)
# 'either currently or in the past', 'at some point': any time, not only now.
_ANY_TIME_RE = re.compile(
    r"\b(?:past|previously|formerly|ever|at some point|at any (?:point|time))\b", re.IGNORECASE
)


def has_count_cue(question: str) -> bool:
    return bool(_COUNT_CUE_RE.search(question))


def _label_words(label: str) -> tuple[str, ...]:
    return tuple(w.casefold() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", label))


def _null_value(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().casefold() in ("null", "none")
    return value is None


def null_comparisons(spec: AggregatePlanSpec) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """`p != null` / `p = null` are never true in Cypher; the model means IS NOT NULL / IS NULL."""
    changed: list[str] = []

    def fix(filters: tuple[PropertyFilter, ...]) -> tuple[PropertyFilter, ...]:
        out = []
        for f in filters:
            if f.op in ("=", "!=") and _null_value(f.value):
                op = "IS_NULL" if f.op == "=" else "IS_NOT_NULL"
                changed.append(f"{f.prop} {f.op} null -> {op}")
                f = f.model_copy(update={"op": op, "value": None})
            out.append(f)
        return tuple(out)

    root = fix(spec.root_filters)
    hops = tuple(
        h.model_copy(
            update={"dst_filters": fix(h.dst_filters), "edge_filters": fix(h.edge_filters)}
        )
        for h in spec.hops
    )
    having = fix(spec.having_filters)
    if not changed:
        return spec, ()
    return spec.model_copy(update={"root_filters": root, "hops": hops, "having_filters": having}), (
        f"[AST_REPAIR] comparisons with null are never true in Cypher: {changed}.",
    )


def _name_values(filters: tuple[PropertyFilter, ...]) -> set[str]:
    out: set[str] = set()
    for f in filters:
        if f.prop in _IDENTITY_PROPS and f.op in ("=", "IN"):
            vals = f.value if isinstance(f.value, list | tuple) else [f.value]
            out.update(_fold(v) for v in vals if isinstance(v, str) and v.strip())
    return out


def misplaced_root_names(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """A root name filter that repeats the name filtered on a hop endpoint, or that is the root's
    own label ('Sculpture'), copies the anchor onto the asked-for root: drop it.

    Live: 'How many paintings were either created by Leonardo da Vinci or ...' had root Painting
    `name = 'Leonardo da Vinci'` next to the hop to Person `name = 'Leonardo da Vinci'`.
    """
    if spec.compare is not None or not spec.root_filters:
        return spec, ()
    elsewhere: set[str] = set()
    for hop in spec.hops:
        elsewhere |= _name_values(hop.dst_filters) | _name_values(hop.edge_filters)
    root_label = _try_label(registry, spec.root_label) or spec.root_label
    own = {" ".join(_label_words(root_label)), root_label.casefold()}
    own |= {o + "s" for o in own}
    keep: list[PropertyFilter] = []
    dropped: list[str] = []
    for f in spec.root_filters:
        vals = _name_values((f,))
        if vals and (vals <= elsewhere or vals <= own):
            dropped.append(f"{spec.root_var}.{f.prop} {f.op} {f.value!r}")
            continue
        keep.append(f)
    if not dropped:
        return spec, ()
    return spec.model_copy(update={"root_filters": tuple(keep)}), (
        f"[AST_REPAIR] dropped {dropped}: the name belongs to a hop endpoint (or is the label "
        f"itself), not to the asked-for {root_label}.",
    )


def unwind_scalar(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """UNWIND of a non-list property only drops the rows where it is null."""
    if spec.unwind_prop is None:
        return spec, ()
    labels = _var_labels(spec, registry)
    var, dot, prop = spec.unwind_prop.partition(".")
    if not dot:
        var, prop = spec.target_var or spec.root_var, spec.unwind_prop
    label = labels.get(var)
    ptype = registry.node_property_type(label, prop) if label else None
    if ptype is None or ptype.startswith("LIST"):
        return spec, ()
    return spec.model_copy(update={"unwind_prop": None}), (
        f"[AST_REPAIR] {label}.{prop} is {ptype}, not a list: removed UNWIND (it only dropped "
        "the rows where it is null).",
    )


def temporal_edge_filters(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry, question: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """Membership at a time on relationships with start_year/end_year.

    - 'in (the year) X' holds when start_year <= X and (end_year >= X or end_year is null); a
      `start_year = X` filter (the model's usual reading) or no year filter becomes that.
    - 'currently' holds when the interval has started and not ended: start_year IS NOT NULL
      and end_year IS NULL.
    Applied to the one hop whose relationship carries both properties.
    """
    temporal = [
        i for i, h in enumerate(spec.hops)
        if registry.rel_has_property(h.rel_type, "start_year")
        and registry.rel_has_property(h.rel_type, "end_year")
    ]
    if len(temporal) != 1:
        return spec, ()
    idx = temporal[0]
    hop = spec.hops[idx]
    year_props = {"start_year", "end_year", "year"}
    others = tuple(f for f in hop.edge_filters if f.prop not in year_props)
    years = [f for f in hop.edge_filters if f.prop in year_props]
    m = _IN_YEAR_RE.search(question)
    new: tuple[PropertyFilter, ...] | None = None
    if m is not None:
        year = int(m.group(1))
        if all(f.op == "=" and str(f.value).strip() == str(year) for f in years):
            new = (
                PropertyFilter(prop="start_year", op="<=", value=year),
                PropertyFilter(prop="end_year", op=">=", value=year, or_null=True),
            )
            why = f"'in {year}' means the interval covers {year}"
    elif _CURRENT_RE.search(question) and not _ANY_TIME_RE.search(question) and not years:
        new = (
            PropertyFilter(prop="start_year", op="IS_NOT_NULL"),
            PropertyFilter(prop="end_year", op="IS_NULL"),
        )
        why = "'currently' means the interval has started and not ended"
    if new is None:
        return spec, ()
    hops = list(spec.hops)
    hops[idx] = hop.model_copy(update={"edge_filters": (*others, *new)})
    return spec.model_copy(update={"hops": tuple(hops)}), (
        f"[AST_REPAIR] {why}: {hop.rel_var}:{hop.rel_type} filtered by start_year/end_year "
        "(end_year null = still ongoing).",
    )


def drop_unrequested_limit(
    spec: AggregatePlanSpec, question: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """A row limit > 1 the question never asks for ('top 5', 'the first three') truncates the
    answer table (live: `limit: 1000` on a 1,204-row answer)."""
    if spec.limit is None or spec.limit <= 1 or _ROW_COUNT_CUE_RE.search(question):
        return spec, ()
    return spec.model_copy(update={"limit": None}), (
        f"[AST_REPAIR] the question asks for no number of rows: removed limit {spec.limit}.",
    )


def _anchored_vars_any(spec: AggregatePlanSpec) -> set[str]:
    """Variables with a name equality or IN filter (one or a few named entities)."""
    out = {spec.root_var} if (
        spec.root_entity_ref is not None or _name_values(spec.root_filters)
    ) else set()
    for hop in spec.hops:
        if hop.dst_entity_ref is not None or _name_values(hop.dst_filters):
            out.add(hop.dst_var)
    return out


def _how_many_matches(question: str, label: str) -> bool:
    m = _HOW_MANY_RE.search(question)
    if m is None:
        return False
    words = [_singular(w) for w in re.findall(r"[a-z]+", m.group(1).casefold())[:4]]
    lw = [_singular(w) for w in _label_words(label)]
    n = len(lw)
    return any(words[i:i + n] == lw for i in range(len(words) - n + 1))


def count_named_other_end(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry, question: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """'How many X ...' counting the named entities themselves (`count(DISTINCT painting)` with
    `painting.name IN [A, B]`) counts the X joined to them: the one unnamed hop neighbour whose
    label the question counts."""
    if (
        spec.agg_fn not in ("COUNT", "COUNT_DISTINCT")
        or spec.group_by
        or spec.compare is not None
        or spec.match_any
    ):
        return spec, ()
    labels = _var_labels(spec, registry)
    counted = spec.agg_var if spec.agg_var in labels else (spec.target_var or spec.root_var)
    anchored = _anchored_vars_any(spec)
    if counted not in anchored or _how_many_matches(question, labels.get(counted, "")):
        return spec, ()
    neighbours = {
        h.dst_var if h.src_var == counted else h.src_var
        for h in spec.hops if counted in (h.src_var, h.dst_var) and h.src_var != h.dst_var
    }
    hits = [
        v for v in sorted(neighbours)
        if v in labels and v not in anchored and _how_many_matches(question, labels[v])
    ]
    if len(hits) != 1:
        return spec, ()
    other = hits[0]
    return spec.model_copy(update={
        "agg_fn": "COUNT_DISTINCT", "agg_var": other, "agg_prop": None, "target_var": other,
    }), (
        f"[AST_REPAIR] the question counts {labels[other]} nodes, but the aggregate counted the "
        f"named {labels.get(counted, counted)} ({counted}); counted {other} instead.",
    )


def group_by_named_twin(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry, question: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """'genres of sculptures classified as public art, and how many per genre' grouped by the
    named genre itself is one group. Group by an unfiltered twin of that hop instead: every
    genre of the sculptures that have the named one."""
    if (
        spec.agg_fn not in ("COUNT", "COUNT_DISTINCT")
        or len(spec.group_by) != 1
        or spec.match_any
        or not re.search(r"\b(?:each|per)\b", question, re.IGNORECASE)
    ):
        return spec, ()
    labels = _var_labels(spec, registry)
    gvar = spec.group_by[0].partition(".")[0]
    named = [
        h for h in spec.hops
        if h.dst_var == gvar and any(
            f.prop in _IDENTITY_PROPS and f.op == "=" for f in h.dst_filters
        )
    ]
    if len(named) != 1 or gvar not in labels:
        return spec, ()
    hop = named[0]
    counted = spec.agg_var if spec.agg_var in labels else None
    if counted not in (None, hop.src_var):
        return spec, ()
    taken = _all_vars(spec)
    twin = _fresh(taken, "g")
    new_hop = hop.model_copy(update={
        "rel_var": _fresh(taken, "rg"), "dst_var": twin, "dst_filters": (), "edge_filters": (),
        "dst_entity_ref": None, "optional": False,
    })

    def swap(ref: str) -> str:
        var, dot, prop = ref.partition(".")
        return f"{twin}{dot}{prop}" if var == gvar else ref

    return spec.model_copy(update={
        "hops": (*spec.hops, new_hop),
        "group_by": tuple(swap(g) for g in spec.group_by),
        "return_fields": tuple(swap(r) for r in spec.return_fields),
        "sort_by": swap(spec.sort_by) if spec.sort_by else None,
        "agg_fn": "COUNT_DISTINCT", "agg_var": hop.src_var, "agg_prop": None,
    }), (
        f"[AST_REPAIR] grouping by the named {labels[gvar]} ({gvar}) gives one group; grouped "
        f"by every {labels[gvar]} ({twin}) of the {hop.src_var} that have it.",
    )


def ast_repair_v3(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry, question: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """Round 6 rules in order (a dropped spurious root name must not look like an anchor).

    `unwind_scalar` is applied separately, before superlative_one (which skips UNWIND specs).
    """
    notes: list[str] = []
    spec, step = null_comparisons(spec)
    notes.extend(step)
    spec, step = misplaced_root_names(spec, registry)
    notes.extend(step)
    spec, step = temporal_edge_filters(spec, registry, question)
    notes.extend(step)
    spec, step = drop_unrequested_limit(spec, question)
    notes.extend(step)
    spec, step = count_named_other_end(spec, registry, question)
    notes.extend(step)
    spec, step = group_by_named_twin(spec, registry, question)
    notes.extend(step)
    return spec, tuple(notes)


# ---------------------------------------------------------------------------
# Round 6b (ast_repair_v4, docs/round6_notes.md §7): two more question-driven repairs found in
# the failures left after ast_repair_v3 (CypherBench dev design runs + cb6).

_NAMES_ASK_RE = re.compile(r"\bnames?\b", re.IGNORECASE)
_YOUNGEST_RE = re.compile(r"\byoungest\b", re.IGNORECASE)
_OLDEST_RE = re.compile(r"\boldest\b", re.IGNORECASE)
_BIRTH_RE = re.compile(r"birth", re.IGNORECASE)


def names_return(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry, question: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """'What are the names of ...' with no return_fields (the table is the bare node ids)
    returns the target's name. Dev: 16 such final tables, all wrong."""
    if (
        spec.return_fields
        or spec.agg_fn is not None
        or spec.compare is not None
        or not _NAMES_ASK_RE.search(question)
    ):
        return spec, ()
    labels = _var_labels(spec, registry)
    if spec.target_var in labels:
        target = spec.target_var
    else:  # the compiler's own fallback for an unbound target_var
        target = spec.hops[-1].dst_var if spec.hops and not spec.match_any else spec.root_var
    label = labels.get(target)
    if not label or registry.node_property_type(label, "name") is None:
        return spec, ()
    return spec.model_copy(update={"return_fields": (f"{target}.name",), "target_var": target}), (
        f"[AST_REPAIR] the question asks for names: returned {target}.name of the {label} "
        "nodes instead of their bare ids.",
    )


def age_direction(
    spec: AggregatePlanSpec, question: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """'youngest' = the latest birth date (DESC / MAX), 'oldest' = the earliest (ASC / MIN).
    Dev: 4 'youngest' tables sorted birth dates ascending, all wrong."""
    young, old = bool(_YOUNGEST_RE.search(question)), bool(_OLDEST_RE.search(question))
    if young == old:  # neither, or an ordering 'from the youngest to the oldest'
        return spec, ()
    want_dir, want_fn = ("DESC", "MAX") if young else ("ASC", "MIN")
    word = "youngest" if young else "oldest"
    notes: list[str] = []
    if spec.sort_by and _BIRTH_RE.search(spec.sort_by) and spec.sort_dir != want_dir:
        spec = spec.model_copy(update={"sort_dir": want_dir})
        notes.append(
            f"[AST_REPAIR] '{word}' means the {'latest' if young else 'earliest'} "
            f"{spec.sort_by}: sorted {want_dir}."
        )
    if (
        spec.agg_fn in ("MIN", "MAX")
        and spec.agg_fn != want_fn
        and spec.agg_prop
        and _BIRTH_RE.search(spec.agg_prop)
    ):
        notes.append(
            f"[AST_REPAIR] '{word}' means the {'latest' if young else 'earliest'} "
            f"{spec.agg_prop}: replaced {spec.agg_fn} by {want_fn}."
        )
        spec = spec.model_copy(update={"agg_fn": want_fn})
    return spec, tuple(notes)


def ast_repair_v4(
    spec: AggregatePlanSpec, registry: SchemaSymbolRegistry, question: str
) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
    """Round 6b rules (after ast_repair_v3)."""
    spec, a = names_return(spec, registry, question)
    spec, b = age_direction(spec, question)
    return spec, (*a, *b)
