"""Which part of the executed query stands for which HARD clause of the plan (a label, no gate).

Each clause takes a part of its own kind, and no part serves two clauses: an anchor needs a name
filter whose value the question contains, a relation its own edge, an attribute a filter with a
value from the question, a negation an absence test (or `!=` / IS NULL), an aggregation or order
an aggregate or a sort. A relation clause is free text, so this shows that the query has an edge
for it, not that the edge has the meant type; `relation_ambiguous` marks where that matters.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from witness_rag.contracts.clauses import ClauseMode, ClausePlan, ClauseType
from witness_rag.contracts.proof import ClauseMatch, ExecutedQuery, QuestionMatch

_NAME = "name"
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_QUOTED_RE = re.compile(r"[\"“]([^\"“”]+)[\"”]")

# (labels of the two ends) -> number of relation types the schema has between them.
CountRelations = Callable[[str, str], int]


@dataclass(frozen=True)
class _Part:
    kind: str
    text: str
    # What a clause's `target_role` or description may mention: labels or the constant.
    hints: tuple[str, ...] = ()
    ambiguous: bool = False


def _norm(value: Any) -> str:
    return " ".join(re.findall(r"\w+", str(value).lower()))


def _in_question(value: Any, question: str) -> bool:
    """`value` (a constant) occurs in the normalised question, as whole words."""
    forms = {_norm(value), _norm(str(value).removesuffix(".0"))}
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        forms.add(value[:4])  # 'before 1990' becomes a date bound
    return any(f and f" {f} " in f" {question} " for f in forms)


def names(question: str, value: Any) -> bool:
    """Whether the question contains `value` as whole words, whatever the case."""
    return value is not None and _in_question(value, _norm(question))


def _values(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list | tuple) else [value]


def _parts(query: ExecutedQuery, count_relations: CountRelations | None
           ) -> tuple[list[_Part], list[Any]]:
    """The parts clauses can take, and every constant of the query."""
    labels: dict[str, str] = {}
    for g in query.groups:
        labels.update(g.node_labels)
        labels.update({e.tgt: e.tgt_label for e in g.edges if e.tgt_label})
    parts: list[_Part] = []
    constants: list[Any] = []

    def edge(e: Any, kind: str) -> None:
        ends = labels.get(e.src, ""), e.tgt_label or labels.get(e.tgt, "")
        many = bool(count_relations and all(ends) and count_relations(*ends) > 1)
        parts.append(_Part(kind, f"({e.src})-[{e.rel_type}]-({e.tgt})", ends, many))

    for e in (*(e for g in query.groups for e in g.edges), *(t.edge for t in query.any_of)):
        edge(e, "relation")
    for t in query.absent:
        edge(t.edge, "negation")
    for p in query.predicates():
        values = [] if p.op in ("IS_NULL", "IS_NOT_NULL") else _values(p.value)
        constants += values
        kind = ("negation" if p.op in ("!=", "IS_NULL")
                else "name" if p.prop == _NAME else "value")
        for v in values or [None]:
            shown = "" if v is None else f" {v!r}"
            parts.append(_Part(kind, f"{p.var}.{p.prop} {p.op}{shown}",
                               (labels.get(p.var, ""), _norm(v)) if v is not None else ()))
    for h in query.having:
        constants.append(h.value)
        parts.append(_Part("value", f"{h.column} {h.op} {h.value!r}", (_norm(h.value),)))
    if (cmp := query.compare) is not None:
        constants += cmp.names
        parts += [_Part("name", f"name = {n!r}", (cmp.label, _norm(n))) for n in cmp.names]
        parts += [_Part("order", f"{cmp.op} of {cmp.prop}"), _Part("value", cmp.prop)]
    if (agg := query.aggregate) is not None:
        parts.append(_Part("order", f"{agg.fn}({agg.var}{'.' + agg.prop if agg.prop else ''})"))
    if (sort := query.sort) is not None:
        by = sort.column or f"{sort.var}{'.' + sort.prop if sort.prop else ''}"
        parts.append(_Part("order", f"ORDER BY {by} {'DESC' if sort.descending else 'ASC'}"))
    return parts, constants


_KINDS: dict[ClauseType, tuple[str, ...]] = {
    ClauseType.ANCHOR_ENTITY: ("name",),
    ClauseType.STRUCTURAL_REL: ("relation",),
    ClauseType.ATTRIBUTE_PREDICATE: ("value", "name"),
    ClauseType.NEGATION_ABSENCE: ("negation",),
    ClauseType.AGGREGATION_ORDER: ("order",),
}


def _question_literals(question: str) -> Iterable[str]:
    quoted = _QUOTED_RE.findall(question)
    rest = _QUOTED_RE.sub(" ", question)
    return dict.fromkeys((*quoted, *_NUMBER_RE.findall(rest)))


def match_question(
    query: ExecutedQuery,
    plan: ClausePlan,
    question: str,
    count_relations: CountRelations | None = None,
) -> QuestionMatch:
    """Match the HARD clauses of `plan` one-to-one to parts of `query`."""
    parts, constants = _parts(query, count_relations)
    asked = _norm(question)
    foreign = [c for c in constants if not _in_question(c, asked)]
    foreign_norm = {_norm(c) for c in foreign}
    free = [p for p in parts if not (p.kind in ("name", "value") and p.hints
                                     and p.hints[-1] in foreign_norm)]
    matches: dict[str, ClauseMatch] = {}
    hard = [c for c in plan.clauses if c.mode == ClauseMode.HARD]
    # Anchors choose names before attributes do, since attributes may also take a name.
    for clause in sorted(hard, key=lambda c: c.type == ClauseType.ATTRIBUTE_PREDICATE):
        kinds: Sequence[str] = _KINDS.get(clause.type, ())
        text = f" {_norm(clause.description)} {_norm(clause.target_role)} "
        options = [p for p in free if p.kind in kinds]
        if not options:
            matches[clause.clause_id] = ClauseMatch(clause_id=clause.clause_id)
            continue
        best = max(options, key=lambda p: (
            sum(bool(h) and f" {_norm(h)} " in text for h in p.hints), -kinds.index(p.kind),
            -parts.index(p)))
        free.remove(best)
        matches[clause.clause_id] = ClauseMatch(
            clause_id=clause.clause_id, part=best.text, relation_ambiguous=best.ambiguous)
    used = f" {' '.join(_norm(c) for c in (*constants, query.limit))} "
    unused = tuple(
        lit for lit in _question_literals(question)
        if _norm(lit) and _norm(lit) not in used
    )
    return QuestionMatch(
        clauses=tuple(matches[c.clause_id] for c in hard), unused_literals=unused,
        foreign_constants=tuple(str(c) for c in dict.fromkeys(map(str, foreign))),
    )
