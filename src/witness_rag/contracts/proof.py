"""What an EXACT_TABLE artifact records so that its rows can be re-checked without our code.

`ExecutedQuery` is the query that ran, fully resolved: labels, relationship types, directions,
properties and output columns are concrete, so reading it needs neither the schema registry nor
the compiler. `AnswerProof` adds the rows it returned and, for each row, the variable bindings
that derive it from the witness nodes and edges. `witness_rag.witness.checker` checks both.
"""

from __future__ import annotations

from collections.abc import Iterator
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.graph_elements import WitnessEdge, WitnessNode

EdgeDirection = Literal["OUT", "IN", "BOTH"]
UNWIND_VAR = "unwind_item"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Predicate(_Frozen):
    """`var.prop op value`; `or_null` also accepts a missing property."""

    var: str
    prop: str
    op: str
    value: Any = None
    is_date: bool = False
    or_null: bool = False


class EdgePattern(_Frozen):
    """`(src)-[rel:rel_type]-(tgt)`; `direction` is seen from `src`."""

    src: str
    rel: str
    tgt: str
    rel_type: str
    direction: EdgeDirection
    tgt_label: str | None = None


class MatchGroup(_Frozen):
    """One (OPTIONAL) MATCH: no edge is used twice inside it, as in Cypher."""

    node_labels: dict[str, str] = Field(default_factory=dict)
    edges: tuple[EdgePattern, ...] = ()
    where: tuple[Predicate, ...] = ()
    # Allowed element ids of a variable (a query seeded from an earlier pool).
    id_in: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    # elementId(a) < elementId(b), for counting unordered pairs once.
    id_less: tuple[tuple[str, str], ...] = ()
    optional: bool = False


class PatternTest(_Frozen):
    """An EXISTS alternative, or a NOT EXISTS constraint, around one edge."""

    edge: EdgePattern
    where: tuple[Predicate, ...] = ()
    target_ids: tuple[str, ...] | None = None


class OutputColumn(_Frozen):
    """`var.prop AS name`; without `prop` the variable itself."""

    name: str
    var: str
    prop: str | None = None


class Aggregate(_Frozen):
    fn: str
    name: str
    var: str
    prop: str | None = None
    distinct: bool = False


class Comparison(_Frozen):
    label: str
    names: tuple[str, str]
    prop: str
    op: str


class ColumnPredicate(_Frozen):
    column: str
    op: str
    value: Any = None


class SortKey(_Frozen):
    """An output column, or a property of a bound variable."""

    column: str | None = None
    var: str | None = None
    prop: str | None = None
    descending: bool = True


class ExecutedQuery(_Frozen):
    """The resolved query of one answer table."""

    groups: tuple[MatchGroup, ...] = ()
    any_of: tuple[PatternTest, ...] = ()
    absent: tuple[PatternTest, ...] = ()
    unwind: tuple[str, str] | None = None
    columns: tuple[OutputColumn, ...] = ()
    aggregate: Aggregate | None = None
    # "value": one row per distinct output; "node": one row per distinct `row_vars`; "none": one
    # row per match.
    distinct: Literal["value", "node", "none"] = "none"
    row_vars: tuple[str, ...] = ()
    having: tuple[ColumnPredicate, ...] = ()
    sort: SortKey | None = None
    limit: int | None = None
    compare: Comparison | None = None

    def predicates(self) -> Iterator[Predicate]:
        for group in self.groups:
            yield from group.where
        for test in (*self.any_of, *self.absent):
            yield from test.where

    def positive_props(self) -> dict[str, tuple[str, ...] | None]:
        """Variable -> properties the positive part reads (None: the whole node is an output)."""
        read: dict[str, list[str] | None] = {}

        def add(var: str, prop: str | None) -> None:
            if prop is None:
                read[var] = None
            elif (props := read.setdefault(var, [])) is not None and prop not in props:
                props.append(prop)

        for group in self.groups:
            for var in (*group.node_labels, *(v for e in group.edges for v in (e.src, e.tgt))):
                read.setdefault(var, [])
            for pred in group.where:
                add(pred.var, pred.prop)
        for test in self.any_of:
            for pred in test.where:
                add(pred.var, pred.prop)
        if self.unwind is not None:
            add(*self.unwind)
        for col in self.columns:
            if col.var != UNWIND_VAR:
                add(col.var, col.prop)
        if self.aggregate is not None and self.aggregate.prop is not None:
            add(self.aggregate.var, self.aggregate.prop)
        if self.sort is not None and self.sort.var is not None and self.sort.prop is not None:
            add(self.sort.var, self.sort.prop)
        return {v: None if p is None else tuple(p) for v, p in read.items()}


class Derivation(_Frozen):
    """One way a row follows from the witness: query variable -> node or edge id.

    A variable of an OPTIONAL MATCH that found nothing is bound to None.
    """

    row: int = Field(ge=0)
    bindings: dict[str, str | None] = Field(default_factory=dict)
    # Index of the `any_of` alternative that holds, with its edge and target node ids.
    branch: tuple[int, str, str] | None = None
    unwind_value: Any = None


class RowMembers(_Frozen):
    """An aggregate row: how many members it has in the graph and how many are derived here."""

    row: int = Field(ge=0)
    total: int = Field(ge=0)
    recorded: int = Field(ge=0)


class AnswerProof(_Frozen):
    """The executed query, its rows, and the derivations of those rows from `nodes`/`edges`."""

    query: ExecutedQuery
    repairs: tuple[str, ...] = ()
    rows: tuple[dict[str, Any], ...] = ()
    nodes: tuple[WitnessNode, ...] = ()
    edges: tuple[WitnessEdge, ...] = ()
    derivations: tuple[Derivation, ...] = ()
    members: tuple[RowMembers, ...] = ()
    # For a LIMIT without ORDER BY that returned as many rows as it allows: whether the query has
    # more rows, so that the database chose which ones to return. None: not such a query, or not
    # known.
    limit_cut: bool | None = None
    # True when every match of the query was considered, so each kept derivation is a smallest one.
    minimal: bool = False
    # Why some rows have no derivation (time limit, size limit, ...); empty when none is missing.
    gaps: tuple[str, ...] = ()


class ClauseSupport(_Frozen):
    """What the recorded edges say about one HARD clause of a ranked answer.

    PATH: `path` (edge ids) joins the answer to `anchor`, a node the clause names.
    MISSING: the clause names nodes, but no path to one of them is recorded.
    SELF: the only node the clause names is the answer itself, which supports nothing.
    UNANCHORED: no node is known for the clause, so no edge can support it.
    UNCHECKED: an absence or an order, which no path can show.
    """

    clause_id: str
    status: Literal["PATH", "MISSING", "SELF", "UNANCHORED", "UNCHECKED"]
    # The clause has to name an entity (ANCHOR_ENTITY), so UNANCHORED means it was never found.
    names_entity: bool = False
    # Nodes the clause was resolved to; more than one leaves open which of them is meant.
    candidates: int = Field(default=1, ge=0)
    # Whether the question contains the name of `anchor`; None without an anchor or a question.
    in_question: bool | None = None
    anchor: str | None = None
    path: tuple[str, ...] = ()
    # TRACE: seen by the agent; READ: read afterwards along relation types the agent had used.
    source: Literal["TRACE", "READ"] | None = None


class AnswerCover(_Frozen):
    """Clause cover of the first ranked answer. Weaker than why-provenance: it shows that the
    answer is connected to what the question names, not that the answer follows from a query."""

    answer: str
    nodes: tuple[WitnessNode, ...] = ()
    edges: tuple[WitnessEdge, ...] = ()
    clauses: tuple[ClauseSupport, ...] = ()


class ClauseMatch(_Frozen):
    """A HARD clause and the part of the executed query that stands for it (None: no part)."""

    clause_id: str
    part: str | None = None
    # The schema has several relations between these node types, so the text of the clause could
    # have meant another one.
    relation_ambiguous: bool = False


class QuestionMatch(_Frozen):
    """How the executed query covers the clause plan and the literals of the question."""

    clauses: tuple[ClauseMatch, ...] = ()
    # Numbers and quoted strings of the question that the query does not use.
    unused_literals: tuple[str, ...] = ()
    # Constants of the query that the question does not contain.
    foreign_constants: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not (
            self.unused_literals or self.foreign_constants
            or any(c.part is None for c in self.clauses)
        )


class EvidenceLevel(StrEnum):
    """How much of the answer the artifact's evidence supports (not whether it is correct)."""

    PROVEN = "PROVEN"
    EMPTY = "EMPTY"  # the recorded query returned nothing
    COVERED = "COVERED"
    TEXT_ONLY = "TEXT_ONLY"
    PARTIAL = "PARTIAL"
    NONE = "NONE"
