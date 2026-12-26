"""Stand-alone check of an `AnswerProof`, for readers who do not trust the code that built it.

Only the recorded data types are imported: no compiler, schema registry, database driver or
extraction code (a test enforces this). Three independent levels:

1. `check_proof`: every row follows from the recorded nodes and edges by the recorded query.
   Needs only the artifact. Parts of the query that more data could overturn (absence, top-k,
   totals, an OPTIONAL MATCH that found nothing) are returned as `obligations`.
2. `check_in_graph`: every recorded node, edge and property is in the graph.
3. `check_certificates`: the obligations hold on that graph, by running the recorded query
   again, written out here from the artifact alone. A LIMIT is checked against the result
   without it.

What this shows is that the answer follows from the query that ran, not that the query is the
right reading of the question.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from witness_rag.contracts.graph_elements import WitnessEdge, WitnessNode
from witness_rag.contracts.proof import (
    UNWIND_VAR,
    AnswerCover,
    AnswerProof,
    Comparison,
    Derivation,
    EdgePattern,
    ExecutedQuery,
    MatchGroup,
    OutputColumn,
    PatternTest,
    Predicate,
    RowMembers,
)

Fetch = Callable[[str, dict[str, Any]], Sequence[Mapping[str, Any]]]

ABSENCE = "ABSENCE"
TOP_K = "TOP_K"
AGGREGATE_COMPLETE = "AGGREGATE_COMPLETE"
EMPTY_OPTIONAL = "EMPTY_OPTIONAL"
UNIQUE_NAMES = "UNIQUE_NAMES"
EMPTY_RESULT = "EMPTY_RESULT"
LIMIT_SLACK = "LIMIT_SLACK"

# Level 3 reads at most this many rows to check a LIMIT.
MAX_FULL_ROWS = 100_000
_SORT = "__sort"


class _Rejected(Exception):
    """A derivation that does not hold; the message says why."""


@dataclass(frozen=True)
class ProofReport:
    """Result of `check_proof`."""

    rows: int
    proven_rows: tuple[int, ...]
    # Aggregate rows whose members are only a sample: their value rests on a certificate.
    truncated_rows: tuple[int, ...]
    obligations: tuple[str, ...]
    errors: tuple[str, ...]
    gaps: tuple[str, ...]
    # A LIMIT without ORDER BY cut the result: which rows came back was the database's choice.
    cut: bool

    @property
    def ok(self) -> bool:
        return not self.errors and len(self.proven_rows) == self.rows


# --- values and predicates -------------------------------------------------------------------


def _kind(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list | tuple):
        return "list"
    return type(value).__name__


def same(a: Any, b: Any) -> bool:
    """Equality of stored values: numbers by value, no other mixing of types."""
    if _kind(a) != _kind(b):
        return False
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, Mapping):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    return bool(a == b)


def _text(value: Any) -> str:
    """Cypher's toString()."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_text(v) for v in value) + "]"
    if isinstance(value, float) and value != 0 and not 1e-3 <= abs(value) < 1e7:
        mantissa, exponent = f"{Decimal(repr(value)).normalize():E}".split("E")
        return f"{mantissa}{'' if '.' in mantissa else '.0'}E{int(exponent)}"
    return str(value)


def _compare(op: str, stored: Any, value: Any) -> bool:
    if op == "=":
        return same(stored, value)
    if op == "!=":
        return value is not None and not same(stored, value)
    if op in ("<", "<=", ">", ">="):
        if _kind(stored) != _kind(value) or _kind(stored) not in ("number", "str", "bool"):
            return False
        return bool({
            "<": stored < value, "<=": stored <= value, ">": stored > value, ">=": stored >= value,
        }[op])
    if op == "IN":
        return isinstance(value, list | tuple) and any(same(stored, v) for v in value)
    if op == "ANY_IN_LIST":
        return (
            isinstance(value, list | tuple)
            and isinstance(stored, list | tuple)
            and any(same(x, v) for x in stored for v in value)
        )
    if op in ("CONTAINS", "STARTS_WITH", "ENDS_WITH"):
        if not isinstance(value, str) or isinstance(stored, Mapping):
            return False
        text, part = _text(stored).lower(), value.lower()
        if op == "CONTAINS":
            return part in text
        return text.startswith(part) if op == "STARTS_WITH" else text.endswith(part)
    return False


def holds(pred: Predicate, stored: Any) -> bool:
    """Whether a stored property value (None: missing) satisfies `pred`, as Cypher's WHERE does."""
    if pred.op == "IS_NULL":
        return stored is None
    if pred.op == "IS_NOT_NULL":
        return stored is not None
    if stored is None:
        return pred.or_null
    return _compare(pred.op, stored, pred.value)


# --- level 1: replay on the witness ----------------------------------------------------------


class _Witness:
    def __init__(self, proof: AnswerProof) -> None:
        self.nodes = {n.element_id: n for n in proof.nodes}
        self.edges = {e.edge_id: e for e in proof.edges}
        self.used: set[str] = set()

    def node(self, eid: str | None) -> WitnessNode:
        if eid is None or eid not in self.nodes:
            raise _Rejected(f"node {eid} is not in the witness")
        self.used.add(eid)
        return self.nodes[eid]

    def edge(self, eid: str | None) -> WitnessEdge:
        if eid is None or eid not in self.edges:
            raise _Rejected(f"edge {eid} is not in the witness")
        self.used.add(eid)
        return self.edges[eid]

    def value(self, eid: str | None, prop: str) -> Any:
        """A property of a bound node or edge; None for an unbound optional variable."""
        if eid is None:
            return None
        element = self.edge(eid) if eid in self.edges else self.node(eid)
        if prop not in element.projected_props:
            raise _Rejected(f"property {prop} of {eid} is not recorded")
        return element.projected_props[prop]


def _check_edge(w: _Witness, pat: EdgePattern, src: str | None, eid: str | None,
                tgt: str | None) -> None:
    edge = w.edge(eid)
    w.node(src)
    target = w.node(tgt)
    if edge.rel_type != pat.rel_type:
        raise _Rejected(f"edge {eid} is {edge.rel_type}, not {pat.rel_type}")
    forward, backward = (edge.src, edge.tgt) == (src, tgt), (edge.src, edge.tgt) == (tgt, src)
    if not {"OUT": forward, "IN": backward, "BOTH": forward or backward}[pat.direction]:
        raise _Rejected(f"edge {eid} does not join {pat.src} and {pat.tgt} as {pat.direction}")
    if pat.tgt_label is not None and pat.tgt_label not in target.labels:
        raise _Rejected(f"node {tgt} is not a {pat.tgt_label}")


def _check_predicate(w: _Witness, pred: Predicate, eid: str | None) -> None:
    if not holds(pred, w.value(eid, pred.prop)):
        raise _Rejected(f"{pred.var}.{pred.prop} {pred.op} {pred.value!r} is false for {eid}")


def _group_vars(group: MatchGroup) -> set[str]:
    return {*group.node_labels, *group.id_in, *(v for e in group.edges for v in
                                                (e.src, e.rel, e.tgt))}


def _check_group(w: _Witness, group: MatchGroup, b: Mapping[str, str | None]) -> None:
    for var, label in group.node_labels.items():
        if label not in w.node(b[var]).labels:
            raise _Rejected(f"node {b[var]} is not a {label}")
    for pat in group.edges:
        _check_edge(w, pat, b[pat.src], b[pat.rel], b[pat.tgt])
    rels = [b[pat.rel] for pat in group.edges]
    if len(set(rels)) != len(rels):
        raise _Rejected("one MATCH uses the same edge twice")
    for pred in group.where:
        _check_predicate(w, pred, b[pred.var])
    for var, ids in group.id_in.items():
        if b[var] not in ids:
            raise _Rejected(f"{var} is not one of the given nodes")
    for low, high in group.id_less:
        first, second = b[low], b[high]
        if first is None or second is None or not first < second:
            raise _Rejected(f"{low} and {high} are not in id order")


def _check_match(w: _Witness, query: ExecutedQuery, d: Derivation) -> bool:
    """Check one derivation against the whole MATCH part; True if an optional part is empty."""
    wanted = set().union(*(_group_vars(g) for g in query.groups))
    if set(d.bindings) != wanted:
        raise _Rejected(f"binds {sorted(d.bindings)}, the query has {sorted(wanted)}")
    empty_optional = False
    seen: set[str] = set()
    for group in query.groups:
        new = _group_vars(group) - seen
        seen |= new
        if group.optional and all(d.bindings[v] is None for v in new):
            empty_optional = True
        else:
            _check_group(w, group, d.bindings)
    if bool(query.any_of) != (d.branch is not None):
        raise _Rejected("a query with alternatives needs exactly one of them")
    if d.branch is not None:
        index, eid, tgt = d.branch
        if not 0 <= index < len(query.any_of):
            raise _Rejected(f"no alternative {index}")
        _check_test(w, query.any_of[index], d.bindings, eid, tgt)
    if query.unwind is not None:
        items = w.value(d.bindings[query.unwind[0]], query.unwind[1])
        options = items if isinstance(items, list | tuple) else [items]
        if d.unwind_value is None or not any(same(d.unwind_value, x) for x in options):
            raise _Rejected(f"{d.unwind_value!r} is not an item of {query.unwind[1]}")
    return empty_optional


def _check_test(w: _Witness, test: PatternTest, b: Mapping[str, str | None], eid: str,
                tgt: str) -> None:
    _check_edge(w, test.edge, b[test.edge.src], eid, tgt)
    if test.target_ids is not None and tgt not in test.target_ids:
        raise _Rejected(f"{tgt} is not one of the given nodes")
    for pred in test.where:
        bound = {test.edge.rel: eid, test.edge.tgt: tgt}
        _check_predicate(w, pred, bound.get(pred.var, b.get(pred.var)))


def _check_columns(w: _Witness, query: ExecutedQuery, d: Derivation, row: Mapping[str, Any]
                   ) -> None:
    for col in query.columns:
        if col.name not in row:
            raise _Rejected(f"the row has no column {col.name}")
        cell = row[col.name]
        if col.var == UNWIND_VAR:
            ok = same(cell, d.unwind_value)
        elif col.prop is not None:
            ok = same(cell, w.value(d.bindings[col.var], col.prop))
        else:
            eid = d.bindings[col.var]
            if eid is None:
                ok = cell is None
            else:
                props = {k: v for k, v in w.node(eid).projected_props.items() if v is not None}
                ok = isinstance(cell, Mapping) and same(dict(cell), props)
        if not ok:
            raise _Rejected(f"column {col.name} is {cell!r} in the row but not in the witness")
    expected = {c.name for c in query.columns}
    if query.aggregate is not None:
        expected.add(query.aggregate.name)
    if set(row) != expected:
        raise _Rejected(f"the row has columns {sorted(row)}, the query returns {sorted(expected)}")


def _key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _check_rows_differ(query: ExecutedQuery, rows: Sequence[Mapping[str, Any]],
                       derivations: Sequence[Derivation]) -> list[str]:
    """Rows with equal values must be separate results: other nodes, or other matches."""
    copies = {k for k, n in Counter(_key(r) for r in rows).items() if n > 1}
    if not copies:
        return []
    if query.distinct == "value" or query.aggregate is not None:
        return ["the query returns distinct rows but a row is listed twice"]
    owner: dict[str, int] = {}
    for d in derivations:
        if _key(rows[d.row]) not in copies:
            continue
        part: Any = (
            [d.bindings.get(v) for v in query.row_vars]
            if query.distinct == "node" else [d.bindings, d.branch, d.unwind_value]
        )
        if owner.setdefault(_key([rows[d.row], part]), d.row) != d.row:
            return [f"rows {owner[_key([rows[d.row], part])]} and {d.row} are the same result"]
    return []


def _aggregate_value(fn: str, values: list[Any]) -> Any:
    if fn in ("COUNT", "COUNT_DISTINCT"):
        return len(values)
    if fn == "COLLECT":
        return sorted(values, key=_key)
    if fn == "SUM":
        return math.fsum(values)
    return math.fsum(values) / len(values) if values else None


def _check_aggregate(w: _Witness, query: ExecutedQuery, row: Mapping[str, Any],
                     derivations: Sequence[Derivation], members: RowMembers | None) -> bool:
    """Recompute an aggregate from its members; True when only a sample of them is recorded."""
    agg = query.aggregate
    assert agg is not None
    if members is None:
        raise _Rejected("no member count is recorded")
    values: dict[str, Any] = {}
    for d in derivations:
        eid = d.bindings.get(agg.var) if agg.var != UNWIND_VAR else None
        value = (
            d.unwind_value if agg.var == UNWIND_VAR
            else eid if agg.prop is None else w.value(eid, agg.prop)
        )
        if value is None:  # aggregates skip nulls
            continue
        key = _key(value) if agg.distinct else _key([d.bindings, d.unwind_value])
        if key in values:
            raise _Rejected(f"member {value!r} is counted twice")
        values[key] = value
    if len(values) != members.recorded or members.recorded > members.total:
        raise _Rejected(
            f"{len(values)} members are derived, {members.recorded} of {members.total} recorded"
        )
    result, found = row[agg.name], list(values.values())
    if agg.fn in ("MIN", "MAX"):
        op = "<" if agg.fn == "MIN" else ">"
        if members.total and not any(same(v, result) for v in found):
            raise _Rejected(f"no member has the value {result!r}")
        if any(_compare(op, v, result) for v in found):
            raise _Rejected(f"a member is beyond the {agg.fn} {result!r}")
        return False
    if members.recorded < members.total:
        if not found:
            raise _Rejected("no member is recorded")
        if agg.fn in ("COUNT", "COUNT_DISTINCT") and not same(result, members.total):
            raise _Rejected(f"the count is {result!r}, the certificate says {members.total}")
        return True
    value = _aggregate_value(agg.fn, found)
    got = sorted(result, key=_key) if isinstance(result, list) else result
    close = (
        isinstance(value, int | float)
        and isinstance(got, int | float)
        and not isinstance(got, bool)
        and math.isclose(value, got, rel_tol=1e-9, abs_tol=1e-9)
    )
    if not (close or same(value, got)):
        raise _Rejected(f"{agg.fn} of the members is {value!r}, the row says {result!r}")
    return False


def _check_comparison(w: _Witness, cmp: Comparison, d: Derivation, row: Mapping[str, Any]) -> None:
    if set(d.bindings) != {"a", "b"}:
        raise _Rejected("a comparison binds exactly a and b")
    for var, name in zip("ab", cmp.names, strict=True):
        if cmp.label not in w.node(d.bindings[var]).labels or not same(
            w.value(d.bindings[var], "name"), name
        ):
            raise _Rejected(f"{d.bindings[var]} is not the {cmp.label} {name!r}")
    left, right = (w.value(d.bindings[v], cmp.prop) for v in "ab")
    if cmp.op in ("GREATER", "LESS"):
        first = left is not None and _compare(">" if cmp.op == "GREATER" else "<", left, right)
        value: Any = cmp.names[0] if first else cmp.names[1]
    elif left is None or right is None:
        value = None
    else:
        value = left - right if cmp.op == "DIFFERENCE" else same(left, right)
    if set(row) != {"answer"} or not same(row["answer"], value):
        raise _Rejected(f"the comparison gives {value!r}, the row says {dict(row)!r}")


def _open_limit(query: ExecutedQuery, rows: int) -> bool:
    """An unsorted LIMIT that returned all it allows. An aggregate over everything is one row."""
    return (
        query.limit == rows and query.sort is None
        and not (query.aggregate is not None and not query.columns)
    )


def _obligations(proof: AnswerProof, empty_optional: bool) -> tuple[str, ...]:
    query, rows = proof.query, len(proof.rows)
    needed = {
        ABSENCE: bool(query.absent),
        TOP_K: query.limit is not None and query.sort is not None,
        AGGREGATE_COMPLETE: query.aggregate is not None,
        EMPTY_OPTIONAL: empty_optional,
        UNIQUE_NAMES: query.compare is not None,
        EMPTY_RESULT: rows == 0,
        LIMIT_SLACK: _open_limit(query, rows) and proof.limit_cut is False,
    }
    return tuple(name for name, needs in needed.items() if needs)


def check_proof(proof: AnswerProof) -> ProofReport:
    """Level 1: replay every row on the recorded nodes and edges alone."""
    query, w = proof.query, _Witness(proof)
    errors: list[str] = []
    if len(w.nodes) != len(proof.nodes) or len(w.edges) != len(proof.edges):
        errors.append("an element id is listed twice")
    by_row: dict[int, list[Derivation]] = defaultdict(list)
    for d in proof.derivations:
        by_row[d.row].append(d)
    if any(i >= len(proof.rows) for i in by_row):
        errors.append("a derivation belongs to no row")
    members = {m.row: m for m in proof.members}
    proven: list[int] = []
    truncated: list[int] = []
    empty_optional = False
    for i, row in enumerate(proof.rows):
        found = by_row.get(i, [])
        no_match = (
            query.aggregate is not None and not query.columns
            and i in members and members[i].total == 0
        )
        if not found and not no_match:
            if not proof.gaps:
                errors.append(f"row {i} has no derivation")
            continue
        try:
            for d in found:
                if query.compare is not None:
                    _check_comparison(w, query.compare, d, row)
                else:
                    empty_optional |= _check_match(w, query, d)
                    _check_columns(w, query, d, row)
            if query.aggregate is not None and _check_aggregate(
                w, query, row, found, members.get(i)
            ):
                truncated.append(i)
            for cond in query.having:
                if row.get(cond.column) is None or not _compare(
                    cond.op, row[cond.column], cond.value
                ):
                    raise _Rejected(f"{cond.column} {cond.op} {cond.value!r} is false")
        except (_Rejected, KeyError, TypeError) as exc:
            errors.append(f"row {i}: {exc}")
        else:
            proven.append(i)
    if all(0 <= d.row < len(proof.rows) for d in proof.derivations):
        errors.extend(_check_rows_differ(query, proof.rows, proof.derivations))
    unused = (w.nodes.keys() | w.edges.keys()) - w.used
    if unused and not errors:
        errors.append(f"{len(unused)} recorded elements support no row, e.g. {min(unused)}")
    return ProofReport(
        rows=len(proof.rows), proven_rows=tuple(proven), truncated_rows=tuple(truncated),
        obligations=_obligations(proof, empty_optional), errors=tuple(errors), gaps=proof.gaps,
        cut=_open_limit(query, len(proof.rows)) and proof.limit_cut is not False,
    )


def check_answer(proof: AnswerProof, answer_rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """The final answer only drops columns, repeats and list nesting from the proven rows."""
    if proof.rows and not answer_rows:
        return ("the answer is empty but the query has rows",)
    errors = []
    by_values: dict[tuple[str, ...], dict[str, Mapping[str, Any]]] = {}
    for i, row in enumerate(answer_rows):
        # Look the row up by its values first: comparing every pair takes too long on long tables.
        columns = tuple(sorted(row))
        if columns not in by_values:
            by_values[columns] = {
                _key([full[c] for c in columns]): full
                for full in proof.rows if all(c in full for c in columns)
            }
        twin = by_values[columns].get(_key([row[c] for c in columns]))
        if twin is not None and all(same(v, twin[c]) for c, v in row.items()):
            continue
        covered = any(
            all(c in full and same(v, full[c]) for c, v in row.items())
            or (
                len(row) == 1
                and all(isinstance(full.get(c), list) and any(same(v, x) for x in full[c])
                        for c, v in row.items())
            )
            for full in proof.rows
        )
        if not covered:
            errors.append(f"answer row {i} is not part of any query row")
    return tuple(errors)


def check_cover(cover: AnswerCover) -> tuple[str, ...]:
    """Level 1 for a ranked answer: every PATH clause has a simple path of recorded edges from
    the answer to another node, and nothing else is recorded."""
    nodes = {n.element_id for n in cover.nodes}
    edges = {e.edge_id: e for e in cover.edges}
    errors: list[str] = []
    used_nodes: set[str] = {cover.answer}
    used_edges: set[str] = set()
    for c in cover.clauses:
        if c.status != "PATH":
            if c.path:
                errors.append(f"clause {c.clause_id} is {c.status} but lists a path")
            continue
        at, visited = cover.answer, [cover.answer]
        for eid in c.path:
            edge = edges.get(eid)
            if edge is None or at not in (edge.src, edge.tgt):
                errors.append(f"clause {c.clause_id}: edge {eid} does not continue the path")
                break
            at = edge.tgt if at == edge.src else edge.src
            visited.append(at)
        else:
            if at != c.anchor or at == cover.answer or len(set(visited)) != len(visited):
                errors.append(f"clause {c.clause_id}: no path from the answer to {c.anchor}")
        used_nodes.update(visited)
        used_edges.update(c.path)
    if len(edges) != len(cover.edges) or len(nodes) != len(cover.nodes):
        errors.append("an element id is listed twice")
    if nodes != used_nodes or edges.keys() != used_edges:
        errors.append("the recorded elements are not exactly those of the paths")
    return tuple(errors)


def removable_edges(cover: AnswerCover) -> tuple[str, ...]:
    """Edges without which every PATH clause still has a path; none means nothing is superfluous.

    The recorded paths are shortest ones, chosen clause by clause, which does not guarantee it.
    """
    goals = {c.anchor for c in cover.clauses if c.status == "PATH"}
    out = []
    for skipped in cover.edges:
        reached, grew = {cover.answer}, True
        while grew:
            grew = False
            for e in cover.edges:
                if e is not skipped and (e.src in reached) != (e.tgt in reached):
                    reached |= {e.src, e.tgt}
                    grew = True
        if goals <= reached:
            out.append(skipped.edge_id)
    return tuple(out)


# --- level 2: the witness is in the graph -----------------------------------------------------

NODES_CYPHER = (
    "UNWIND $ids AS id MATCH (n) WHERE elementId(n) = id "
    "RETURN id, labels(n) AS labels, properties(n) AS props"
)
EDGES_CYPHER = (
    "UNWIND $ids AS id MATCH ()-[r]->() WHERE elementId(r) = id "
    "RETURN id, elementId(startNode(r)) AS src, elementId(endNode(r)) AS tgt, "
    "type(r) AS rel_type, properties(r) AS props"
)


def _props_differ(recorded: Mapping[str, Any], stored: Mapping[str, Any]) -> bool:
    return any(not same(v, stored.get(k)) for k, v in recorded.items())


def check_in_graph(proof: AnswerProof | AnswerCover, fetch: Fetch) -> tuple[str, ...]:
    """Level 2: `fetch(cypher, params)` reads the graph; values must be JSON-like."""
    errors = []
    nodes = {r["id"]: r for r in fetch(NODES_CYPHER, {"ids": [n.element_id for n in proof.nodes]})}
    edges = {r["id"]: r for r in fetch(EDGES_CYPHER, {"ids": [e.edge_id for e in proof.edges]})}
    for n in proof.nodes:
        row = nodes.get(n.element_id)
        if row is None or not set(n.labels) <= set(row["labels"]) or _props_differ(
            n.projected_props, row["props"]
        ):
            errors.append(f"node {n.element_id} is not in the graph as recorded")
    for e in proof.edges:
        row = edges.get(e.edge_id)
        if (
            row is None
            or (row["src"], row["tgt"], row["rel_type"]) != (e.src, e.tgt, e.rel_type)
            or _props_differ(e.projected_props, row["props"])
        ):
            errors.append(f"edge {e.edge_id} is not in the graph as recorded")
    return tuple(errors)


# --- level 3: the obligations hold on the graph ------------------------------------------------


def _q(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


class _Writer:
    """Writes the recorded query as Cypher, from the artifact alone."""

    def __init__(self) -> None:
        self.params: dict[str, Any] = {}

    def param(self, value: Any) -> str:
        name = f"c{len(self.params)}"
        self.params[name] = value
        return f"${name}"

    def predicate(self, p: Predicate) -> str:
        lhs = f"{_q(p.var)}.{_q(p.prop)}"
        if p.op in ("IS_NULL", "IS_NOT_NULL"):
            return f"{lhs} {p.op.replace('_', ' ')}"
        value = self.param(p.value)
        if p.op in ("CONTAINS", "STARTS_WITH", "ENDS_WITH"):
            return f"toLower(toString({lhs})) {p.op.replace('_', ' ')} toLower({value})"
        if p.op == "ANY_IN_LIST":
            return f"any(x IN {lhs} WHERE x IN {value})"
        rhs = f"date({value})" if p.is_date and p.op != "IN" else value
        test = f"{lhs} {'<>' if p.op == '!=' else p.op} {rhs}"
        return f"({test} OR {lhs} IS NULL)" if p.or_null else test

    def edge(self, e: EdgePattern) -> str:
        left, right = {"OUT": ("-", "->"), "IN": ("<-", "-"), "BOTH": ("-", "-")}[e.direction]
        label = f":{_q(e.tgt_label)}" if e.tgt_label else ""
        return f"({_q(e.src)}){left}[{_q(e.rel)}:{_q(e.rel_type)}]{right}({_q(e.tgt)}{label})"

    def test(self, t: PatternTest) -> str:
        conds = [self.predicate(p) for p in t.where]
        if t.target_ids is not None:
            conds.append(f"elementId({_q(t.edge.tgt)}) IN {self.param(list(t.target_ids))}")
        where = f" WHERE {' AND '.join(conds)}" if conds else ""
        return f"EXISTS {{ MATCH {self.edge(t.edge)}{where} }}"

    def match(self, query: ExecutedQuery) -> str:
        parts = []
        for i, g in enumerate(query.groups):
            patterns = [f"({_q(v)}:{_q(lb)})" for v, lb in g.node_labels.items()]
            patterns += [self.edge(e) for e in g.edges]
            conds = [self.predicate(p) for p in g.where]
            conds += [f"elementId({_q(v)}) IN {self.param(list(ids))}"
                      for v, ids in g.id_in.items()]
            conds += [f"elementId({_q(a)}) < elementId({_q(b)})" for a, b in g.id_less]
            if i == 0 and query.any_of:
                conds.append("(" + " OR ".join(self.test(t) for t in query.any_of) + ")")
            bound = set().union(*(_group_vars(x) for x in query.groups[:i]))
            conds += [f"NOT {self.test(t)}" for t in query.absent
                      if t.edge.src in _group_vars(g) - bound]
            parts.append(("OPTIONAL " if g.optional else "") + "MATCH " + ", ".join(patterns)
                         + (f" WHERE {' AND '.join(conds)}" if conds else ""))
        return " ".join(parts)

    def query(self, query: ExecutedQuery) -> str:
        if query.compare is not None:
            return self.comparison(query.compare)
        parts = [self.match(query)]
        if query.unwind is not None:
            var, prop = query.unwind
            parts.append(f"UNWIND {_q(var)}.{_q(prop)} AS {_q(UNWIND_VAR)}")
        items = [
            (_q(c.var) if c.prop is None else f"{_q(c.var)}.{_q(c.prop)}") + f" AS {_q(c.name)}"
            for c in query.columns
        ]
        if (agg := query.aggregate) is not None:
            inner = _q(agg.var) + (f".{_q(agg.prop)}" if agg.prop is not None else "")
            fn = "count" if agg.fn in ("COUNT", "COUNT_DISTINCT") else agg.fn.lower()
            items.append(f"{fn}({'DISTINCT ' if agg.distinct else ''}{inner}) AS {_q(agg.name)}")
        if query.having:
            names = [_q(c.name) for c in query.columns]
            names += [_q(agg.name)] if agg is not None else []
            conds = [f"{_q(h.column)} {'<>' if h.op == '!=' else h.op} {self.param(h.value)}"
                     for h in query.having]
            parts.append(f"WITH {', '.join(items)} WHERE {' AND '.join(conds)} "
                         f"RETURN {', '.join(names)}")
        elif query.distinct == "node" and agg is None:
            parts.append(f"WITH DISTINCT {', '.join(_q(v) for v in query.row_vars)} "
                         f"RETURN {', '.join(items)}")
        else:
            distinct = "DISTINCT " if query.distinct == "value" and agg is None else ""
            parts.append(f"RETURN {distinct}{', '.join(items)}")
        if (sort := query.sort) is not None:
            by = _q(sort.column) if sort.column is not None else f"{_q(sort.var or '')}" + (
                f".{_q(sort.prop)}" if sort.prop is not None else "")
            parts.append(f"ORDER BY {by} {'DESC' if sort.descending else 'ASC'}")
        if query.limit is not None:
            parts.append(f"LIMIT {self.param(query.limit)}")
        return " ".join(parts)

    def comparison(self, cmp: Comparison) -> str:
        return (f"MATCH (n:{_q(cmp.label)}) WHERE n.name IN {self.param(list(cmp.names))} "
                "RETURN n.name AS name, count(n) AS n")


def restated_cypher(query: ExecutedQuery) -> tuple[str, dict[str, Any]]:
    """The recorded query as Cypher, for people and for `check_certificates`."""
    writer = _Writer()
    return writer.query(query), writer.params


def check_certificates(proof: AnswerProof, fetch: Fetch) -> tuple[str, ...]:
    """Level 3: the recorded query, run again, returns the recorded rows.

    The database may choose other rows than before only among those that tie at the cut of a
    LIMIT, so a difference there is checked against the result without the LIMIT.
    """
    query = proof.query
    rows = [dict(r) for r in fetch(*restated_cypher(query))]
    if query.compare is not None:
        many = [r["name"] for r in rows if r["n"] != 1]
        return (f"more than one node is named {many[0]!r}",) if many else ()
    want, got = Counter(_key(r) for r in proof.rows), Counter(_key(r) for r in rows)
    slack = LIMIT_SLACK in _obligations(proof, False)
    if want == got and not slack:
        return ()
    if query.limit is None or len(proof.rows) < query.limit:
        missing, extra = sum((want - got).values()), sum((got - want).values())
        return (f"the query now lacks {missing} recorded rows and returns {extra} others",)
    return _check_cut(proof, fetch, slack)


def _check_cut(proof: AnswerProof, fetch: Fetch, slack: bool) -> tuple[str, ...]:
    """The recorded rows are the first `limit` of the whole result, in some order of its ties."""
    query, k = proof.query, len(proof.rows)
    update: dict[str, Any] = {"limit": MAX_FULL_ROWS + 1}
    column = None
    if (sort := query.sort) is not None:
        column = sort.column
        if column is None:
            column = _SORT
            key = OutputColumn(name=_SORT, var=sort.var or "", prop=sort.prop)
            update["columns"] = (*query.columns, key)
    full = [dict(r) for r in fetch(*restated_cypher(query.model_copy(update=update)))]
    if len(full) > MAX_FULL_ROWS:
        return (f"the query has more than {MAX_FULL_ROWS} rows without its limit",)
    if slack and len(full) != k:
        return (f"the limit is said to cut nothing, but the query has {len(full)} rows, not {k}",)
    want = Counter(_key(r) for r in proof.rows)
    keys = [_key(r[column]) if column is not None else "" for r in full]
    for r in full:
        r.pop(_SORT, None)
    if len(full) < k:
        return (f"the query has {len(full)} rows, fewer than the {k} recorded",)
    cut = keys[k - 1] if k else ""
    before = Counter(_key(r) for r, key in zip(full[:k], keys, strict=False) if key != cut)
    tied = Counter(_key(r) for r, key in zip(full, keys, strict=True) if key == cut)
    if before - want or (want - before) - tied:
        return ("the recorded rows are not the first ones of the whole result",)
    return ()
