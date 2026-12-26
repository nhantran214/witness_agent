"""Read back, for every row of an executed AGGREGATE_PROJECT, a smallest derivation of it.

The query sent here is the executed one: the same MATCH / WHERE text and parameters, returning
the output columns together with the ids of every matched node and edge (query rewriting for
why-provenance). It is only restricted to the rows that were returned. Per row (per member of an
aggregate) the match with the fewest edges, then nodes, is kept. When there are too many matches
to list, the database picks one per row and the proof is marked as not minimal. Whatever could
not be read is named in `gaps`; a missing derivation is never silent.
"""

from __future__ import annotations

import itertools
import json
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from witness_rag.compiler.ast_compiler import CompiledQuery
from witness_rag.compiler.sandbox import SandboxViolationError
from witness_rag.contracts.graph_elements import WitnessEdge, WitnessNode
from witness_rag.contracts.proof import (
    UNWIND_VAR,
    AnswerProof,
    Derivation,
    ExecutedQuery,
    RowMembers,
)
from witness_rag.neo4j.schema_registry import escape_cypher_identifier
from witness_rag.operators.executor import GraphQueryClient
from witness_rag.witness.checker import check_proof

MAX_MATCHES = 5_000
MAX_MEMBERS = 50
# All matching queries of one answer share this limit; what they did not reach becomes a gap.
QUERY_TIMEOUT_S = 5.0
_D = "`__d`"
_TOTAL = "`__total`"


@dataclass(frozen=True)
class _Match:
    """One match of the query: ids in variable order, chosen alternative, unwound item."""

    ids: tuple[str | None, ...]
    branch: tuple[int, str, str] | None
    item: Any

    def size(self, rel_flags: Sequence[bool]) -> tuple[int, int, str]:
        edges = {i for i, rel in zip(self.ids, rel_flags, strict=True) if rel and i is not None}
        nodes = {i for i, rel in zip(self.ids, rel_flags, strict=True) if not rel and i}
        if self.branch is not None:
            edges.add(self.branch[1])
            nodes.add(self.branch[2])
        return len(edges), len(nodes), _key([self.ids, self.branch, self.item])


def _key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _variables(query: ExecutedQuery) -> list[tuple[str, bool]]:
    """(variable, is an edge) in the order of the MATCH part."""
    out: dict[str, bool] = {}
    for group in query.groups:
        out.update(dict.fromkeys((v for v in group.node_labels if v not in out), False))
        for e in group.edges:
            for var, rel in ((e.src, False), (e.rel, True), (e.tgt, False)):
                out.setdefault(var, rel)
    return list(out.items())


def _expr(var: str, prop: str | None) -> str:
    # The executed text names variables without backticks; they are the same identifiers.
    return var if prop is None else f"{var}.{escape_cypher_identifier(prop)}"


def read_nodes(client: GraphQueryClient, wanted: Mapping[str, set[str] | None]
               ) -> tuple[WitnessNode, ...]:
    """Nodes with the given properties (None: all); a property the node lacks is None."""
    if not wanted:
        return ()
    out = []
    for r in client.hydrate_nodes_by_element_ids(sorted(wanted)).rows:
        eid, stored = str(r["element_id"]), dict(r.get("props") or {})
        props = wanted[eid]
        out.append(WitnessNode(
            domain_id=r["domain_id"], element_id=eid, labels=tuple(r.get("labels") or ()),
            projected_props=(
                stored if props is None else {p: stored.get(p) for p in sorted(props)}
            ),
        ))
    return tuple(sorted(out, key=lambda n: n.element_id))


def read_edges(client: GraphQueryClient, wanted: Mapping[str, set[str]]
               ) -> tuple[WitnessEdge, ...]:
    """Edges in the direction the graph stores, with the given properties."""
    if not wanted:
        return ()
    rows = client.execute_read_safe(
        "UNWIND $ids AS id MATCH ()-[r]->() WHERE elementId(r) = id "
        "RETURN elementId(r) AS edge_id, elementId(startNode(r)) AS src, "
        "elementId(endNode(r)) AS tgt, type(r) AS rel_type, properties(r) AS props",
        {"ids": sorted(wanted)}, timeout_s=QUERY_TIMEOUT_S, retry=False,
    ).rows
    edges = [
        WitnessEdge(
            edge_id=r["edge_id"], src=r["src"], tgt=r["tgt"], rel_type=r["rel_type"],
            projected_props={p: (r["props"] or {}).get(p) for p in sorted(wanted[r["edge_id"]])},
        )
        for r in rows
    ]
    return tuple(sorted(edges, key=lambda e: e.edge_id))


class _ProofReader:
    def __init__(self, client: GraphQueryClient, compiled: CompiledQuery,
                 rows: Sequence[Mapping[str, Any]], *, max_members: int, max_matches: int) -> None:
        assert compiled.query is not None
        self.client = client
        self.compiled = compiled
        self.query = compiled.query
        self.rows = [dict(r) for r in rows]
        self.max_members = max_members
        self.max_matches = max_matches
        self.vars = _variables(self.query)
        self.rel_flags = [rel for _, rel in self.vars]
        self.gaps: list[str] = []
        self.minimal = True
        self.deadline = time.monotonic() + QUERY_TIMEOUT_S

    # -- the rewritten query ------------------------------------------------------------------

    def _match_list(self) -> str:
        """The list that identifies one match: ids, then alternatives, then the unwound item."""
        items = [f"elementId({v})" for v, _ in self.vars]
        for test, (pattern, where) in zip(
            self.query.any_of, self.compiled.alternative_texts, strict=True
        ):
            ids = f"[elementId({test.edge.rel}), elementId({test.edge.tgt})]"
            items.append(f"head([{pattern}{where} | {ids}])")
        if self.query.unwind is not None:
            items.append(UNWIND_VAR)
        return f"[{', '.join(items)}]"

    def _prefix(self, params: dict[str, Any], extra: Sequence[str] = ()) -> str:
        """The executed MATCH part, kept to the matches of the returned rows."""
        conds = list(extra)
        for i, col in enumerate(self.query.columns):
            values = [r.get(col.name) for r in self.rows]
            expr = _expr(col.var, col.prop)
            if all(isinstance(v, str) for v in values):
                expr = f"toStringOrNull({expr})"  # also matches a date shown as text
            elif not all(isinstance(v, int) and not isinstance(v, bool) for v in values):
                continue
            params[f"row_{i}"] = list(dict.fromkeys(values))
            conds.append(f"{expr} IN $row_{i}")
        text = self.compiled.match_text
        return f"{text} WITH * WHERE {' AND '.join(conds)}" if conds else text

    def _columns(self) -> str:
        return "".join(
            f"{_expr(c.var, c.prop)} AS {escape_cypher_identifier(c.name)}, "
            for c in self.query.columns
        )

    def _names(self) -> str:
        return "".join(f"{escape_cypher_identifier(c.name)}, " for c in self.query.columns)

    def _run(self, cypher: str, params: dict[str, Any]) -> list[dict[str, Any]] | None:
        left = self.deadline - time.monotonic()
        if left <= 0:
            self.gaps.append("witness query stopped: TIME_LIMIT")
            return None
        try:
            return self.client.execute_read_safe(
                cypher, {**self.compiled.params, **params}, timeout_s=left, retry=False
            ).rows
        except SandboxViolationError as exc:
            self.gaps.append(f"witness query stopped: {exc.code}")
            return None

    def _parse(self, d: Sequence[Any]) -> _Match:
        n = len(self.vars)
        branches = d[n : n + len(self.query.any_of)]
        branch = next(((i, b[0], b[1]) for i, b in enumerate(branches) if b), None)
        return _Match(tuple(d[:n]), branch, d[-1] if self.query.unwind is not None else None)

    # -- choosing derivations -----------------------------------------------------------------

    def _binding(self, m: _Match, var: str) -> str | None:
        return m.ids[[v for v, _ in self.vars].index(var)]

    def _row_of(self, row: Mapping[str, Any]) -> str:
        return _key({c.name: row.get(c.name) for c in self.query.columns})

    def _derivation(self, row: int, m: _Match) -> Derivation:
        names = [v for v, _ in self.vars]
        return Derivation(row=row, bindings=dict(zip(names, m.ids, strict=True)), branch=m.branch,
                          unwind_value=m.item)

    def plain_rows(self) -> list[Derivation]:
        """One derivation per row of a query without aggregate."""
        params: dict[str, Any] = {}
        prefix, listed = self._prefix(params), self._match_list()
        found = self._run(
            f"{prefix} RETURN {self._columns()}{listed} AS {_D} LIMIT {self.max_matches + 1}",
            params,
        )
        if found is not None and len(found) > self.max_matches:
            self.minimal = False
            keys = "".join(
                f"elementId({v}) AS {escape_cypher_identifier(f'__k{i}')}, "
                for i, v in enumerate(self.query.row_vars)
            )
            found = (
                self._run(
                    f"{prefix} WITH {self._columns()}{keys}{listed} AS d "
                    f"RETURN {self._names()}{self._key_names()}head(collect(d)) AS {_D}", params,
                )
                if self.query.distinct != "none" else None
            )
        if found is None:
            self.gaps.append("no derivation could be read for the rows")
            return []
        best: dict[str, dict[str, _Match]] = defaultdict(dict)
        for r in found:
            m = self._parse(r["__d"])
            if self.query.distinct == "value":
                part = ""
            elif self.query.distinct == "node":
                part = _key([self._binding(m, v) for v in self.query.row_vars])
            else:
                part = _key([m.ids, m.branch, m.item])
            per_row = best[self._row_of(r)]
            if part not in per_row or m.size(self.rel_flags) < per_row[part].size(self.rel_flags):
                per_row[part] = m
        queues = {sig: iter(sorted(ms.items())) for sig, ms in best.items()}
        out = []
        for i, row in enumerate(self.rows):
            nxt = next(queues.get(self._row_of(row), iter(())), None)
            if nxt is not None:
                out.append(self._derivation(i, nxt[1]))
        if len(out) < len(self.rows):
            self.gaps.append(f"{len(self.rows) - len(out)} rows have no derivation")
        return out

    def _key_names(self) -> str:
        return "".join(
            f"{escape_cypher_identifier(f'__k{i}')}, " for i in range(len(self.query.row_vars))
        )

    def aggregate_rows(self) -> tuple[list[Derivation], list[RowMembers]]:
        """Derivations of (a sample of) the members of every aggregate row."""
        agg = self.query.aggregate
        assert agg is not None
        params: dict[str, Any] = {}
        prefix, listed = self._prefix(params), self._match_list()
        value = (
            f"elementId({agg.var})" if agg.prop is None and agg.var != UNWIND_VAR
            else _expr(agg.var, agg.prop)
        )
        found = self._run(
            f"{prefix} RETURN {self._columns()}{value} AS `__m`, {listed} AS {_D} "
            f"LIMIT {self.max_matches + 1}", params,
        )
        if found is None:
            return [], []
        groups: dict[str, dict[str, _Match]] = defaultdict(dict)
        totals: dict[str, int] = {}
        empty: dict[str, _Match] = {}
        extreme = agg.fn in ("MIN", "MAX")
        answers = {self._row_of(r): r.get(agg.name) for r in self.rows}
        if len(found) <= self.max_matches:
            seen: dict[str, set[str]] = defaultdict(set)
            for r in found:
                sig, m = self._row_of(r), self._parse(r["__d"])
                if r["__m"] is None:
                    if sig not in empty or m.size(self.rel_flags) < empty[sig].size(
                        self.rel_flags
                    ):
                        empty[sig] = m
                    continue
                member = _key(r["__m"]) if agg.distinct else _key([m.ids, m.branch, m.item])
                seen[sig].add(member)
                if extreme:
                    if _key(r["__m"]) != _key(answers.get(sig)):
                        continue
                    member = ""  # one member that attains the extreme is enough
                old = groups[sig].get(member)
                if old is None or m.size(self.rel_flags) < old.size(self.rel_flags):
                    groups[sig][member] = m
            totals = {sig: len(ms) for sig, ms in seen.items()}
        else:
            self.minimal = False
            sampled = self._sampled(prefix, value, listed, params)
            for r in sampled or ():
                sig = self._row_of(r)
                totals[sig] = r["__total"]
                groups[sig] = {str(i): self._parse(d) for i, d in enumerate(r["__ds"])}
            if any(self._row_of(r) not in groups for r in self.rows):
                # Rows whose aggregate had only nulls: any one match shows the group exists.
                for r in self._run(
                    f"{prefix} WITH {self._columns()}{value} AS m, {listed} AS d "
                    f"WITH {self._names()}count(m) AS n, head(collect(d)) AS {_D} WHERE n = 0 "
                    f"RETURN {self._names()}{_D}", params,
                ) or ():
                    empty[self._row_of(r)] = self._parse(r["__d"])
        out: list[Derivation] = []
        members: list[RowMembers] = []
        missing = 0
        for i, row in enumerate(self.rows):
            sig = self._row_of(row)
            chosen = sorted(groups[sig].values(), key=lambda m: m.size(self.rel_flags))
            chosen = chosen[: self.max_members]
            total = totals.get(sig, 0)
            if not chosen and sig in empty:
                out.append(self._derivation(i, empty[sig]))
            elif not chosen and (self.query.columns or found):
                missing += 1
                continue
            out.extend(self._derivation(i, m) for m in chosen)
            members.append(RowMembers(row=i, total=total, recorded=len(chosen)))
        if missing:
            self.gaps.append(f"{missing} aggregate rows have no derivation")
        return out, members

    def _sampled(self, prefix: str, value: str, listed: str, params: dict[str, Any]
                 ) -> list[dict[str, Any]] | None:
        """Per aggregate row, up to `max_members` members and their exact number."""
        agg = self.query.aggregate
        assert agg is not None
        base = f"{prefix} WITH {self._columns()}{value} AS m, {listed} AS d "
        base += "WHERE m IS NOT NULL "
        names = self._names()
        if agg.fn in ("MIN", "MAX"):
            order = "ASC" if agg.fn == "MIN" else "DESC"
            return self._run(
                f"{base}WITH {names}m, d ORDER BY m {order} "
                f"RETURN {names}collect(d)[..1] AS `__ds`, count(*) AS {_TOTAL}", params)
        if agg.distinct:
            base += f"WITH {names}m, head(collect(d)) AS d "
        return self._run(
            f"{base}RETURN {names}collect(d)[..{self.max_members}] AS `__ds`, "
            f"count(*) AS {_TOTAL}", params)

    def limit_cut(self) -> bool | None:
        """Whether an unsorted LIMIT left rows out, by asking the executed query for one more."""
        limit = self.query.limit
        if limit != len(self.rows) or self.query.sort is not None or (
            self.query.aggregate is not None and not self.query.columns
        ):
            return None
        name = self.compiled.cypher.rsplit("LIMIT $", 1)[1]
        left = self.deadline - time.monotonic()
        if left <= 0:
            return None
        try:
            found = self.client.execute_read_safe(
                self.compiled.cypher, {**self.compiled.params, name: limit + 1}, timeout_s=left,
                retry=False,
            ).rows
        except SandboxViolationError:  # not known: the level treats it as cut
            return None
        return len(found) > limit

    # -- nodes and edges ----------------------------------------------------------------------

    def elements(self, derivations: Sequence[Derivation]
                 ) -> tuple[tuple[WitnessNode, ...], tuple[WitnessEdge, ...]]:
        """The bound nodes and edges with exactly the properties the query reads."""
        read = self.query.positive_props()
        node_props: dict[str, set[str] | None] = {}
        edge_props: dict[str, set[str]] = {}
        rels = {v for v, rel in self.vars if rel}

        def want(var: str, eid: str | None, is_edge: bool) -> None:
            if eid is None:
                return
            props = read.get(var, ())
            if is_edge:
                edge_props.setdefault(eid, set()).update(props or ())
            elif props is None:
                node_props[eid] = None
            elif (have := node_props.setdefault(eid, set())) is not None:
                have.update(props)

        for d in derivations:
            for var, eid in d.bindings.items():
                want(var, eid, var in rels)
            if d.branch is not None:
                test = self.query.any_of[d.branch[0]].edge
                want(test.rel, d.branch[1], True)
                want(test.tgt, d.branch[2], False)
        return read_nodes(self.client, node_props), read_edges(self.client, edge_props)


def _comparison_proof(client: GraphQueryClient, query: ExecutedQuery,
                      rows: Sequence[Mapping[str, Any]], repairs: tuple[str, ...]) -> AnswerProof:
    """The two compared nodes; of nodes sharing a name, the pair that gives the answer."""
    cmp = query.compare
    assert cmp is not None
    label = escape_cypher_identifier(cmp.label)
    found = client.execute_read_safe(
        f"MATCH (n:{label}) WHERE n.`name` IN $names "
        "RETURN elementId(n) AS element_id, n.`name` AS name LIMIT 20",
        {"names": list(cmp.names)}, timeout_s=QUERY_TIMEOUT_S, retry=False,
    ).rows
    hydrated = {
        str(r["element_id"]): r
        for r in client.hydrate_nodes_by_element_ids([r["element_id"] for r in found]).rows
    } if found else {}
    ids = [[r["element_id"] for r in found if r["name"] == name] for name in cmp.names]
    recorded = tuple(dict(r) for r in rows)
    for a, b in itertools.product(*ids):
        nodes = tuple(
            WitnessNode(
                domain_id=hydrated[i]["domain_id"], element_id=i,
                labels=tuple(hydrated[i].get("labels") or ()),
                projected_props={
                    p: (hydrated[i].get("props") or {}).get(p) for p in ("name", cmp.prop)
                },
            )
            for i in sorted({a, b})
        )
        proof = AnswerProof(
            query=query, repairs=repairs, rows=recorded, nodes=nodes, minimal=True,
            derivations=tuple(Derivation(row=i, bindings={"a": a, "b": b})
                              for i in range(len(recorded))),
        )
        if check_proof(proof).ok:
            return proof
    return AnswerProof(query=query, repairs=repairs, rows=recorded,
                       gaps=("the compared nodes do not reproduce the row",))


def build_answer_proof(
    client: GraphQueryClient,
    compiled: CompiledQuery,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_members: int = MAX_MEMBERS,
    max_matches: int = MAX_MATCHES,
) -> AnswerProof | None:
    """The proof of `rows` as returned by `compiled`; None when it is not an AGGREGATE_PROJECT."""
    query = compiled.query
    if query is None:
        return None
    repairs = compiled.repairs
    recorded = tuple(dict(r) for r in rows)
    if not recorded:
        return AnswerProof(query=query, repairs=repairs, minimal=True)
    reader = _ProofReader(client, compiled, recorded, max_members=max_members,
                          max_matches=max_matches)
    members: list[RowMembers] = []
    try:
        if query.compare is not None:
            return _comparison_proof(client, query, recorded, repairs)
        if query.aggregate is not None:
            derivations, members = reader.aggregate_rows()
        else:
            derivations = reader.plain_rows()
        nodes, edges = reader.elements(derivations)
        cut = reader.limit_cut()
    except SandboxViolationError as exc:
        return AnswerProof(query=query, repairs=repairs, rows=recorded,
                           gaps=(f"witness query stopped: {exc.code}",))
    return AnswerProof(
        query=query, repairs=repairs, rows=recorded, nodes=nodes, edges=edges,
        derivations=tuple(derivations), members=tuple(members), minimal=reader.minimal,
        gaps=tuple(dict.fromkeys(reader.gaps)), limit_cut=cut,
    )
