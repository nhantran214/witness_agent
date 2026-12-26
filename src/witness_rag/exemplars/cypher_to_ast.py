"""CypherBench template gold Cypher -> `AggregatePlanSpec` (round 8 exemplar bank).

CypherBench's questions are instantiated from 11 MATCH and 16 RETURN templates, so the gold
queries use a small, regular subset of Cypher. This module parses exactly that subset; anything
else raises `UnsupportedCypher` (the bank drops it). Every converted spec is checked later by
executing it (`witness_rag.exemplars.verify`), so the parser only has to be right on what it
accepts, never complete.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from witness_rag.compiler.ast_compiler import (
    AggregatePlanSpec,
    CompareSpec,
    PropertyFilter,
    TraversalHopSpec,
)

_STR = r"'((?:[^'\\]|\\.)*)'"
_NODE = re.compile(r"\((\w+)(?::(\w+))?(?:\s*\{name:\s*" + _STR + r"\})?\)")
_REL = re.compile(r"(<)?-\[(\w+):(\w+)\]-(>)?")
_LIT = re.compile(_STR)
_AGG = re.compile(r"^(count|max|min|avg|sum)\((DISTINCT )?(\w+)(?:\.(\w+))?\)$", re.I)
_FILTER = re.compile(
    r"^(\w+)\.(\w+)\s*(<=|>=|<>|=|<|>)\s*(date\(" + _STR + r"\)|" + _STR + r"|-?\d+(?:\.\d+)?)$"
)


class UnsupportedCypher(ValueError):  # noqa: N818 - reads as a reason, like the other errors
    """The gold query uses a shape the converter does not translate."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _unescape(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text)


def cypher_literals(cypher: str) -> dict[str, str]:
    """String literal -> label of the node it names or filters (`{name: 'X'}`, `n.p = 'X'`)."""
    labels = {m.group(1): m.group(2) for m in _NODE.finditer(cypher) if m.group(2)}
    out: dict[str, str] = {}
    for m in _NODE.finditer(cypher):
        if m.group(3) is not None and m.group(2):
            out[_unescape(m.group(3))] = m.group(2)
    for m in re.finditer(r"(\w+)\.\w+\s*(?:<=|>=|<>|=|<|>)\s*" + _STR, cypher):
        var = m.group(1)
        if var in labels:
            out.setdefault(_unescape(m.group(2)), labels[var])
    return out


def _value(token: str) -> tuple[Any, bool]:
    if token.startswith("date("):
        m = _LIT.search(token)
        assert m is not None
        return _unescape(m.group(1)), True
    if token.startswith("'"):
        return _unescape(token[1:-1]), False
    return (float(token) if "." in token else int(token)), False


def _filter(text: str) -> tuple[str, str, PropertyFilter]:
    m = _FILTER.match(text.strip())
    if m is None:
        raise UnsupportedCypher(f"filter {text.strip()!r}")
    var, prop, op, raw = m.group(1), m.group(2), m.group(3), m.group(4)
    value, is_date = _value(raw)
    return var, prop, PropertyFilter(prop=prop, op="!=" if op == "<>" else op,  # type: ignore[arg-type]
                                     value=value, is_date=is_date)


def _parse_patterns(text: str) -> list[list[Any]]:
    """`(a:L)-[r:T]->(b:M {name: 'x'}), (c)...` -> per comma-pattern a node/rel token list."""
    patterns: list[list[Any]] = []
    pos = 0
    text = text.strip()
    while pos < len(text):
        while pos < len(text) and text[pos] in " ,":
            pos += 1
        if pos >= len(text):
            break
        tokens: list[Any] = []
        m = _NODE.match(text, pos)
        if m is None:
            raise UnsupportedCypher(f"pattern near {text[pos:pos + 30]!r}")
        tokens.append(("node", m.group(1), m.group(2), m.group(3)))
        pos = m.end()
        while True:
            r = _REL.match(text, pos)
            if r is None:
                break
            incoming, outgoing = r.group(1) is not None, r.group(4) is not None
            if incoming == outgoing:
                raise UnsupportedCypher("undirected or doubly directed relationship")
            tokens.append(("rel", r.group(2), r.group(3), "IN" if incoming else "OUT"))
            pos = r.end()
            m = _NODE.match(text, pos)
            if m is None:
                raise UnsupportedCypher(f"pattern near {text[pos:pos + 30]!r}")
            tokens.append(("node", m.group(1), m.group(2), m.group(3)))
            pos = m.end()
        patterns.append(tokens)
    return patterns


class _Builder:
    def __init__(self) -> None:
        self.root_label: str | None = None
        self.root_filters: list[PropertyFilter] = []
        self.hops: list[TraversalHopSpec] = []
        self.labels: dict[str, str] = {}
        self.edge_filters: dict[str, list[PropertyFilter]] = {}

    def add(self, patterns: list[list[Any]], *, optional: bool = False) -> None:
        for tokens in patterns:
            first = tokens[0]
            if first[1] == "n" and self.root_label is None:
                self.root_label = first[2]
            self._node(first)
            for i in range(1, len(tokens), 2):
                _, rel_var, rel_type, direction = tokens[i]
                src, dst = tokens[i - 1], tokens[i + 1]
                self._node(dst, as_root=False)
                dst_filters = (
                    (PropertyFilter(prop="name", op="=", value=_unescape(dst[3])),)
                    if dst[3] is not None else ()
                )
                self.hops.append(TraversalHopSpec(
                    src_var=src[1], rel_var=rel_var, dst_var=dst[1], rel_type=rel_type,
                    direction=direction, src_label=self.labels.get(src[1]),
                    dst_label=dst[2], optional=optional, dst_filters=dst_filters,
                ))

    def _node(self, tok: tuple[str, str, str | None, str | None], *, as_root: bool = True) -> None:
        _, var, label, name = tok
        if label:
            self.labels.setdefault(var, label)
        if as_root and var == "n" and name is not None and not self.root_filters:
            self.root_filters.append(PropertyFilter(prop="name", op="=", value=_unescape(name)))


def _split_top(text: str, sep: str) -> list[str]:
    """Split on `sep` outside parentheses and quotes."""
    out, depth, buf, quote, i = [], 0, [], False, 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and quote:
            buf.append(text[i:i + 2])
            i += 2
            continue
        if ch == "'":
            quote = not quote
        elif not quote and ch == "(":
            depth += 1
        elif not quote and ch == ")":
            depth -= 1
        if not quote and depth == 0 and text.startswith(sep, i):
            out.append("".join(buf))
            buf = []
            i += len(sep)
            continue
        buf.append(ch)
        i += 1
    out.append("".join(buf))
    return out


_KEYWORDS = (
    r"(OPTIONAL MATCH|MATCH|WITH DISTINCT|WITH|WHERE|UNWIND|RETURN DISTINCT|RETURN|ORDER BY"
    r"|LIMIT)"
)


def _clauses(cypher: str) -> list[tuple[str, str]]:
    """Top-level `KEYWORD body` pairs (keywords inside quotes are not split)."""
    marks: list[tuple[int, int, str]] = []
    quote = False
    i = 0
    while i < len(cypher):
        ch = cypher[i]
        if ch == "\\" and quote:
            i += 2
            continue
        if ch == "'":
            quote = not quote
        elif not quote and (i == 0 or cypher[i - 1] == " "):
            m = re.match(_KEYWORDS + r"\b", cypher[i:])
            if m:
                marks.append((i, i + m.end(), m.group(1)))
                i += m.end()
                continue
        i += 1
    out = []
    for j, (_, end, kw) in enumerate(marks):
        stop = marks[j + 1][0] if j + 1 < len(marks) else len(cypher)
        out.append((kw, cypher[end:stop].strip()))
    return out


def _comparison(cypher: str) -> AggregatePlanSpec:
    m = re.match(r"^MATCH (.*?) RETURN (.*) AS answer$", cypher.strip())
    if m is None:
        raise UnsupportedCypher("comparison shape")
    nodes = list(_NODE.finditer(m.group(1)))
    if len(nodes) != 2 or not all(n.group(3) for n in nodes):
        raise UnsupportedCypher("comparison needs two named nodes")
    names = (_unescape(nodes[0].group(3)), _unescape(nodes[1].group(3)))
    expr = m.group(2)
    if (c := re.match(r"^CASE WHEN n\.(\w+) ([<>]) m0\.\1 THEN n\.name ELSE m0\.name END$", expr)):
        prop, op = c.group(1), "GREATER" if c.group(2) == ">" else "LESS"
    elif (c := re.match(r"^n\.(\w+) - m0\.\1$", expr)):
        prop, op = c.group(1), "DIFFERENCE"
    elif (c := re.match(r"^n\.(\w+) = m0\.\1$", expr)):
        prop, op = c.group(1), "EQUAL"
    else:
        raise UnsupportedCypher(f"comparison expression {expr!r}")
    return AggregatePlanSpec(
        root_var="n", target_var="n", root_label=nodes[0].group(2) or "",
        compare=CompareSpec(names=names, prop=prop, op=op),  # type: ignore[arg-type]
    )


def _in_year(filters: list[PropertyFilter]) -> list[PropertyFilter]:
    """`start_year <= Y AND (end_year >= Y OR end_year IS NULL)` ('in year Y') as the model
    writes it, `start_year = Y`; ast_repair_v3 (temporal_edge_filters) rebuilds the open
    interval from that. A copied `<=`/`>=` pair would skip the repair and lose the or-null."""
    ops = {(f.prop, f.op): f.value for f in filters}
    year = ops.get(("start_year", "<="))
    if len(filters) != 2 or year is None or ops.get(("end_year", ">=")) != year:
        raise UnsupportedCypher("open interval other than 'in year Y'")
    return [PropertyFilter(prop="start_year", op="=", value=year)]


def convert_gold_cypher(cypher: str, template: Mapping[str, str]) -> AggregatePlanSpec:
    """Translate one CypherBench gold query; raises `UnsupportedCypher` on any other shape."""
    if template.get("match_category") == "special_comparison":
        return _comparison(cypher)
    text = cypher.strip()
    match_any = False
    b = _Builder()
    if text.startswith("CALL {"):
        m = re.match(r"^CALL \{ (.*) \} (WITH DISTINCT n .*)$", text)
        if m is None:
            raise UnsupportedCypher("union shape")
        for branch in m.group(1).split(" UNION "):
            bm = re.match(r"^MATCH (.*?) RETURN n, m\d+ as m$", branch.strip())
            if bm is None:
                raise UnsupportedCypher("union branch shape")
            b.add(_parse_patterns(bm.group(1)))
        match_any = True
        text = m.group(2)
    elif not text.startswith("MATCH "):
        raise UnsupportedCypher("does not start with MATCH")

    fields: dict[str, Any] = {}
    after_with = False
    for kw, body in _clauses(text):
        if kw in ("MATCH", "OPTIONAL MATCH"):
            if after_with:
                raise UnsupportedCypher("MATCH after WITH")
            b.add(_parse_patterns(body), optional=kw == "OPTIONAL MATCH")
        elif kw == "WHERE" and not after_with:
            open_vars: set[str] = set()
            for part in _split_top(body, " AND "):
                part = part.strip()
                inner = part[1:-1] if part.startswith("(") and part.endswith(")") else part
                alts = [a.strip() for a in _split_top(inner, " OR ")]
                if len(alts) == 2 and re.match(r"^\w+\.\w+ IS NULL$", alts[1]):
                    inner = alts[0]
                    open_vars.add(alts[1].split(".")[0])
                elif len(alts) != 1:
                    raise UnsupportedCypher(f"edge predicate {part!r}")
                var, _, flt = _filter(inner)
                b.edge_filters.setdefault(var, []).append(flt)
            for var in open_vars:
                b.edge_filters[var] = _in_year(b.edge_filters.get(var, []))
        elif kw == "WHERE":
            for part in _split_top(body, " AND "):
                var, _, flt = _filter(part)
                if var != "n":
                    raise UnsupportedCypher("post-WITH filter on a non-root variable")
                b.root_filters.append(flt)
        elif kw == "WITH DISTINCT":
            if body != "n":
                raise UnsupportedCypher(f"WITH DISTINCT {body!r}")
            after_with = True
        elif kw == "WITH":
            g = re.match(r"^n, count\(DISTINCT (\w+)\) AS num$", body)
            if g is None:
                raise UnsupportedCypher(f"WITH {body!r}")
            fields.update(group_by=("n.name",), agg_fn="COUNT", agg_var=g.group(1))
            after_with = True
        elif kw == "UNWIND":
            u = re.match(r"^n\.(\w+) AS prop$", body)
            if u is None:
                raise UnsupportedCypher(f"UNWIND {body!r}")
            fields["unwind_prop"] = u.group(1)
        elif kw in ("RETURN", "RETURN DISTINCT"):
            _returns(body, fields)
        elif kw == "ORDER BY":
            o = re.match(r"^(n\.\w+) (ASC|DESC)$", body)
            if o is None:
                raise UnsupportedCypher(f"ORDER BY {body!r}")
            fields.update(sort_by=o.group(1), sort_dir=o.group(2))
        elif kw == "LIMIT":
            fields["limit"] = int(body)
    if b.root_label is None:
        raise UnsupportedCypher("no (n:Label) root")
    hops = tuple(
        h.model_copy(update={"edge_filters": tuple(b.edge_filters.get(h.rel_var, ()))})
        for h in b.hops
    )
    unknown = set(b.edge_filters) - {h.rel_var for h in hops} - {"n"}
    if unknown:
        raise UnsupportedCypher(f"filter on unbound variable(s) {sorted(unknown)}")
    root_filters = tuple(b.root_filters) + tuple(b.edge_filters.get("n", ()))
    return AggregatePlanSpec(
        root_var="n", target_var="n", root_label=b.root_label, root_filters=root_filters,
        hops=hops, match_any=match_any, **fields,
    )


def _returns(body: str, fields: dict[str, Any]) -> None:
    items = [i.strip() for i in _split_top(body, ",")]
    if fields.get("group_by"):
        if items != ["n.name", "num"]:
            raise UnsupportedCypher(f"group RETURN {body!r}")
        return
    if fields.get("unwind_prop"):
        if items != ["prop"]:
            raise UnsupportedCypher(f"UNWIND RETURN {body!r}")
        fields["return_fields"] = ("unwind_item",)
        return
    if len(items) == 1 and (a := _AGG.match(items[0])):
        fn, distinct, var, prop = a.group(1).upper(), a.group(2), a.group(3), a.group(4)
        if fn == "COUNT":
            fn = "COUNT_DISTINCT" if distinct and prop else "COUNT"
        fields.update(agg_fn=fn, agg_var=var, agg_prop=prop)
        return
    if any("(" in i for i in items):
        raise UnsupportedCypher(f"RETURN expression {body!r}")
    if not all(re.match(r"^n\.\w+$", i) for i in items):
        raise UnsupportedCypher(f"RETURN {body!r}")
    fields["return_fields"] = tuple(items)
