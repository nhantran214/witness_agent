"""Gold CypherBench provenance oracle using a compact Lark Earley grammar (KTD7, U8).

Provides:
- `get_ps_cypher(cypher)`: official CypherBench PSJS node-collection rewrite BEFORE any
  `CYPHER 5` prefix.
- `prepare_ps_cypher_for_execution(cypher)`: calls `get_ps_cypher` FIRST, then
  `prepare_cypher5_compat` from `parity_gate.py` (KTD7).
- `analyze_gold_cypher(cypher)`: parses monotonic Core-GQL CypherBench patterns with
  `Lark(..., parser="earley")`, synthetically injects missing edge variables (`__e_0`, ...)
  and path variables (`__p_0`, ...) for variable-length hops, extracts referenced properties
  `(var_label_or_var, prop)`, and compiles a provenance query returning
  `(gold_nodes, gold_edges, gold_referenced_properties)`.
- Cleanly marks non-monotonic or out-of-grammar queries as `fine_grained_eligible=False`
  with an explicit `ineligible_reason` (never crashes).
- Immutable `GoldReferenceRecord` plus JSONL serialization and snapshot-validated loader.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lark import Lark, Token, Tree
from lark.exceptions import LarkError
from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.sanitizer import sanitize_object
from witness_rag.ingest.cypherbench_loader import CypherBenchQuestion
from witness_rag.ingest.parity_gate import ReadQueryExecutor, prepare_cypher5_compat

_CORE_GQL_GRAMMAR = r"""
start: match_clause+ where_clause? return_clause order_by_clause? ";"?

match_clause: MATCH pattern ("," pattern)*
pattern: (IDENT "=")? pattern_element
pattern_element: node_pattern (rel_pattern node_pattern)*

node_pattern: "(" IDENT? label_seq? map_literal? ")"
label_seq: (":" IDENT)+

rel_pattern: "<-" rel_bracket "-"     -> rel_in
           | "-" rel_bracket "->"     -> rel_out
           | "-" rel_bracket "-"      -> rel_undir
           | "<--"                    -> rel_in_empty
           | "-->"                    -> rel_out_empty
           | "--"                     -> rel_undir_empty

rel_bracket: "[" IDENT? rel_type_spec? range_spec? map_literal? "]"
rel_type_spec: ":" IDENT ("|" ":"? IDENT)*
range_spec: "*" INT? (".." INT?)?

map_literal: "{" (map_entry ("," map_entry)*)? "}"
map_entry: IDENT ":" expr

where_clause: WHERE expr
return_clause: RETURN DISTINCT? return_item ("," return_item)*
return_item: expr (AS IDENT)?

order_by_clause: ORDER BY order_item ("," order_item)*
order_item: expr (ASC | DESC)?

?expr: or_expr
?or_expr: and_expr (OR and_expr)*
?and_expr: not_expr (AND not_expr)*
?not_expr: NOT not_expr -> not_op
         | cmp_expr
?cmp_expr: add_expr (comp_tail)*
comp_tail: COMP_OP add_expr
         | IS NOT? NULL
         | IN add_expr
         | CONTAINS add_expr
         | STARTS WITH add_expr
         | ENDS WITH add_expr
?add_expr: mul_expr (("+" | "-") mul_expr)*
?mul_expr: unary_expr (("*" | "/" | "%") unary_expr)*
?unary_expr: ("-" | "+") unary_expr
           | postfix_expr
postfix_expr: primary postfix_part*
postfix_part: "." IDENT -> prop_lookup
            | "[" expr "]" -> index_lookup

?primary: func_call
        | list_literal
        | map_literal
        | literal
        | IDENT -> var_ref
        | "(" expr ")"

func_call: IDENT ("." IDENT)* "(" (expr ("," expr)*)? ")"
list_literal: "[" (expr ("," expr)*)? "]"
literal: STRING | NUMBER | TRUE | FALSE | NULL | PARAM

COMP_OP: "=~" | "<>" | "!=" | "<=" | ">=" | "=" | "<" | ">"

MATCH: /MATCH\b/i
WHERE: /WHERE\b/i
RETURN: /RETURN\b/i
DISTINCT: /DISTINCT\b/i
AS: /AS\b/i
AND: /AND\b/i
OR: /OR\b/i
NOT: /NOT\b/i
IN: /IN\b/i
IS: /IS\b/i
NULL: /NULL\b/i
TRUE: /TRUE\b/i
FALSE: /FALSE\b/i
CONTAINS: /CONTAINS\b/i
STARTS: /STARTS\b/i
ENDS: /ENDS\b/i
WITH: /WITH\b/i
ORDER: /ORDER\b/i
BY: /BY\b/i
ASC: /ASC\b/i
DESC: /DESC\b/i

PARAM: /\$[A-Za-z_][A-Za-z0-9_]*/
STRING: /'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"/
NUMBER: /\d+(?:\.\d+)?/
INT: /\d+/
IDENT: /`[^`]+`|[A-Za-z_][A-Za-z0-9_]*/

%import common.WS
%ignore WS
"""

_MONOTONIC_PARSER = Lark(
    _CORE_GQL_GRAMMAR,
    parser="earley",
    propagate_positions=True,
    maybe_placeholders=False,
)

_STRING_LITERAL_RE = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"")
_CYPHER_PREFIX_STRIP_RE = re.compile(r"^\s*CYPHER\s+\d+\s+", re.IGNORECASE)
_OPTIONAL_MATCH_RE = re.compile(r"\bOPTIONAL\s+MATCH\b", re.IGNORECASE)
_CALL_CLAUSE_RE = re.compile(r"\bCALL\s*(?:\{|[A-Za-z_])", re.IGNORECASE)
_NOT_EXISTS_RE = re.compile(r"\bNOT\s+EXISTS\b", re.IGNORECASE)
_EXISTS_SUBQUERY_RE = re.compile(r"\bEXISTS\s*\{", re.IGNORECASE)
_UNION_RE = re.compile(r"\bUNION\b", re.IGNORECASE)
_UNWIND_RE = re.compile(r"\bUNWIND\b", re.IGNORECASE)
_CASE_RE = re.compile(r"\bCASE\b", re.IGNORECASE)
_AGG_FUNC_RE = re.compile(
    r"\b(?:COUNT|AVG|SUM|MIN|MAX|COLLECT|STDEV|STDEVP|PERCENTILECONT|PERCENTILEDISC)\s*\(",
    re.IGNORECASE,
)
_LIMIT_SKIP_RE = re.compile(r"\b(?:LIMIT|SKIP)\b", re.IGNORECASE)
_STARTS_ENDS_WITH_RE = re.compile(r"\b(?:STARTS|ENDS)\s+WITH\b", re.IGNORECASE)
_WITH_CLAUSE_RE = re.compile(r"\bWITH\b", re.IGNORECASE)

_NODE_PATTERN_RE = re.compile(
    r"\(\s*(?P<var>`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)?\s*(?P<rest>(?::|`[^`]+`|\{)[^()]*)?\)"
)
_RETURN_KEYWORD_RE = re.compile(r"\bRETURN\b", re.IGNORECASE)


class GoldProvenanceAnalysis(BaseModel):
    """Static AST analysis & rewrite of a CypherBench gold Cypher query."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gold_cypher: str
    ps_cypher: str
    ps_cypher_exec: str
    fine_grained_eligible: bool
    ineligible_reason: str | None = None
    uses_distinct: bool = False
    provenance_cypher: str | None = None
    node_vars: tuple[str, ...] = Field(default=())
    edge_vars: tuple[str, ...] = Field(default=())
    path_vars: tuple[str, ...] = Field(default=())
    var_labels: dict[str, str] = Field(default_factory=dict)
    referenced_properties: tuple[tuple[str, str], ...] = Field(default=())


class GoldReferenceRecord(BaseModel):
    """Immutable precomputed gold reference persisted in `gold_references.jsonl` (0-DB replay)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    qid: str = Field(min_length=1)
    graph_name: str = ""
    db_snapshot_id: str = Field(min_length=1)
    gold_cypher: str = Field(min_length=1)
    ps_cypher: str = ""
    provenance_cypher: str | None = None
    uses_distinct: bool = False
    fine_grained_eligible: bool = False
    ineligible_reason: str | None = None
    ex_rows: tuple[dict[str, Any], ...] = Field(default=())
    psjs_node_ids: tuple[str, ...] = Field(default=())
    gold_nodes: tuple[str, ...] = Field(default=())
    gold_edges: tuple[str, ...] = Field(default=())
    gold_referenced_properties: tuple[tuple[str, str], ...] = Field(default=())


def _mask_string_literals(cypher: str) -> str:
    """Replace string literals with equal-length spaces so keyword regexes ignore literals."""
    return _STRING_LITERAL_RE.sub(lambda m: " " * len(m.group(0)), cypher)


def _strip_backticks(ident: str) -> str:
    s = ident.strip()
    if len(s) >= 2 and s[0] == "`" and s[-1] == "`":
        return s[1:-1]
    return s


def _split_top_level_union(cypher: str) -> list[str]:
    """Split a Cypher query on top-level `UNION` / `UNION ALL` outside braces/parens/strings."""
    masked = _mask_string_literals(cypher)
    depth_brace = 0
    depth_paren = 0
    depth_bracket = 0
    splits: list[tuple[int, int]] = []

    i = 0
    n = len(masked)
    while i < n:
        ch = masked[i]
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif depth_brace == 0 and depth_paren == 0 and depth_bracket == 0:
            m = re.match(r"\bUNION(?:\s+ALL)?\b", masked[i:], re.IGNORECASE)
            if m and (i == 0 or not (masked[i - 1].isalnum() or masked[i - 1] == "_")):
                splits.append((i, i + m.end()))
                i += m.end()
                continue
        i += 1

    if not splits:
        return [cypher.strip()]

    parts: list[str] = []
    start = 0
    for s_idx, e_idx in splits:
        parts.append(cypher[start:s_idx].strip())
        start = e_idx
    parts.append(cypher[start:].strip())
    return [p for p in parts if p]


def _find_top_level_keyword_positions(cypher: str, keyword: str) -> list[int]:
    """Return start indices of top-level occurrences of `keyword` outside braces/parens/strings."""
    masked = _mask_string_literals(cypher)
    depth_brace = 0
    depth_paren = 0
    depth_bracket = 0
    positions: list[int] = []
    pattern = re.compile(rf"\b{keyword}\b", re.IGNORECASE)

    i = 0
    n = len(masked)
    while i < n:
        ch = masked[i]
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif depth_brace == 0 and depth_paren == 0 and depth_bracket == 0:
            m = pattern.match(masked, i)
            if m and (i == 0 or not (masked[i - 1].isalnum() or masked[i - 1] == "_")):
                positions.append(i)
                i = m.end()
                continue
        i += 1
    return positions


def _find_call_brace_span(cypher: str) -> tuple[int, int, int] | None:
    """Locate the first top-level `CALL { ... }` span `(call_start, open_brace, close_brace)`."""
    masked = _mask_string_literals(cypher)
    m = re.search(r"\bCALL\s*\{", masked, re.IGNORECASE)
    if m is None:
        return None
    open_idx = masked.find("{", m.start())
    depth = 0
    for idx in range(open_idx, len(masked)):
        if masked[idx] == "{":
            depth += 1
        elif masked[idx] == "}":
            depth -= 1
            if depth == 0:
                return (m.start(), open_idx, idx)
    return None


def _extract_and_name_match_nodes(
    clause_body: str,
    *,
    counter_start: int = 0,
) -> tuple[str, list[str], int]:
    """Extract node variables from MATCH clauses, naming anonymous node patterns `__ps_n_i`."""
    masked = _mask_string_literals(clause_body)
    # Only scan segments belonging to MATCH / OPTIONAL MATCH (stop before WHERE/WITH/RETURN).
    # We walk parenthesis groups at brace/bracket depth 0 that sit inside MATCH clauses.
    node_vars: list[str] = []
    replacements: list[tuple[int, int, str]] = []
    counter = counter_start

    # Locate MATCH spans: from MATCH to next top-level WHERE / WITH / RETURN / CALL / UNION.
    boundary_re = re.compile(
        r"\b(?:OPTIONAL\s+MATCH|MATCH|WHERE|WITH|RETURN|ORDER\s+BY|LIMIT|SKIP|UNWIND)\b",
        re.IGNORECASE,
    )
    tokens: list[tuple[int, int, str]] = []
    depth_b = 0
    depth_p = 0
    depth_k = 0
    i = 0
    n = len(masked)
    while i < n:
        ch = masked[i]
        if ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b = max(0, depth_b - 1)
        elif ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "[":
            depth_k += 1
        elif ch == "]":
            depth_k = max(0, depth_k - 1)
        elif depth_b == 0 and depth_p == 0 and depth_k == 0:
            m = boundary_re.match(masked, i)
            if m and (i == 0 or not (masked[i - 1].isalnum() or masked[i - 1] == "_")):
                tokens.append((m.start(), m.end(), m.group(0).upper()))
                i = m.end()
                continue
        i += 1

    match_spans: list[tuple[int, int]] = []
    for t_idx, (_, tok_end, kw) in enumerate(tokens):
        if "MATCH" in kw:
            span_end = tokens[t_idx + 1][0] if t_idx + 1 < len(tokens) else len(clause_body)
            match_spans.append((tok_end, span_end))

    for span_start, span_end in match_spans:
        pos = span_start
        while pos < span_end:
            if masked[pos] == "(":
                # Find matching ')' respecting nested braces/brackets/parens.
                p_depth = 0
                end_p = pos
                while end_p < span_end:
                    if masked[end_p] == "(":
                        p_depth += 1
                    elif masked[end_p] == ")":
                        p_depth -= 1
                        if p_depth == 0:
                            break
                    end_p += 1
                if end_p < span_end and masked[end_p] == ")":
                    inner = clause_body[pos + 1 : end_p]
                    inner_stripped = inner.lstrip()
                    # Check if inner starts with an identifier (node var) or with ':' / '{' / empty.
                    var_match = re.match(r"^(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)", inner_stripped)
                    if var_match and not inner_stripped.startswith((":", "{")):
                        var_name = var_match.group(1)
                        if var_name not in node_vars:
                            node_vars.append(var_name)
                    else:
                        syn_var = f"__ps_n_{counter}"
                        counter += 1
                        node_vars.append(syn_var)
                        replacements.append((pos + 1, pos + 1, syn_var))
                    pos = end_p + 1
                    continue
            pos += 1

    # Apply replacements back-to-front.
    rewritten = clause_body
    for start_i, end_i, text in reversed(replacements):
        rewritten = rewritten[:start_i] + text + rewritten[end_i:]
    return rewritten, node_vars, counter


def _filter_in_scope_vars_after_with(prefix: str, candidate_vars: Sequence[str]) -> list[str]:
    """Keep only node variables that remain in scope after the final top-level `WITH` clause."""
    masked = _mask_string_literals(prefix)
    # Ignore STARTS WITH / ENDS WITH.
    masked_clean = _STARTS_ENDS_WITH_RE.sub(lambda m: " " * len(m.group(0)), masked)
    with_positions = _find_top_level_keyword_positions(masked_clean, "WITH")
    if not with_positions:
        return list(candidate_vars)

    last_with = with_positions[-1]
    after_with = prefix[last_with + 4 :]
    # Slice up to WHERE / MATCH / OPTIONAL MATCH / ORDER BY / LIMIT / SKIP.
    stop_m = re.search(
        r"\b(?:WHERE|OPTIONAL\s+MATCH|MATCH|ORDER\s+BY|LIMIT|SKIP)\b",
        _mask_string_literals(after_with),
        re.IGNORECASE,
    )
    proj_clause = after_with[: stop_m.start()] if stop_m else after_with
    if "*" in proj_clause:
        return list(candidate_vars)

    # Also include any node vars bound in a MATCH appearing AFTER the last WITH.
    post_match_vars: set[str] = set()
    if stop_m is not None:
        _, post_vars, _ = _extract_and_name_match_nodes(after_with[stop_m.start() :])
        post_match_vars.update(post_vars)

    in_scope: list[str] = []
    for var in candidate_vars:
        if var in post_match_vars:
            in_scope.append(var)
            continue
        # Variable stays in scope if projected directly (e.g. `WITH a, ...` or `WITH DISTINCT a`).
        if re.search(rf"(?<![A-Za-z0-9_.`]){re.escape(var)}(?![A-Za-z0-9_.`])", proj_clause):
            in_scope.append(var)
    return in_scope


def _rewrite_single_branch_ps(branch: str, *, counter_start: int = 0) -> tuple[str, int]:
    """Rewrite a single Cypher query branch (no top-level UNION) to emit PSJS node elementIds."""
    call_span = _find_call_brace_span(branch)
    if call_span is not None:
        call_start, open_brace, close_brace = call_span
        inner_body = branch[open_brace + 1 : close_brace].strip()
        prefix_before_call = branch[:call_start].strip()
        suffix_after_call = branch[close_brace + 1 :].strip()

        sub_branches = _split_top_level_union(inner_body)
        rewritten_subs: list[str] = []
        counter = counter_start
        for sub in sub_branches:
            ret_positions = _find_top_level_keyword_positions(sub, "RETURN")
            sub_prefix = sub[: ret_positions[-1]].strip() if ret_positions else sub.strip()
            rew_sub, nvars, counter = _extract_and_name_match_nodes(
                sub_prefix, counter_start=counter
            )
            in_scope = _filter_in_scope_vars_after_with(rew_sub, nvars)
            list_expr = f"[{', '.join(in_scope)}]" if in_scope else "[]"
            rewritten_subs.append(f"{rew_sub} RETURN {list_expr} AS __ps_nodes")

        # Include any outer MATCH nodes before CALL or between `}` and final RETURN.
        outer_nodes: list[str] = []
        rew_pre = prefix_before_call
        if prefix_before_call:
            rew_pre, pre_vars, counter = _extract_and_name_match_nodes(
                prefix_before_call, counter_start=counter
            )
            outer_nodes.extend(pre_vars)

        ret_after = _find_top_level_keyword_positions(suffix_after_call, "RETURN")
        outer_mid = (
            suffix_after_call[: ret_after[-1]].strip()
            if ret_after
            else suffix_after_call.strip()
        )
        rew_mid = outer_mid
        if outer_mid:
            rew_mid, mid_vars, counter = _extract_and_name_match_nodes(
                outer_mid, counter_start=counter
            )
            outer_nodes.extend(v for v in mid_vars if v not in outer_nodes)

        call_block = "CALL { " + " UNION ".join(rewritten_subs) + " }"
        parts = [p for p in (rew_pre, call_block, rew_mid) if p]
        combined_list = (
            f"__ps_nodes + [{', '.join(outer_nodes)}]" if outer_nodes else "__ps_nodes"
        )
        ps_query = (
            f"{' '.join(parts)} "
            f"UNWIND {combined_list} AS __ps_n "
            "WITH DISTINCT __ps_n WHERE __ps_n IS NOT NULL "
            "RETURN elementId(__ps_n) AS node_element_id"
        )
        return ps_query, counter

    ret_positions = _find_top_level_keyword_positions(branch, "RETURN")
    prefix = branch[: ret_positions[-1]].strip() if ret_positions else branch.strip()
    rewritten_prefix, node_vars, next_counter = _extract_and_name_match_nodes(
        prefix, counter_start=counter_start
    )
    in_scope = _filter_in_scope_vars_after_with(rewritten_prefix, node_vars)
    list_expr = f"[{', '.join(in_scope)}]" if in_scope else "[]"
    ps_query = (
        f"{rewritten_prefix} "
        f"WITH {list_expr} AS __ps_nodes "
        "UNWIND __ps_nodes AS __ps_n "
        "WITH DISTINCT __ps_n WHERE __ps_n IS NOT NULL "
        "RETURN elementId(__ps_n) AS node_element_id"
    )
    return ps_query, next_counter


def get_ps_cypher(cypher: str) -> str:
    """Official CypherBench PSJS node-collection rewrite (ALWAYS called BEFORE `CYPHER 5`)."""
    cleaned = _CYPHER_PREFIX_STRIP_RE.sub("", cypher.strip()).rstrip(";").strip()
    if not cleaned:
        return ""

    branches = _split_top_level_union(cleaned)
    rewritten_branches: list[str] = []
    counter = 0
    for br in branches:
        rew, counter = _rewrite_single_branch_ps(br, counter_start=counter)
        rewritten_branches.append(rew)

    if len(rewritten_branches) == 1:
        return rewritten_branches[0]
    return " UNION ".join(rewritten_branches)


def prepare_ps_cypher_for_execution(cypher: str) -> str:
    """Call `get_ps_cypher` FIRST, then `prepare_cypher5_compat` at execution time (KTD7)."""
    ps_cypher = get_ps_cypher(cypher)
    return prepare_cypher5_compat(ps_cypher)


def _check_non_monotonic_reason(cypher: str) -> str | None:
    """Detect non-monotonic or out-of-fragment constructs cleanly before Lark parsing."""
    stripped = _CYPHER_PREFIX_STRIP_RE.sub("", cypher.strip())
    if not stripped:
        return "empty_query"

    masked = _mask_string_literals(stripped)
    if _OPTIONAL_MATCH_RE.search(masked):
        return "contains_optional_match"
    if _CALL_CLAUSE_RE.search(masked):
        return "contains_call_subquery"
    if _NOT_EXISTS_RE.search(masked):
        return "contains_not_exists"
    if _EXISTS_SUBQUERY_RE.search(masked):
        return "contains_exists_subquery"
    if _UNION_RE.search(masked):
        return "contains_union"
    if _UNWIND_RE.search(masked):
        return "contains_unwind"
    if _CASE_RE.search(masked):
        return "contains_case_expression"
    if _AGG_FUNC_RE.search(masked):
        return "contains_aggregation"
    if _LIMIT_SKIP_RE.search(masked):
        return "contains_limit_or_skip"

    masked_no_str_with = _STARTS_ENDS_WITH_RE.sub(lambda m: " " * len(m.group(0)), masked)
    if _WITH_CLAUSE_RE.search(masked_no_str_with):
        return "contains_with_chaining"
    return None


def _collect_child_tokens(tree: Tree[Token], token_type: str) -> list[Token]:
    return [c for c in tree.children if isinstance(c, Token) and c.type == token_type]


def _extract_map_keys(map_tree: Tree[Token]) -> list[str]:
    keys: list[str] = []
    for entry in map_tree.find_data("map_entry"):
        ident_toks = _collect_child_tokens(entry, "IDENT")
        if ident_toks:
            keys.append(_strip_backticks(str(ident_toks[0])))
    return keys


def _render_prop_pairs_cypher_literal(pairs: Sequence[tuple[str, str]]) -> str:
    """Encode `(label_or_var, prop)` pairs as a safe Cypher list literal."""
    items: list[str] = []
    for owner, prop in pairs:
        o_esc = owner.replace("\\", "\\\\").replace("'", "\\'")
        p_esc = prop.replace("\\", "\\\\").replace("'", "\\'")
        items.append(f"['{o_esc}', '{p_esc}']")
    return "[" + ", ".join(items) + "]"


def analyze_gold_cypher(cypher: str) -> GoldProvenanceAnalysis:
    """Analyze a gold Cypher query, rewriting monotonic Core-GQL patterns for gold provenance.

    Non-monotonic or out-of-grammar queries are cleanly marked `fine_grained_eligible=False`
    with an explicit `ineligible_reason` and never raise parser errors.
    """
    raw_clean = _CYPHER_PREFIX_STRIP_RE.sub("", cypher.strip())
    ps_cypher = get_ps_cypher(raw_clean)
    ps_cypher_exec = prepare_ps_cypher_for_execution(raw_clean)

    reason = _check_non_monotonic_reason(raw_clean)
    if reason is not None:
        return GoldProvenanceAnalysis(
            gold_cypher=cypher,
            ps_cypher=ps_cypher,
            ps_cypher_exec=ps_cypher_exec,
            fine_grained_eligible=False,
            ineligible_reason=reason,
        )

    try:
        tree: Tree[Token] = _MONOTONIC_PARSER.parse(raw_clean)
    except LarkError as exc:
        short_err = str(exc).splitlines()[0][:120]
        return GoldProvenanceAnalysis(
            gold_cypher=cypher,
            ps_cypher=ps_cypher,
            ps_cypher_exec=ps_cypher_exec,
            fine_grained_eligible=False,
            ineligible_reason=f"outside_monotonic_core_gql_grammar: {short_err}",
        )

    # Identify return_clause start so we only rewrite MATCH ... WHERE ... prefix.
    return_trees = list(tree.find_data("return_clause"))
    if not return_trees:
        return GoldProvenanceAnalysis(
            gold_cypher=cypher,
            ps_cypher=ps_cypher,
            ps_cypher_exec=ps_cypher_exec,
            fine_grained_eligible=False,
            ineligible_reason="missing_return_clause",
        )
    ret_tree = return_trees[0]
    uses_distinct = any(
        isinstance(c, Token) and c.type == "DISTINCT" for c in ret_tree.children
    )
    ret_start_pos: int = ret_tree.meta.start_pos

    node_vars: list[str] = []
    edge_vars: list[str] = []
    path_vars: list[str] = []
    var_labels: dict[str, str] = {}
    referenced_props: list[tuple[str, str]] = []
    # Edits are (start_pos, end_pos, replacement_text) applied in reverse offset order.
    edits: list[tuple[int, int, str]] = []

    syn_node_idx = 0
    syn_edge_idx = 0
    syn_path_idx = 0

    for pat in tree.find_data("pattern"):
        pat_ident_toks = _collect_child_tokens(pat, "IDENT")
        existing_path_var = (
            _strip_backticks(str(pat_ident_toks[0])) if pat_ident_toks else None
        )
        pat_elem = next(pat.find_data("pattern_element"))
        has_varlen_rel = False

        for child in pat_elem.children:
            if not isinstance(child, Tree):
                continue
            if child.data == "node_pattern":
                n_idents = _collect_child_tokens(child, "IDENT")
                if n_idents:
                    n_var = str(n_idents[0])
                    n_var_clean = _strip_backticks(n_var)
                else:
                    n_var = f"__n_{syn_node_idx}"
                    n_var_clean = n_var
                    syn_node_idx += 1
                    insert_pos = child.meta.start_pos + 1
                    edits.append((insert_pos, insert_pos, n_var))

                if n_var not in node_vars:
                    node_vars.append(n_var)

                lbl_trees = list(child.find_data("label_seq"))
                if lbl_trees:
                    lbl_toks = _collect_child_tokens(lbl_trees[0], "IDENT")
                    if lbl_toks:
                        var_labels[n_var_clean] = _strip_backticks(str(lbl_toks[0]))

                for map_t in child.children:
                    if isinstance(map_t, Tree) and map_t.data == "map_literal":
                        owner = var_labels.get(n_var_clean, n_var_clean)
                        for mkey in _extract_map_keys(map_t):
                            referenced_props.append((owner, mkey))

            elif child.data in ("rel_in_empty", "rel_out_empty", "rel_undir_empty"):
                e_var = f"__e_{syn_edge_idx}"
                syn_edge_idx += 1
                edge_vars.append(e_var)
                if child.data == "rel_in_empty":
                    repl = f"<-[{e_var}]-"
                elif child.data == "rel_out_empty":
                    repl = f"-[{e_var}]->"
                else:
                    repl = f"-[{e_var}]-"
                edits.append((child.meta.start_pos, child.meta.end_pos, repl))

            elif child.data in ("rel_in", "rel_out", "rel_undir"):
                bracket = next(child.find_data("rel_bracket"))
                e_idents = _collect_child_tokens(bracket, "IDENT")
                has_range = any(
                    isinstance(bc, Tree) and bc.data == "range_spec"
                    for bc in bracket.children
                )
                rel_type_trees = [
                    bc
                    for bc in bracket.children
                    if isinstance(bc, Tree) and bc.data == "rel_type_spec"
                ]
                primary_rel_type: str | None = None
                if rel_type_trees:
                    rt_toks = _collect_child_tokens(rel_type_trees[0], "IDENT")
                    if rt_toks:
                        primary_rel_type = _strip_backticks(str(rt_toks[0]))

                if has_range:
                    has_varlen_rel = True
                    if e_idents:
                        e_var_clean = _strip_backticks(str(e_idents[0]))
                        if primary_rel_type:
                            var_labels[e_var_clean] = primary_rel_type
                else:
                    if e_idents:
                        e_var = str(e_idents[0])
                        e_var_clean = _strip_backticks(e_var)
                    else:
                        e_var = f"__e_{syn_edge_idx}"
                        e_var_clean = e_var
                        syn_edge_idx += 1
                        insert_pos = bracket.meta.start_pos + 1
                        edits.append((insert_pos, insert_pos, e_var))
                    if e_var not in edge_vars:
                        edge_vars.append(e_var)
                    if primary_rel_type:
                        var_labels[e_var_clean] = primary_rel_type

                for map_t in bracket.children:
                    if isinstance(map_t, Tree) and map_t.data == "map_literal":
                        owner = primary_rel_type or (
                            _strip_backticks(str(e_idents[0])) if e_idents else "REL"
                        )
                        for mkey in _extract_map_keys(map_t):
                            referenced_props.append((owner, mkey))

        if has_varlen_rel:
            if existing_path_var is not None:
                p_var = existing_path_var
            else:
                p_var = f"__p_{syn_path_idx}"
                syn_path_idx += 1
                edits.append((pat.meta.start_pos, pat.meta.start_pos, f"{p_var} = "))
            if p_var not in path_vars:
                path_vars.append(p_var)

    # Extract all `var.prop` accesses across WHERE, RETURN, ORDER BY, and MATCH expressions.
    for pf in tree.find_data("postfix_expr"):
        if not pf.children:
            continue
        base = pf.children[0]
        if isinstance(base, Tree) and base.data == "var_ref":
            base_toks = _collect_child_tokens(base, "IDENT")
            if not base_toks:
                continue
            var_name = _strip_backticks(str(base_toks[0]))
            for part in pf.children[1:]:
                if isinstance(part, Tree) and part.data == "prop_lookup":
                    prop_toks = _collect_child_tokens(part, "IDENT")
                    if prop_toks:
                        prop_name = _strip_backticks(str(prop_toks[0]))
                        owner = var_labels.get(var_name, var_name)
                        referenced_props.append((owner, prop_name))
                    break

    # Apply edits strictly within the MATCH ... WHERE ... prefix (before RETURN).
    prefix_text = raw_clean[:ret_start_pos]
    prefix_edits = sorted(
        (e for e in edits if e[1] <= ret_start_pos),
        key=lambda e: (e[0], e[1]),
        reverse=True,
    )
    rewritten_prefix = prefix_text
    for s_pos, e_pos, repl in prefix_edits:
        rewritten_prefix = rewritten_prefix[:s_pos] + repl + rewritten_prefix[e_pos:]
    rewritten_prefix = rewritten_prefix.strip()

    unique_ref_props = tuple(sorted(set(referenced_props)))

    # Build provenance RETURN projection.
    node_list_expr = f"[{', '.join(node_vars)}]" if node_vars else "[]"
    edge_list_expr = f"[{', '.join(edge_vars)}]" if edge_vars else "[]"
    if path_vars:
        p_list = f"[{', '.join(path_vars)}]"
        all_nodes_expr = (
            f"({node_list_expr} + REDUCE(__acc = [], __p IN {p_list} | __acc + nodes(__p)))"
        )
        all_edges_expr = (
            f"({edge_list_expr} + REDUCE(__acc = [], __p IN {p_list} "
            "| __acc + relationships(__p)))"
        )
    else:
        all_nodes_expr = node_list_expr
        all_edges_expr = edge_list_expr

    ref_props_literal = _render_prop_pairs_cypher_literal(unique_ref_props)
    provenance_cypher = (
        f"{rewritten_prefix} "
        f"RETURN [__x IN {all_nodes_expr} WHERE __x IS NOT NULL | elementId(__x)] AS gold_nodes, "
        f"[__e IN {all_edges_expr} WHERE __e IS NOT NULL | elementId(__e)] AS gold_edges, "
        f"{ref_props_literal} AS gold_referenced_properties"
    )

    return GoldProvenanceAnalysis(
        gold_cypher=cypher,
        ps_cypher=ps_cypher,
        ps_cypher_exec=ps_cypher_exec,
        fine_grained_eligible=True,
        ineligible_reason=None,
        uses_distinct=uses_distinct,
        provenance_cypher=provenance_cypher,
        node_vars=tuple(node_vars),
        edge_vars=tuple(edge_vars),
        path_vars=tuple(path_vars),
        var_labels=var_labels,
        referenced_properties=unique_ref_props,
    )


def precompute_gold_reference(
    question: CypherBenchQuestion,
    executor: ReadQueryExecutor,
    *,
    db_snapshot_id: str,
) -> GoldReferenceRecord:
    """Execute gold EX, official PSJS, and monotonic provenance queries once on read-only DB."""
    analysis = analyze_gold_cypher(question.gold_cypher)

    ex_cypher = prepare_cypher5_compat(question.gold_cypher)
    ex_rows = tuple(dict(r) for r in executor.run_read(ex_cypher))

    psjs_nodes: set[str] = set()
    if analysis.ps_cypher_exec:
        ps_rows = executor.run_read(analysis.ps_cypher_exec)
        for row in ps_rows:
            for val in row.values():
                if isinstance(val, str) and val:
                    psjs_nodes.add(val)
                elif isinstance(val, list | tuple):
                    for item in val:
                        if isinstance(item, str) and item:
                            psjs_nodes.add(item)

    gold_nodes: set[str] = set()
    gold_edges: set[str] = set()
    if analysis.fine_grained_eligible and analysis.provenance_cypher:
        prov_rows = executor.run_read(prepare_cypher5_compat(analysis.provenance_cypher))
        for row in prov_rows:
            raw_nodes = row.get("gold_nodes")
            if isinstance(raw_nodes, list | tuple):
                for nid in raw_nodes:
                    if isinstance(nid, str) and nid:
                        gold_nodes.add(nid)
            raw_edges = row.get("gold_edges")
            if isinstance(raw_edges, list | tuple):
                for eid in raw_edges:
                    if isinstance(eid, str) and eid:
                        gold_edges.add(eid)

    return GoldReferenceRecord(
        qid=question.qid,
        graph_name=question.graph_name,
        db_snapshot_id=db_snapshot_id,
        gold_cypher=question.gold_cypher,
        ps_cypher=analysis.ps_cypher,
        provenance_cypher=analysis.provenance_cypher,
        uses_distinct=analysis.uses_distinct,
        fine_grained_eligible=analysis.fine_grained_eligible,
        ineligible_reason=analysis.ineligible_reason,
        ex_rows=ex_rows,
        psjs_node_ids=tuple(sorted(psjs_nodes)),
        gold_nodes=tuple(sorted(gold_nodes)),
        gold_edges=tuple(sorted(gold_edges)),
        gold_referenced_properties=analysis.referenced_properties,
    )


def write_gold_references_jsonl(
    records: Sequence[GoldReferenceRecord],
    path: Path,
) -> None:
    """Persist immutable `GoldReferenceRecord`s to sanitized JSONL (R14)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for rec in records:
        safe_dict = sanitize_object(rec.model_dump(mode="json"))
        lines.append(json.dumps(safe_dict, ensure_ascii=False, sort_keys=True))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_gold_references_jsonl(
    path: Path,
    *,
    expected_db_snapshot_id: str | None = None,
) -> dict[str, GoldReferenceRecord]:
    """Load `gold_references.jsonl` keyed by `qid`, validating `db_snapshot_id` parity."""
    if not path.exists():
        raise FileNotFoundError(f"Gold references JSONL not found: {path}")

    records: dict[str, GoldReferenceRecord] = {}
    seen_snapshots: set[str] = set()
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        rec = GoldReferenceRecord.model_validate_json(line)
        seen_snapshots.add(rec.db_snapshot_id)
        if expected_db_snapshot_id is not None and rec.db_snapshot_id != expected_db_snapshot_id:
            raise ValueError(
                f"Gold reference snapshot mismatch at line {line_no} (qid='{rec.qid}'): "
                f"found '{rec.db_snapshot_id}', expected '{expected_db_snapshot_id}'."
            )
        if rec.qid in records:
            raise ValueError(f"Duplicate qid '{rec.qid}' in gold references file {path}.")
        records[rec.qid] = rec

    if len(seen_snapshots) > 1:
        raise ValueError(
            f"Mixed db_snapshot_id values inside {path}: {sorted(seen_snapshots)}"
        )
    return records
