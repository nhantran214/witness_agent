"""4-Layer Cypher Sandbox and Lucene query escaper (R3, R5, AE5, U3).

Defense-in-depth layers:
  Layer 1 (Static): Strip strings/comments, block write/DDL/LOAD CSV keywords,
                    restrict CALL procedures to minimal read-only allowlist (allowing CALL { ... }),
                    and block unbounded variable-length paths (*, +, > max_hops_cap).
  Layer 2 (EXPLAIN): Require query_type == 'r', block GQLSTATUS 03N91, AllNodesScan,
                     and CartesianProduct / 03N90 (except single-entity EstimatedRows <= 4).
  Layer 3 (Engine): Executed solely via RoutingControl.READ on read_only=neo4j container.
  Layer 4 (Runtime): Translate Neo4j timeout/memory errors into SandboxViolationError.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

SandboxLayer = Literal[
    "STATIC_SYNTAX",
    "STATIC_WRITE",
    "STATIC_PROCEDURE",
    "STATIC_UNBOUNDED_PATH",
    "EXPLAIN_WRITE",
    "EXPLAIN_UNBOUNDED",
    "EXPLAIN_ALL_NODES_SCAN",
    "EXPLAIN_CARTESIAN",
    "RUNTIME_LIMIT",
]

# Lucene special chars requiring backslash escaping (AE5: BRCA1/2, IL-6, 10", C++).
_LUCENE_SPECIAL_CHARS = set(r'+-!(){}[]^"~*?:\/')
_LUCENE_BOOL_OPS = re.compile(r"\b(AND|OR|NOT)\b")

# Regexes applied to comment-stripped, literal-redacted Cypher text.
_BLOCKED_WRITE_RE = re.compile(
    r"\b("
    r"CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|FOREACH|"
    r"ALTER|GRANT|DENY|REVOKE|TERMINATE|"
    r"LOAD\s+CSV|"
    r"START\s+DATABASE|STOP\s+DATABASE|SHOW\s+USERS"
    r")\b",
    re.IGNORECASE,
)

# Matches any procedure invocation `CALL ns.proc`, with or without parentheses (standalone
# `CALL dbms.listConfig YIELD ...` is valid Cypher), including backticked / spaced name parts.
# Subqueries `CALL {`, `CALL (x) {` and `CALL () {` never start with an identifier, so they
# are not matched.
_CALL_NAME_PART = r"(?:`[^`]*`|[A-Za-z_][A-Za-z0-9_]*)"
_CALL_PROC_RE = re.compile(
    rf"\bCALL\s+({_CALL_NAME_PART}(?:\s*\.\s*{_CALL_NAME_PART})*)",
    re.IGNORECASE,
)


def _normalize_procedure_name(raw: str) -> str:
    """Collapse `` `dbms` . `listConfig` `` into `dbms.listConfig` for allowlist lookup."""
    return "".join(part.strip().strip("`") for part in re.split(r"(\.)", raw) if part.strip())

# Matches bracketed relationship specs `[...]` to inspect variable-length bounds.
_REL_BRACKET_RE = re.compile(r"\[([^\]]*)\]")

# Matches Quantified Path Patterns with unbounded repetition `) +`, `) *`, or `){1,}`.
_UNBOUNDED_QPP_RE = re.compile(r"\)\s*(?:\+|\*|\{\s*\d*\s*,\s*\})")

# Strict minimal read-only procedure allowlist (matches Dockerfile.neo4j-community).
ALLOWED_PROCEDURE_EXACT: frozenset[str] = frozenset(
    {
        "db.index.fulltext.querynodes",
        "db.index.fulltext.queryrelationships",
        "apoc.meta.schema",
        "apoc.meta.stats",
    }
)
ALLOWED_PROCEDURE_PREFIXES: tuple[str, ...] = (
    "apoc.coll.",
    "apoc.text.",
    "apoc.map.",
    "apoc.convert.",
)


class SandboxViolationError(RuntimeError):
    """Structured error raised whenever any of the 4 sandbox layers rejects a query."""

    def __init__(
        self,
        *,
        layer: SandboxLayer,
        code: str,
        message: str,
        repair_hint: str,
    ) -> None:
        super().__init__(f"[{layer}:{code}] {message}")
        self.layer = layer
        self.code = code
        self.message = message
        self.repair_hint = repair_hint

    def to_feedback_dict(self) -> dict[str, str]:
        return {
            "layer": self.layer,
            "code": self.code,
            "message": self.message,
            "repair_hint": self.repair_hint,
        }


@dataclass(frozen=True)
class ExplainPlanNode:
    """Normalized execution plan node extracted from Neo4j ResultSummary.plan or mock."""

    operator_type: str
    estimated_rows: float | None = None
    children: tuple[ExplainPlanNode, ...] = ()


@dataclass(frozen=True)
class ExplainSummary:
    """Normalized EXPLAIN summary consumed by Layer 2 sandbox validation."""

    query_type: str
    plan: ExplainPlanNode | None = None
    gql_statuses: tuple[str, ...] = ()
    notification_codes: tuple[str, ...] = ()


@runtime_checkable
class ExplainCapableExecutor(Protocol):
    """Minimal protocol required by Layer 2 EXPLAIN validation."""

    def explain(self, cypher: str, params: Mapping[str, Any] | None = None) -> ExplainSummary: ...


def escape_lucene_query(raw_text: str, *, escape_boolean_keywords: bool = True) -> str:
    """Escape Lucene special characters (`BRCA1/2`, `IL-6`, `10\"`, `C++`, `&&`, `||`) (AE5)."""
    text = raw_text.strip()
    if not text:
        return ""
    # Escape && and || first before character-by-character pass.
    out_chars: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if i + 1 < n and text[i : i + 2] in ("&&", "||"):
            out_chars.append("\\" + text[i : i + 2])
            i += 2
            continue
        if ch in _LUCENE_SPECIAL_CHARS:
            out_chars.append("\\" + ch)
        else:
            out_chars.append(ch)
        i += 1
    escaped = "".join(out_chars)
    if escape_boolean_keywords:
        # Lowercase standalone boolean operators so literal words like "NOT" don't break Lucene.
        escaped = _LUCENE_BOOL_OPS.sub(lambda m: m.group(1).lower(), escaped)
    return escaped


def _strip_comments_and_literals(cypher: str) -> str:
    """Remove comments and redact quoted string literals for reliable static Cypher scanning."""
    out: list[str] = []
    i = 0
    n = len(cypher)
    while i < n:
        ch = cypher[i]
        # Line comment // ...
        if ch == "/" and i + 1 < n and cypher[i + 1] == "/":
            i += 2
            while i < n and cypher[i] != "\n":
                i += 1
            out.append(" ")
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and cypher[i + 1] == "*":
            i += 2
            while i + 1 < n and not (cypher[i] == "*" and cypher[i + 1] == "/"):
                i += 1
            i += 2
            out.append(" ")
            continue
        # Single or double quoted string literal -> replace with empty quotes.
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                if cypher[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if cypher[i] == quote:
                    i += 1
                    break
                i += 1
            out.append(" '' ")
            continue
        # Backtick escaped identifier -> preserve neutral token.
        if ch == "`":
            i += 1
            while i < n:
                if cypher[i] == "`":
                    if i + 1 < n and cypher[i + 1] == "`":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" __id__ ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _is_procedure_allowed(proc_name: str) -> bool:
    lower = proc_name.lower()
    if lower in ALLOWED_PROCEDURE_EXACT:
        return True
    return any(lower.startswith(prefix) for prefix in ALLOWED_PROCEDURE_PREFIXES)


def _check_variable_length_brackets(cleaned: str, max_hops_cap: int) -> None:
    for m in _REL_BRACKET_RE.finditer(cleaned):
        body = m.group(1)
        if "*" not in body:
            continue
        star_idx = body.index("*")
        tail = body[star_idx + 1 :].strip()
        # Strip trailing property map `{...}` or `WHERE ...` inside bracket.
        tail = re.split(r"[\{\s]", tail, maxsplit=1)[0]
        if not tail:
            raise SandboxViolationError(
                layer="STATIC_UNBOUNDED_PATH",
                code="UNBOUNDED_VARLEN",
                message=f"Unbounded variable-length relationship '[*{tail}]' is forbidden.",
                repair_hint=(
                    f"Specify an explicit upper bound <= {max_hops_cap}, "
                    f"e.g. [*1..{max_hops_cap}]."
                ),
            )
        if ".." in tail:
            parts = tail.split("..", 1)
            lo_str, hi_str = parts[0].strip(), parts[1].strip()
            if not hi_str or not hi_str.isdigit():
                raise SandboxViolationError(
                    layer="STATIC_UNBOUNDED_PATH",
                    code="MISSING_UPPER_BOUND",
                    message=f"Variable-length path '[*{tail}]' lacks a numeric upper bound.",
                    repair_hint=f"Use bounded range [*1..{max_hops_cap}].",
                )
            hi = int(hi_str)
            lo = int(lo_str) if lo_str.isdigit() else 1
            if hi > max_hops_cap or hi < lo:
                raise SandboxViolationError(
                    layer="STATIC_UNBOUNDED_PATH",
                    code="HOPS_CAP_EXCEEDED",
                    message=f"Path bound [* {lo}..{hi}] exceeds max_hops_cap={max_hops_cap}.",
                    repair_hint=f"Reduce max_hops to at most {max_hops_cap}.",
                )
        elif tail.isdigit():
            if int(tail) > max_hops_cap:
                raise SandboxViolationError(
                    layer="STATIC_UNBOUNDED_PATH",
                    code="HOPS_CAP_EXCEEDED",
                    message=f"Fixed path length [*{tail}] exceeds max_hops_cap={max_hops_cap}.",
                    repair_hint=f"Reduce path length to at most {max_hops_cap}.",
                )
        else:
            raise SandboxViolationError(
                layer="STATIC_UNBOUNDED_PATH",
                code="MALFORMED_VARLEN",
                message=f"Malformed variable-length pattern '[*{tail}]'.",
                repair_hint=f"Use explicit integer bounds [*1..{max_hops_cap}].",
            )


def _iter_plan_nodes(root: ExplainPlanNode | None) -> Sequence[ExplainPlanNode]:
    if root is None:
        return ()
    nodes: list[ExplainPlanNode] = []
    stack = [root]
    while stack:
        cur = stack.pop()
        nodes.append(cur)
        stack.extend(cur.children)
    return nodes


def parse_neo4j_plan(raw_plan: Any) -> ExplainPlanNode | None:
    """Convert a neo4j.ResultSummary.plan object/dict into ExplainPlanNode."""
    if raw_plan is None:
        return None
    if isinstance(raw_plan, ExplainPlanNode):
        return raw_plan
    op = str(
        getattr(raw_plan, "operator_type", None)
        or (raw_plan.get("operatorType") if isinstance(raw_plan, Mapping) else "")
        or ""
    )
    args = (
        getattr(raw_plan, "arguments", None)
        or (raw_plan.get("args") if isinstance(raw_plan, Mapping) else None)
        or {}
    )
    est_raw = args.get("EstimatedRows") if isinstance(args, Mapping) else None
    est_rows = float(est_raw) if isinstance(est_raw, int | float) else None
    raw_children = (
        getattr(raw_plan, "children", None)
        or (raw_plan.get("children") if isinstance(raw_plan, Mapping) else None)
        or ()
    )
    children = tuple(c for c in (parse_neo4j_plan(ch) for ch in raw_children) if c is not None)
    return ExplainPlanNode(operator_type=op, estimated_rows=est_rows, children=children)


class CypherSandbox:
    """4-layer Cypher execution validator (R5, AE5)."""

    def __init__(
        self,
        *,
        max_hops_cap: int = 3,
        cartesian_single_entity_max_rows: float = 4.0,
    ) -> None:
        self.max_hops_cap = max_hops_cap
        self.cartesian_single_entity_max_rows = cartesian_single_entity_max_rows

    def validate_static(self, cypher: str) -> None:
        """Layer 1: Static lexical check against write/DDL, unsafe CALL procs, unbounded paths."""
        if not cypher or not cypher.strip():
            raise SandboxViolationError(
                layer="STATIC_SYNTAX",
                code="EMPTY_QUERY",
                message="Cypher query is empty.",
                repair_hint="Provide a valid read-only query.",
            )
        if ";" in _strip_comments_and_literals(cypher).strip().rstrip(";"):
            raise SandboxViolationError(
                layer="STATIC_SYNTAX",
                code="MULTI_STATEMENT",
                message="Multiple semicolon-separated Cypher statements are forbidden.",
                repair_hint="Emit a single read-only Cypher statement.",
            )

        cleaned = _strip_comments_and_literals(cypher)

        write_match = _BLOCKED_WRITE_RE.search(cleaned)
        if write_match is not None:
            raise SandboxViolationError(
                layer="STATIC_WRITE",
                code="FORBIDDEN_WRITE_KEYWORD",
                message=f"Forbidden write/admin clause detected: '{write_match.group(0)}'.",
                repair_hint=(
                    "Only read-only MATCH/OPTIONAL MATCH/WHERE/WITH/RETURN queries are allowed."
                ),
            )

        for call_m in _CALL_PROC_RE.finditer(cleaned):
            proc_name = _normalize_procedure_name(call_m.group(1))
            if not _is_procedure_allowed(proc_name):
                raise SandboxViolationError(
                    layer="STATIC_PROCEDURE",
                    code="FORBIDDEN_PROCEDURE",
                    message=(
                        f"Procedure 'CALL {proc_name}(...)' is not in the read-only allowlist."
                    ),
                    repair_hint=(
                        "Use only typed CISC operators; arbitrary APOC/DBMS calls are blocked."
                    ),
                )

        _check_variable_length_brackets(cleaned, self.max_hops_cap)

        if _UNBOUNDED_QPP_RE.search(cleaned):
            raise SandboxViolationError(
                layer="STATIC_UNBOUNDED_PATH",
                code="UNBOUNDED_QPP",
                message="Unbounded quantified path pattern (+, *, {m,}) is forbidden.",
                repair_hint=f"Use bounded path repetition with upper bound <= {self.max_hops_cap}.",
            )

    def validate_explain_summary(self, summary: ExplainSummary) -> None:
        """Layer 2: Inspect EXPLAIN plan and GQLSTATUS codes (R5, AE5)."""
        if summary.query_type.lower() != "r":
            raise SandboxViolationError(
                layer="EXPLAIN_WRITE",
                code="NON_READ_QUERY_TYPE",
                message=f"EXPLAIN reported non-read query_type='{summary.query_type}'.",
                repair_hint="Ensure the query performs strictly read-only operations.",
            )

        all_codes = set(summary.gql_statuses) | set(summary.notification_codes)
        if any("03N91" in c or "UnboundedVariableLengthPattern" in c for c in all_codes):
            raise SandboxViolationError(
                layer="EXPLAIN_UNBOUNDED",
                code="GQLSTATUS_03N91",
                message="Neo4j EXPLAIN flagged unbounded variable-length pattern (03N91).",
                repair_hint=f"Bound all variable-length paths to <= {self.max_hops_cap} hops.",
            )

        has_cartesian_notification = any("03N90" in c or "CartesianProduct" in c for c in all_codes)
        cartesian_nodes: list[ExplainPlanNode] = []

        for node in _iter_plan_nodes(summary.plan):
            op_lower = node.operator_type.lower()
            if "allnodesscan" in op_lower:
                raise SandboxViolationError(
                    layer="EXPLAIN_ALL_NODES_SCAN",
                    code="ALL_NODES_SCAN",
                    message="EXPLAIN plan contains forbidden AllNodesScan.",
                    repair_hint=(
                        "Always scope MATCH with a valid label or WHERE elementId(n) IN $ids."
                    ),
                )
            if "cartesianproduct" in op_lower:
                cartesian_nodes.append(node)

        if cartesian_nodes:
            for cnode in cartesian_nodes:
                if (
                    cnode.estimated_rows is None
                    or cnode.estimated_rows > self.cartesian_single_entity_max_rows
                ):
                    raise SandboxViolationError(
                        layer="EXPLAIN_CARTESIAN",
                        code="CARTESIAN_PRODUCT",
                        message=(
                            f"EXPLAIN plan contains CartesianProduct with "
                            f"EstimatedRows={cnode.estimated_rows} "
                            f"(limit <= {self.cartesian_single_entity_max_rows})."
                        ),
                        repair_hint=(
                            "Use PATTERN_INTERSECT (semi-join EXISTS) or bind anchors first."
                        ),
                    )
        elif has_cartesian_notification:
            raise SandboxViolationError(
                layer="EXPLAIN_CARTESIAN",
                code="GQLSTATUS_03N90",
                message=(
                    "EXPLAIN flagged CartesianProduct (03N90) without bounded single-entity rows."
                ),
                repair_hint=(
                    "Connect patterns or use EXISTS semi-joins instead of disconnected MATCH."
                ),
            )

    def validate_and_explain(
        self,
        cypher: str,
        params: Mapping[str, Any] | None,
        executor: ExplainCapableExecutor,
    ) -> ExplainSummary:
        """Run Layer 1 static check followed by Layer 2 EXPLAIN verification."""
        self.validate_static(cypher)
        summary = executor.explain(cypher, params)
        self.validate_explain_summary(summary)
        return summary

    @staticmethod
    def classify_runtime_error(exc: Exception) -> SandboxViolationError:
        """Layer 4: Translate Neo4j timeout/memory/read-only exceptions into structured feedback."""
        msg = f"{type(exc).__name__}: {exc}"
        lower = msg.lower()
        if "timeout" in lower or "timed out" in lower or "transactionterminated" in lower:
            return SandboxViolationError(
                layer="RUNTIME_LIMIT",
                code="TX_TIMEOUT",
                message=f"Neo4j transaction timed out: {msg}",
                repair_hint=(
                    "Narrow anchor pools, reduce k/max_hops, or use PATTERN_INTERSECT "
                    "from selective anchors."
                ),
            )
        if "memory" in lower or "oom" in lower or "pool" in lower:
            return SandboxViolationError(
                layer="RUNTIME_LIMIT",
                code="TX_MEMORY_LIMIT",
                message=f"Neo4j transaction memory cap exceeded: {msg}",
                repair_hint=(
                    "Avoid high-fanout expansions; filter early or intersect via low-degree anchor."
                ),
            )
        if "read-only" in lower or "readonly" in lower or "forbiddenonreadonly" in lower:
            return SandboxViolationError(
                layer="EXPLAIN_WRITE",
                code="ENGINE_READ_ONLY_REJECTED",
                message=f"Read-only Neo4j engine rejected query: {msg}",
                repair_hint="Only read-only queries are permitted.",
            )
        return SandboxViolationError(
            layer="RUNTIME_LIMIT",
            code="RUNTIME_QUERY_ERROR",
            message=msg,
            repair_hint="Check schema labels, relationship directions, and property value types.",
        )
