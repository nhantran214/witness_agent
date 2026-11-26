"""Gold-query parity gates (CypherBench dev + blind test) and STaRK sanity gate (R1, KTD3, KTD7)."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from witness_rag.ingest.cypherbench_loader import CypherBenchQuestion
from witness_rag.ingest.stark_loader import StarkQARecord
from witness_rag.vector.protocol import VectorStore

_LEGACY_CALL_SUBQUERY_RE = re.compile(r"\bCALL\s*\{", re.IGNORECASE)
_CYPHER_PREFIX_RE = re.compile(r"^\s*CYPHER\s+\d+", re.IGNORECASE)


@runtime_checkable
class ReadQueryExecutor(Protocol):
    """Minimal read-only query executor protocol implemented by Neo4j Bolt or test doubles."""

    def run_read(
        self, cypher: str, params: Mapping[str, Any] | None = None
    ) -> list[dict[str, Any]]: ...


def prepare_cypher5_compat(cypher: str) -> str:
    """Prefix `CYPHER 5` only at execution time when legacy `CALL { ... }` syntax is detected.

    Always call official `get_ps_cypher()` BEFORE adding this prefix (KTD7).
    """
    stripped = cypher.strip()
    if not stripped or _CYPHER_PREFIX_RE.match(stripped):
        return stripped
    if _LEGACY_CALL_SUBQUERY_RE.search(stripped):
        return f"CYPHER 5 {stripped}"
    return stripped


def _normalize_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool:true" if value else "bool:false"
    if isinstance(value, int):
        return f"num:{float(value):.6f}"
    if isinstance(value, float):
        return f"num:{value:.6f}"
    if isinstance(value, list | tuple):
        inner = ",".join(_normalize_scalar(v) for v in value)
        return f"list:[{inner}]"
    if isinstance(value, dict):
        inner = ",".join(
            f"{k}:{_normalize_scalar(v)}"
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        )
        return f"map:{{{inner}}}"
    # Neo4j temporal values (neo4j.time.Date / datetime) expose iso_format() or isoformat().
    if hasattr(value, "iso_format"):
        return f"date:{value.iso_format()}"
    if hasattr(value, "isoformat"):
        return f"date:{value.isoformat()}"
    return f"str:{str(value).strip()}"


def canonicalize_ex_rows(rows: Sequence[Mapping[str, Any]]) -> Counter[tuple[str, ...]]:
    """Column-order-invariant multiset canonicalization matching CypherBench EX semantics."""
    multiset: Counter[tuple[str, ...]] = Counter()
    for row in rows:
        # Sort normalized cell tokens per row so column aliasing/permutation does not affect EX.
        sig = tuple(sorted(_normalize_scalar(v) for v in row.values()))
        multiset[sig] += 1
    return multiset


def ex_results_match(
    actual_rows: Sequence[Mapping[str, Any]],
    expected_rows: Sequence[Mapping[str, Any]],
) -> bool:
    """Return True iff actual_rows and expected_rows match under CypherBench EX semantics."""
    return canonicalize_ex_rows(actual_rows) == canonicalize_ex_rows(expected_rows)


# ---------------------------------------------------------------------------
# Official CypherBench execution accuracy (port of megagonlabs/cypherbench
# `cypherbench/metrics/execution_accuracy.py`: `to_hashable` + `result_eq`).
# ---------------------------------------------------------------------------


def _hashable_sort_key(value: Any) -> tuple[str, str]:
    return (type(value).__name__, repr(value))


def to_hashable(obj: Any) -> Any:
    """Official `to_hashable`: primitives as-is, temporal -> ISO string, lists -> sorted tuples."""
    if obj is None or isinstance(obj, str | int | float | bool):
        return obj
    if hasattr(obj, "iso_format"):  # neo4j.time.Date / DateTime / Time
        return obj.iso_format()
    if isinstance(obj, list | tuple | set | frozenset):
        items = [to_hashable(x) for x in obj]
        try:
            return tuple(sorted(items))
        except TypeError:  # mixed types: still deterministic
            return tuple(sorted(items, key=_hashable_sort_key))
    if isinstance(obj, Mapping):
        return tuple(sorted(((str(k), to_hashable(v)) for k, v in obj.items())))
    raise TypeError(f"Unsupported value type in EX comparison: {type(obj).__name__}")


def _row_values(row: Mapping[str, Any] | Sequence[Any]) -> list[Any]:
    """Driver records are dicts in RETURN order; `answer_json` rows are plain lists."""
    if isinstance(row, Mapping):
        return list(row.values())
    return list(row)


def gold_order_matters(gold_cypher: str) -> bool:
    """Official rule: row order is compared only when the gold query contains ORDER BY."""
    return "order by" in gold_cypher.lower()


def cypherbench_ex_equal(
    pred_rows: Sequence[Mapping[str, Any] | Sequence[Any]],
    gold_rows: Sequence[Mapping[str, Any] | Sequence[Any]],
    *,
    order_matters: bool,
) -> bool:
    """Official `result_eq`: equal up to a consistent column permutation (and row order unless
    `order_matters`), comparing rows as multisets so duplicates count."""
    pred = [tuple(to_hashable(v) for v in _row_values(r)) for r in pred_rows]
    gold = [tuple(to_hashable(v) for v in _row_values(r)) for r in gold_rows]
    if not pred and not gold:
        return True
    if len(pred) != len(gold):
        return False
    n_cols = len(gold[0])
    if any(len(r) != n_cols for r in pred) or any(len(r) != n_cols for r in gold):
        return False

    # Prune: pred column i can map to gold column j only if their value multisets agree
    # (necessary for any valid permutation). Then backtrack over consistent assignments.
    pred_cols = [Counter(r[i] for r in pred) for i in range(n_cols)]
    gold_cols = [Counter(r[j] for r in gold) for j in range(n_cols)]
    candidates = [
        [i for i in range(n_cols) if pred_cols[i] == gold_cols[j]] for j in range(n_cols)
    ]
    gold_multiset = Counter(gold)

    def _check(perm: list[int]) -> bool:
        permuted = [tuple(r[i] for i in perm) for r in pred]
        return permuted == gold if order_matters else Counter(permuted) == gold_multiset

    def _search(j: int, perm: list[int], used: set[int]) -> bool:
        if j == n_cols:
            return _check(perm)
        for i in candidates[j]:
            if i in used:
                continue
            perm.append(i)
            used.add(i)
            if _search(j + 1, perm, used):
                return True
            perm.pop()
            used.discard(i)
        return False

    return _search(0, [], set())


_ORDER_BY_TAIL_RE = re.compile(
    r"\bRETURN\s+(?P<ret>.+?)\s+ORDER\s+BY\s+(?P<key>.+?)"
    r"(?:\s+(?P<dir>ASC|DESC))?(?:\s+LIMIT\s+(?P<lim>\d+))?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_SORT_KEY_ALIAS = "__parity_sort_key"


def order_tie_equivalent(
    gold_cypher: str,
    actual_rows: Sequence[Mapping[str, Any] | Sequence[Any]],
    expected_rows: Sequence[Mapping[str, Any] | Sequence[Any]],
    executor: ReadQueryExecutor,
) -> bool:
    """Prove `expected_rows` is a valid ORDER BY result on this DB when it differs from ours.

    `ORDER BY k [LIMIT n]` leaves the order of rows with equal (or null) `k` undefined, so the
    reference may legitimately differ from our run inside tie groups. We re-run the gold query
    returning the sort key and without ORDER BY/LIMIT, then require that both results have the
    identical sequence of sort keys and that every reference row exists here with that key.
    Only single-expression `RETURN ... ORDER BY ...` tails are supported; anything else -> False.
    """
    m = _ORDER_BY_TAIL_RE.search(gold_cypher)
    if m is None or "," in m.group("ret") or " UNION " in gold_cypher.upper():
        return False
    aug = (
        gold_cypher[: m.start()]
        + f"RETURN {m.group('ret')}, {m.group('key')} AS {_SORT_KEY_ALIAS}"
    )
    full = executor.run_read(prepare_cypher5_compat(aug))

    keys_by_value: dict[Any, set[Any]] = {}
    for row in full:
        vals = _row_values(row)
        if len(vals) != 2:
            return False
        keys_by_value.setdefault(to_hashable(vals[0]), set()).add(to_hashable(vals[1]))

    def _key_seq(rows: Sequence[Mapping[str, Any] | Sequence[Any]]) -> list[Any] | None:
        seq: list[Any] = []
        for row in rows:
            vals = _row_values(row)
            if len(vals) != 1:
                return None
            keys = keys_by_value.get(to_hashable(vals[0]))
            if keys is None or len(keys) != 1:  # missing here, or ambiguous duplicate value
                return None
            seq.append(next(iter(keys)))
        return seq

    actual_seq, expected_seq = _key_seq(actual_rows), _key_seq(expected_rows)
    if actual_seq is None or expected_seq is None or actual_seq != expected_seq:
        return False
    if m.group("lim") is None:
        # Full result: same rows overall, only the order inside tie groups may differ.
        return cypherbench_ex_equal(actual_rows, expected_rows, order_matters=False)
    return True


def _reference_rows(
    q: CypherBenchQuestion,
    reference_rows_by_qid: Mapping[str, Sequence[Any]] | None,
    reference_executor: ReadQueryExecutor | None,
) -> Sequence[Any] | None:
    """Reference precedence: explicit rows -> reference executor -> dataset `answer_json`."""
    if reference_rows_by_qid is not None and q.qid in reference_rows_by_qid:
        return reference_rows_by_qid[q.qid]
    if reference_executor is not None:
        return reference_executor.run_read(prepare_cypher5_compat(q.gold_cypher))
    return q.answer_rows


def _safe_tie_check(
    gold_cypher: str,
    actual: Sequence[Any],
    expected: Sequence[Any],
    executor: ReadQueryExecutor,
) -> bool:
    try:
        return order_tie_equivalent(gold_cypher, actual, expected, executor)
    except Exception:
        return False


@dataclass(frozen=True)
class DevParityFailure:
    """Diagnostic entry allowed ONLY on dev graphs (never on blind test volumes)."""

    qid: str
    error_type: str
    detail: str


@dataclass(frozen=True)
class DevParityReport:
    """Full dev parity report (e.g. CypherBench `terrorist_attack`) requiring 100% pass."""

    graph_name: str
    total: int
    passed: int
    failed: int
    failures: tuple[DevParityFailure, ...]
    # Passed only after proving the reference is a valid ordering among ORDER BY ties.
    tie_equivalent: int = 0

    @property
    def passed_rate(self) -> float:
        return (self.passed / self.total) if self.total > 0 else 1.0

    @property
    def passed_gate(self) -> bool:
        return self.total > 0 and self.failed == 0

    def failure_breakdown(self) -> dict[str, int]:
        """Failure counts per error_type (dev graphs only; safe to print)."""
        return dict(sorted(Counter(f.error_type for f in self.failures).items()))


@dataclass(frozen=True)
class BlindTestParityReport:
    """Leak-free blind parity report for CypherBench test volumes (counts ONLY; zero text)."""

    graph_name: str
    total: int
    passed: int
    failed: int
    execution_errors: int
    type_errors: int
    tie_equivalent: int = 0

    @property
    def passed_rate(self) -> float:
        return (self.passed / self.total) if self.total > 0 else 1.0

    @property
    def passed_gate(self) -> bool:
        return (
            self.total > 0
            and self.failed == 0
            and self.execution_errors == 0
            and self.type_errors == 0
        )

    def to_safe_json(self) -> str:
        return json.dumps(
            {
                "graph_name": self.graph_name,
                "total": self.total,
                "passed": self.passed,
                "failed": self.failed,
                "execution_errors": self.execution_errors,
                "type_errors": self.type_errors,
                "tie_equivalent": self.tie_equivalent,
                "passed_rate": round(self.passed_rate, 6),
                "passed_gate": self.passed_gate,
            },
            indent=2,
            sort_keys=True,
        )


@dataclass(frozen=True)
class StarkSanityReport:
    """STaRK ingestion sanity gate report verifying answer_ids, fulltext, and vector parity."""

    graph_name: str
    total_unique_answer_ids: int
    found_candidate_answer_ids: int
    missing_answer_ids: tuple[int, ...]
    vector_checked: int
    vector_element_id_matched: int
    fulltext_identity_ok: bool
    fulltext_context_ok: bool

    @property
    def passed_gate(self) -> bool:
        return (
            self.total_unique_answer_ids > 0
            and len(self.missing_answer_ids) == 0
            and self.vector_element_id_matched == self.vector_checked
            and self.fulltext_identity_ok
            and self.fulltext_context_ok
        )


def _is_type_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        tok in msg
        for tok in ("typeerror", "invalid input", "cannot compare", "temporal", "coerc", "date")
    )


def run_cypherbench_dev_parity(
    graph_name: str,
    questions: Sequence[CypherBenchQuestion],
    target_executor: ReadQueryExecutor,
    *,
    reference_executor: ReadQueryExecutor | None = None,
    reference_rows_by_qid: Mapping[str, Sequence[Any]] | None = None,
) -> DevParityReport:
    """Verify 100% gold-query EX parity on CypherBench dev graph (`terrorist_attack`)."""
    passed = 0
    tie_equivalent = 0
    failures: list[DevParityFailure] = []

    for q in questions:
        exec_cypher = prepare_cypher5_compat(q.gold_cypher)
        try:
            actual = target_executor.run_read(exec_cypher)
        except Exception as exc:
            failures.append(
                DevParityFailure(
                    qid=q.qid,
                    error_type="type_error" if _is_type_error(exc) else "execution_error",
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        try:
            expected = _reference_rows(q, reference_rows_by_qid, reference_executor)
        except Exception as exc:
            failures.append(
                DevParityFailure(
                    qid=q.qid,
                    error_type="reference_error",
                    detail=f"Reference executor failed: {type(exc).__name__}: {exc}",
                )
            )
            continue

        if expected is None:
            # Fail closed: "the gold query executes" is not evidence of ingestion parity.
            failures.append(
                DevParityFailure(
                    qid=q.qid,
                    error_type="missing_reference",
                    detail="No reference result (answer_json / reference rows / executor).",
                )
            )
            continue

        order_matters = gold_order_matters(q.gold_cypher)
        if not cypherbench_ex_equal(actual, expected, order_matters=order_matters):
            if order_matters and _safe_tie_check(q.gold_cypher, actual, expected, target_executor):
                tie_equivalent += 1
                passed += 1
                continue
            failures.append(
                DevParityFailure(
                    qid=q.qid,
                    error_type="ex_mismatch",
                    detail=(
                        f"EX mismatch (actual_rows={len(actual)}, expected_rows={len(expected)})"
                    ),
                )
            )
            continue

        passed += 1

    return DevParityReport(
        graph_name=graph_name,
        total=len(questions),
        passed=passed,
        failed=len(failures),
        failures=tuple(failures),
        tie_equivalent=tie_equivalent,
    )


def run_cypherbench_blind_test_parity(
    graph_name: str,
    questions: Sequence[CypherBenchQuestion],
    target_executor: ReadQueryExecutor,
    *,
    reference_executor: ReadQueryExecutor | None = None,
    reference_rows_by_qid: Mapping[str, Sequence[Any]] | None = None,
) -> BlindTestParityReport:
    """Blind parity gate for CypherBench test volumes: emits ONLY aggregate counts (zero text)."""
    passed = 0
    tie_equivalent = 0
    failed = 0
    execution_errors = 0
    type_errors = 0

    for q in questions:
        exec_cypher = prepare_cypher5_compat(q.gold_cypher)
        try:
            actual = target_executor.run_read(exec_cypher)
        except Exception as exc:
            failed += 1
            if _is_type_error(exc):
                type_errors += 1
            else:
                execution_errors += 1
            continue

        try:
            expected = _reference_rows(q, reference_rows_by_qid, reference_executor)
        except Exception:
            failed += 1
            execution_errors += 1
            continue

        if expected is None:
            failed += 1
            continue
        order_matters = gold_order_matters(q.gold_cypher)
        if not cypherbench_ex_equal(actual, expected, order_matters=order_matters):
            if order_matters and _safe_tie_check(q.gold_cypher, actual, expected, target_executor):
                tie_equivalent += 1
                passed += 1
                continue
            failed += 1
            continue

        passed += 1

    return BlindTestParityReport(
        graph_name=graph_name,
        total=len(questions),
        passed=passed,
        failed=failed,
        execution_errors=execution_errors,
        type_errors=type_errors,
        tie_equivalent=tie_equivalent,
    )


def _probe_phrase(text: str, max_words: int = 6) -> str | None:
    words = [w for w in re.split(r"\s+", text.split(" | ")[0].strip()) if w][:max_words]
    if not words:
        return None
    phrase = " ".join(words).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{phrase}"'


def _fulltext_self_retrieval(
    executor: ReadQueryExecutor,
    index_name: str,
    text_rows: Sequence[Mapping[str, Any]],
    text_field: str,
) -> bool:
    """True iff every probed node is a match of `index_name` for a phrase of its own text.

    Membership, not rank: boilerplate phrases legitimately match thousands of nodes.
    """
    checked = 0
    for row in text_rows:
        phrase = _probe_phrase(str(row.get(text_field) or ""))
        if phrase is None:
            continue
        checked += 1
        res = executor.run_read(
            f"CALL db.index.fulltext.queryNodes('{index_name}', $q) "
            "YIELD node RETURN count(CASE WHEN node.node_idx = $target THEN 1 END) > 0 AS found",
            {"q": phrase, "target": row["node_idx"]},
        )
        if not (res and res[0].get("found")):
            return False
    return checked > 0


def run_stark_sanity_gate(
    graph_name: str,
    qa_records: Sequence[StarkQARecord],
    executor: ReadQueryExecutor,
    *,
    vector_store: VectorStore | None = None,
    vector_sample_limit: int = 200,
    fulltext_sample_limit: int = 50,
) -> StarkSanityReport:
    """Verify 100% answer_ids exist as candidate node_idx nodes + fulltext + vector parity."""
    unique_ids = sorted({aid for rec in qa_records for aid in rec.answer_ids})
    found_map: dict[int, str] = {}
    for start in range(0, len(unique_ids), 1000):
        chunk = unique_ids[start : start + 1000]
        rows = executor.run_read(
            "MATCH (n) WHERE n.node_idx IN $ids AND n.is_candidate = true "
            "RETURN n.node_idx AS node_idx, elementId(n) AS element_id",
            {"ids": chunk},
        )
        for row in rows:
            found_map[int(row["node_idx"])] = str(row["element_id"])

    missing = tuple(aid for aid in unique_ids if aid not in found_map)

    vector_checked = 0
    vector_matched = 0
    if vector_store is not None:
        for aid in unique_ids[:vector_sample_limit]:
            if aid not in found_map:
                continue
            vector_checked += 1
            sidecar_hit = vector_store.lookup_element(aid)
            if sidecar_hit is not None and sidecar_hit[0] == found_map[aid]:
                vector_matched += 1

    # Fulltext gate: each sampled answer node must be retrievable by an exact phrase from its
    # own indexed text. (A count over an arbitrary probe term is always >= 0 and proves nothing.)
    probe_ids = sorted(found_map)[:fulltext_sample_limit]
    ft_id_ok = False
    ft_ctx_ok = False
    if probe_ids:
        text_rows = executor.run_read(
            "MATCH (n) WHERE n.node_idx IN $ids "
            "RETURN n.node_idx AS node_idx, n.identity_text AS identity_text, "
            "n.context_text AS context_text",
            {"ids": probe_ids},
        )
        ft_id_ok = _fulltext_self_retrieval(
            executor, "ft_identity", text_rows, "identity_text"
        )
        ft_ctx_ok = _fulltext_self_retrieval(executor, "ft_context", text_rows, "context_text")

    return StarkSanityReport(
        graph_name=graph_name,
        total_unique_answer_ids=len(unique_ids),
        found_candidate_answer_ids=len(found_map),
        missing_answer_ids=missing,
        vector_checked=vector_checked,
        vector_element_id_matched=vector_matched,
        fulltext_identity_ok=ft_id_ok,
        fulltext_context_ok=ft_ctx_ok,
    )
