"""Class-specific deterministic minimality audit for Regime A & Regime B witnesses (KTD5, U5).

Audits three semantically distinct clause classes rather than applying an invalid uniform
monotonic check across non-monotone or soft clauses:

1. MONOTONIC_POSITIVE:
   - Sufficiency: all positive clause bindings are satisfied by W*.
   - Strict subset_f-minimality: removing ANY single witness edge OR any single non-identity
     projected property violates clause satisfaction / referenced property coverage.
2. NON_MONOTONIC_CERTIFICATE:
   - AbsenceCertificate non-redundancy & verification consistency.
   - GroupWitness non-redundancy, bounded sample cap (`len <= max_witness_nodes`), uniqueness,
     and exact truncation consistency (`truncated == (exact_cardinality > max_witness_nodes)`).
   - OptimalityCertificate non-redundancy and ordering consistency (`winner` vs `runner_up`).
3. REGIME_B_SOFT:
   - Phase-1 soft-score / threshold preservation on each candidate's pruned witness W*(a_i).
   - Absence of redundant non-contributing edges in W*(a_i).
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.clauses import ClauseMode, ClausePlan, ClauseType
from witness_rag.contracts.trace import CandidateEvidenceRecord, Phase1RegimeBPool
from witness_rag.contracts.witness import (
    AbsenceCertificate,
    ClauseClassAuditDetail,
    ClauseClassMinimalityReport,
    ClauseProofs,
    GroupWitness,
    MinimalityAudit,
    OptimalityCertificate,
    PositiveBinding,
    RankedCandidate,
    WitnessEdge,
    WitnessNode,
    WitnessSubgraph,
)

ClauseAuditClass = Literal[
    "MONOTONIC_POSITIVE",
    "NON_MONOTONIC_CERTIFICATE",
    "REGIME_B_SOFT",
]

DEFAULT_IDENTITY_PROPS: frozenset[str] = frozenset(
    {"eid", "node_idx", "id", "name", "title", "canonical_name"}
)

PositiveSatisfier = Callable[[WitnessSubgraph, str], bool]
SoftScoreEvaluator = Callable[[WitnessSubgraph, CandidateEvidenceRecord, str], float]


class ClassAuditResult(BaseModel):
    """Audit result for a single semantic clause class."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_class: ClauseAuditClass
    checked_count: int = Field(default=0, ge=0)
    passed_count: int = Field(default=0, ge=0)
    passed: bool = True
    violations: tuple[str, ...] = Field(default=())

    def to_contract_detail(self) -> ClauseClassAuditDetail:
        return ClauseClassAuditDetail(
            checked_count=self.checked_count,
            passed_count=self.passed_count,
            passed=self.passed,
            failures=self.violations,
        )


class MinimalityAuditReport(BaseModel):
    """Detailed class-specific minimality audit report convertible to MinimalityAudit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    by_clause_class: dict[str, ClassAuditResult] = Field(default_factory=dict)
    violations: tuple[str, ...] = Field(default=())
    trace_nodes: int = Field(default=0, ge=0)
    witness_nodes: int = Field(default=0, ge=0)
    trace_edges: int = Field(default=0, ge=0)
    witness_edges: int = Field(default=0, ge=0)
    compression_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    size_reduction_factor: float = Field(default=1.0, ge=0.0)

    def to_contract_audit(self) -> MinimalityAudit:
        """Convert to the canonical U1 MinimalityAudit contract."""
        mono = self.by_clause_class.get(
            "MONOTONIC_POSITIVE",
            ClassAuditResult(clause_class="MONOTONIC_POSITIVE"),
        )
        non_mono = self.by_clause_class.get(
            "NON_MONOTONIC_CERTIFICATE",
            ClassAuditResult(clause_class="NON_MONOTONIC_CERTIFICATE"),
        )
        soft = self.by_clause_class.get(
            "REGIME_B_SOFT",
            ClassAuditResult(clause_class="REGIME_B_SOFT"),
        )
        return MinimalityAudit(
            passed=self.passed,
            by_clause_class=ClauseClassMinimalityReport(
                monotone_positive=mono.to_contract_detail(),
                non_monotone_cert=non_mono.to_contract_detail(),
                soft_semantic=soft.to_contract_detail(),
            ),
            trace_nodes=self.trace_nodes,
            witness_nodes=self.witness_nodes,
            compression_ratio=self.compression_ratio,
        )


def compute_compression_metrics(
    *,
    trace_nodes: int,
    witness_nodes: int,
) -> tuple[float, float]:
    """Return `(compression_ratio_in_0_1, size_reduction_factor)`.

    - `compression_ratio` follows U1 `MinimalityAudit` contract (`ge=0.0, le=1.0`):
      `1.0 - (witness_nodes / trace_nodes)` when `trace_nodes > 0`, else `0.0`.
    - `size_reduction_factor` is `trace_nodes / witness_nodes` when `witness_nodes > 0`
      (or `float(trace_nodes)` when `witness_nodes == 0 and trace_nodes > 0`, else `1.0`).
    """
    eff_trace = max(trace_nodes, witness_nodes)
    if eff_trace <= 0:
        return 0.0, 1.0
    ratio = max(0.0, min(1.0, 1.0 - (witness_nodes / float(eff_trace))))
    factor = (
        eff_trace / float(witness_nodes)
        if witness_nodes > 0
        else float(eff_trace)
    )
    return round(ratio, 6), round(factor, 6)


def _undirected_connected(
    src_eid: str,
    dst_eid: str,
    edges: Sequence[WitnessEdge],
) -> bool:
    if src_eid == dst_eid:
        return True
    adj: dict[str, list[str]] = {}
    for e in edges:
        adj.setdefault(e.src, []).append(e.tgt)
        adj.setdefault(e.tgt, []).append(e.src)
    visited: set[str] = {src_eid}
    queue: deque[str] = deque([src_eid])
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, ()):
            if nxt == dst_eid:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def _reachable_from(root: str, edges: Sequence[WitnessEdge]) -> set[str]:
    adj: dict[str, list[str]] = {}
    for e in edges:
        adj.setdefault(e.src, []).append(e.tgt)
        adj.setdefault(e.tgt, []).append(e.src)
    seen = {root}
    queue: deque[str] = deque([root])
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def _audit_against_terminal_spec(
    witness_subgraph: WitnessSubgraph,
    root: str,
    groups: Mapping[str, frozenset[str]],
) -> tuple[int, int, list[str]]:
    """Spec-based sufficiency + strict leave-one-out minimality (independent of bindings).

    Each clause `cid` is satisfied iff some node of `groups[cid]` is connected to `root` in W.
    W is minimal iff every clause is satisfied, removing any single edge breaks at least one
    clause, and W has no node unreachable from `root`.
    """
    checked = 0
    passed = 0
    violations: list[str] = []
    edges = tuple(witness_subgraph.edges)

    def _all_satisfied(reach: set[str]) -> bool:
        return all(reach & g for g in groups.values())

    reach = _reachable_from(root, edges)
    for cid, group in sorted(groups.items()):
        checked += 1
        if reach & group:
            passed += 1
        else:
            violations.append(
                f"MONOTONIC_POSITIVE[{cid}]: required terminals {sorted(group)} are "
                f"disconnected from witness root '{root}'."
            )

    if _all_satisfied(reach):
        for edge in sorted(edges, key=lambda e: e.edge_id):
            checked += 1
            reduced = tuple(e for e in edges if e.edge_id != edge.edge_id)
            if _all_satisfied(_reachable_from(root, reduced)):
                violations.append(
                    f"MONOTONIC_POSITIVE[edge:{edge.edge_id}]: redundant edge — removing it "
                    "still satisfies every required clause (leave-one-out)."
                )
            else:
                passed += 1

    for node in witness_subgraph.nodes:
        checked += 1
        if node.element_id in reach:
            passed += 1
        else:
            violations.append(
                f"MONOTONIC_POSITIVE[node:{node.element_id}]: node not connected to witness "
                f"root '{root}'."
            )
    return checked, passed, violations


def _edges_have_redundant_cycle(
    edges: Sequence[WitnessEdge],
    protected_edge_ids: frozenset[str] = frozenset(),
) -> list[str]:
    """Detect cycle edges not separately protected (e.g., redundant 2-branch diamond paths)."""
    # Group parallel edges connecting the exact same undirected endpoints first.
    redundant: list[str] = []
    # Check if removing any non-protected edge preserves connectivity between its endpoints.
    edge_list = list(edges)
    for idx, edge in enumerate(edge_list):
        if edge.edge_id in protected_edge_ids:
            continue
        remaining = [e for i, e in enumerate(edge_list) if i != idx]
        if _undirected_connected(edge.src, edge.tgt, remaining):
            redundant.append(edge.edge_id)
    return redundant


def _audit_monotonic_positive(
    *,
    witness_subgraph: WitnessSubgraph,
    positive_bindings: Sequence[PositiveBinding],
    clause_plan: ClausePlan,
    identity_props: frozenset[str],
    positive_satisfier: PositiveSatisfier | None = None,
    required_endpoint_pairs: Mapping[str, tuple[str, str]] | None = None,
    allow_multiple_derivations: bool = False,
    allow_unreferenced_props: bool = False,
    certificate_node_ids: frozenset[str] = frozenset(),
    witness_root: str | None = None,
    required_terminal_groups: Mapping[str, frozenset[str]] | None = None,
    row_derivation_edge_sets: Sequence[frozenset[str]] = (),
) -> ClassAuditResult:
    """Audit sufficiency and strict subset_f-minimality for MONOTONIC_POSITIVE clauses."""
    violations: list[str] = []
    spec_mode = witness_root is not None and required_terminal_groups is not None
    nodes_by_eid: dict[str, WitnessNode] = {n.element_id: n for n in witness_subgraph.nodes}
    edges_by_eid: dict[str, WitnessEdge] = {e.edge_id: e for e in witness_subgraph.edges}

    positive_hard_clauses = tuple(
        c
        for c in clause_plan.clauses
        if c.mode == ClauseMode.HARD
        and c.type
        in (
            ClauseType.ANCHOR_ENTITY,
            ClauseType.STRUCTURAL_REL,
            ClauseType.ATTRIBUTE_PREDICATE,
        )
    )
    checked = 0
    passed = 0

    bindings_by_clause: dict[str, list[PositiveBinding]] = {}
    for b in positive_bindings:
        bindings_by_clause.setdefault(b.clause_id, []).append(b)

    # 1. Check sufficiency of every positive binding.
    all_bound_node_ids: set[str] = set()
    all_bound_edge_ids: set[str] = set()
    all_referenced_props: set[str] = set()

    for binding in positive_bindings:
        checked += 1
        binding_ok = True
        for nid in binding.node_element_ids:
            all_bound_node_ids.add(nid)
            if nid not in nodes_by_eid:
                binding_ok = False
                violations.append(
                    f"MONOTONIC_POSITIVE[{binding.clause_id}]: bound node '{nid}' "
                    "is missing from witness_subgraph."
                )
        for eid in binding.edge_ids:
            all_bound_edge_ids.add(eid)
            edge = edges_by_eid.get(eid)
            if edge is None:
                binding_ok = False
                violations.append(
                    f"MONOTONIC_POSITIVE[{binding.clause_id}]: bound edge '{eid}' "
                    "is missing from witness_subgraph."
                )
            else:
                if edge.src not in nodes_by_eid or edge.tgt not in nodes_by_eid:
                    binding_ok = False
                    violations.append(
                        f"MONOTONIC_POSITIVE[{binding.clause_id}]: edge '{eid}' endpoint "
                        f"({edge.src} -> {edge.tgt}) missing from witness_subgraph.nodes."
                    )
        for prop in binding.referenced_props:
            all_referenced_props.add(prop)
            has_prop = any(
                prop in nodes_by_eid[nid].projected_props
                for nid in binding.node_element_ids
                if nid in nodes_by_eid
            ) or any(
                prop in edges_by_eid[eid].projected_props
                for eid in binding.edge_ids
                if eid in edges_by_eid
            )
            if not has_prop:
                binding_ok = False
                violations.append(
                    f"MONOTONIC_POSITIVE[{binding.clause_id}]: referenced property '{prop}' "
                    "not present on any bound node or edge in witness_subgraph."
                )

        if positive_satisfier is not None and not positive_satisfier(
            witness_subgraph, binding.clause_id
        ):
            binding_ok = False
            violations.append(
                f"MONOTONIC_POSITIVE[{binding.clause_id}]: custom positive_satisfier "
                "returned False on witness_subgraph."
            )

        if binding_ok:
            passed += 1

    # Check required endpoint pairs (if provided).
    if required_endpoint_pairs:
        for cid, (src_eid, dst_eid) in sorted(required_endpoint_pairs.items()):
            checked += 1
            if _undirected_connected(src_eid, dst_eid, witness_subgraph.edges):
                passed += 1
            else:
                violations.append(
                    f"MONOTONIC_POSITIVE[{cid}]: required endpoints ({src_eid}, {dst_eid}) "
                    "are disconnected in witness_subgraph."
                )

    # 2. Check edge endpoint integrity & strict edge minimality.
    for edge in witness_subgraph.edges:
        checked += 1
        edge_ok = True
        if edge.src not in nodes_by_eid or edge.tgt not in nodes_by_eid:
            edge_ok = False
            violations.append(
                f"MONOTONIC_POSITIVE[edge:{edge.edge_id}]: dangling endpoint "
                f"({edge.src} -> {edge.tgt}) not in witness_subgraph.nodes."
            )
        elif spec_mode:
            pass  # leave-one-out against the clause specification runs below
        elif positive_satisfier is not None:
            reduced_edges = tuple(
                e for e in witness_subgraph.edges if e.edge_id != edge.edge_id
            )
            reduced_sub = witness_subgraph.model_copy(update={"edges": reduced_edges})
            clause_ids_to_check = tuple(
                dict.fromkeys(
                    [
                        *(b.clause_id for b in positive_bindings),
                        *(c.clause_id for c in positive_hard_clauses),
                    ]
                )
            )
            if clause_ids_to_check and all(
                positive_satisfier(reduced_sub, cid) for cid in clause_ids_to_check
            ):
                edge_ok = False
                violations.append(
                    f"MONOTONIC_POSITIVE[edge:{edge.edge_id}]: redundant edge — removing it "
                    "still satisfies all monotonic positive clauses."
                )
        else:
            if positive_bindings and edge.edge_id not in all_bound_edge_ids:
                edge_ok = False
                violations.append(
                    f"MONOTONIC_POSITIVE[edge:{edge.edge_id}]: redundant edge not referenced "
                    "by any PositiveBinding."
                )
            elif required_endpoint_pairs:
                reduced_edges = tuple(
                    e for e in witness_subgraph.edges if e.edge_id != edge.edge_id
                )
                if all(
                    _undirected_connected(s, d, reduced_edges)
                    for s, d in required_endpoint_pairs.values()
                ):
                    edge_ok = False
                    violations.append(
                        f"MONOTONIC_POSITIVE[edge:{edge.edge_id}]: redundant edge — removing it "
                        "preserves all required clause paths."
                    )

        if edge_ok:
            passed += 1

    # Check for unprotected redundant cycles (e.g., 2-path diamond redundancy) under
    # single-derivation / DISTINCT semantics when no custom satisfier already checked leave-one-out.
    if spec_mode:
        assert witness_root is not None and required_terminal_groups is not None
        s_checked, s_passed, s_violations = _audit_against_terminal_spec(
            witness_subgraph, witness_root, required_terminal_groups
        )
        checked += s_checked
        passed += s_passed
        violations.extend(s_violations)

    if (
        not allow_multiple_derivations
        and not spec_mode
        and positive_satisfier is None
        and not required_endpoint_pairs
        and len(witness_subgraph.edges) >= 2
    ):
        # An edge is uniquely protected if removing it leaves its owning clause with 0 edges.
        edge_clauses: dict[str, set[str]] = {}
        for b in positive_bindings:
            for eid in b.edge_ids:
                edge_clauses.setdefault(eid, set()).add(b.clause_id)
        protected: set[str] = set()
        for b in positive_bindings:
            if len(b.edge_ids) == 1:
                protected.add(b.edge_ids[0])
        if row_derivation_edge_sets:
            # Per-row check: every witness edge belongs to a kept row derivation, and no row
            # derivation contains a redundant cycle of its own.
            covered = frozenset().union(*row_derivation_edge_sets)
            redundant_set = {
                e.edge_id for e in witness_subgraph.edges if e.edge_id not in covered
            }
            for row_edges in row_derivation_edge_sets:
                redundant_set.update(
                    _edges_have_redundant_cycle(
                        [e for e in witness_subgraph.edges if e.edge_id in row_edges],
                        protected_edge_ids=frozenset(protected),
                    )
                )
            redundant_cycle_edges = sorted(redundant_set)
        else:
            redundant_cycle_edges = _edges_have_redundant_cycle(
                witness_subgraph.edges,
                protected_edge_ids=frozenset(protected),
            )
        if redundant_cycle_edges:
            checked += 1
            violations.append(
                f"MONOTONIC_POSITIVE[cycle]: redundant cycle edges detected "
                f"{sorted(redundant_cycle_edges)} (violates minimal single-derivation witness)."
            )

    # 3. Check strict property minimality (slim projection pi_{S(Phi)}).
    if not allow_unreferenced_props:
        allowed_node_props = identity_props | all_referenced_props
        for node in witness_subgraph.nodes:
            for prop_key in sorted(node.projected_props.keys()):
                checked += 1
                if prop_key in allowed_node_props:
                    passed += 1
                else:
                    violations.append(
                        f"MONOTONIC_POSITIVE[prop:{node.element_id}.{prop_key}]: "
                        "non-identity unreferenced property violates slim projection minimality."
                    )
        for edge in witness_subgraph.edges:
            for prop_key in sorted(edge.projected_props.keys()):
                checked += 1
                if prop_key in all_referenced_props:
                    passed += 1
                else:
                    violations.append(
                        f"MONOTONIC_POSITIVE[edge_prop:{edge.edge_id}.{prop_key}]: "
                        "unreferenced edge property violates slim projection minimality."
                    )

    # 4. Check node minimality (no dangling isolated noise nodes).
    if positive_bindings:
        incident_nodes: set[str] = set()
        for edge in witness_subgraph.edges:
            incident_nodes.add(edge.src)
            incident_nodes.add(edge.tgt)
        justified_nodes = all_bound_node_ids | incident_nodes | certificate_node_ids
        for node in witness_subgraph.nodes:
            checked += 1
            if node.element_id in justified_nodes:
                passed += 1
            else:
                violations.append(
                    f"MONOTONIC_POSITIVE[node:{node.element_id}]: redundant isolated node "
                    "not referenced by any binding, witness edge, or certificate."
                )

    return ClassAuditResult(
        clause_class="MONOTONIC_POSITIVE",
        checked_count=checked,
        passed_count=passed,
        passed=len(violations) == 0,
        violations=tuple(violations),
    )


def _audit_non_monotonic_certificates(
    *,
    witness_subgraph: WitnessSubgraph,
    absence_certificates: Sequence[AbsenceCertificate],
    group_witnesses: Sequence[GroupWitness],
    optimality_certificates: Sequence[OptimalityCertificate],
    max_witness_nodes: int,
) -> ClassAuditResult:
    """Audit non-redundancy and exact consistency of non-monotonic certificates."""
    violations: list[str] = []
    checked = 0
    passed = 0

    # 1. AbsenceCertificate non-redundancy & validity.
    seen_absence: set[tuple[str, str, str, str, str | None]] = set()
    for cert in absence_certificates:
        checked += 1
        key = (
            cert.clause_id,
            cert.subject_element_id,
            cert.forbidden_rel,
            cert.direction,
            cert.forbidden_target_label,
        )
        ok = True
        if key in seen_absence:
            ok = False
            violations.append(
                f"NON_MONOTONIC_CERTIFICATE[absence:{cert.clause_id}]: duplicate "
                f"AbsenceCertificate for subject='{cert.subject_element_id}', "
                f"rel='{cert.forbidden_rel}'."
            )
        else:
            seen_absence.add(key)
        if not cert.verified_absent:
            ok = False
            violations.append(
                f"NON_MONOTONIC_CERTIFICATE[absence:{cert.clause_id}]: certificate for "
                f"subject='{cert.subject_element_id}' has verified_absent=False."
            )
        if ok:
            passed += 1

    # 2. GroupWitness non-redundancy, bounded sample cap, uniqueness, truncation consistency.
    seen_groups: set[tuple[str, str, str]] = set()
    for gw in group_witnesses:
        checked += 1
        gkey_sig = json.dumps(gw.group_key, sort_keys=True, ensure_ascii=False, default=str)
        sig = (gw.clause_id, gkey_sig, gw.agg_fn)
        ok = True
        if sig in seen_groups:
            ok = False
            violations.append(
                f"NON_MONOTONIC_CERTIFICATE[group:{gw.clause_id}]: duplicate GroupWitness "
                f"for group_key={gkey_sig}, agg_fn={gw.agg_fn}."
            )
        else:
            seen_groups.add(sig)

        expected_truncated = gw.exact_cardinality > max_witness_nodes
        if gw.truncated != expected_truncated:
            ok = False
            violations.append(
                f"NON_MONOTONIC_CERTIFICATE[group:{gw.clause_id}]: witness_truncated "
                f"inconsistency — truncated={gw.truncated}, "
                f"exact_cardinality={gw.exact_cardinality}, "
                f"max_witness_nodes={max_witness_nodes}."
            )
        if len(gw.sampled_member_element_ids) > max_witness_nodes:
            ok = False
            violations.append(
                f"NON_MONOTONIC_CERTIFICATE[group:{gw.clause_id}]: sampled_member_element_ids "
                f"length {len(gw.sampled_member_element_ids)} exceeds "
                f"max_witness_nodes={max_witness_nodes}."
            )
        if len(gw.sampled_member_element_ids) > gw.exact_cardinality:
            ok = False
            violations.append(
                f"NON_MONOTONIC_CERTIFICATE[group:{gw.clause_id}]: sampled count "
                f"{len(gw.sampled_member_element_ids)} exceeds "
                f"exact_cardinality={gw.exact_cardinality}."
            )
        if len(set(gw.sampled_member_element_ids)) != len(gw.sampled_member_element_ids):
            ok = False
            violations.append(
                f"NON_MONOTONIC_CERTIFICATE[group:{gw.clause_id}]: duplicate member "
                "element_ids inside sampled_member_element_ids."
            )
        if ok:
            passed += 1

    # Subgraph-level truncation consistency when GroupWitnesses exist.
    if group_witnesses:
        checked += 1
        any_trunc = any(gw.truncated for gw in group_witnesses)
        max_card = max(gw.exact_cardinality for gw in group_witnesses)
        sub_ok = True
        if witness_subgraph.witness_truncated != any_trunc:
            sub_ok = False
            violations.append(
                f"NON_MONOTONIC_CERTIFICATE[subgraph]: witness_subgraph.witness_truncated="
                f"{witness_subgraph.witness_truncated} disagrees with GroupWitnesses "
                f"(expected {any_trunc})."
            )
        if (
            witness_subgraph.group_cardinality is not None
            and witness_subgraph.group_cardinality != max_card
            and witness_subgraph.group_cardinality not in {
                gw.exact_cardinality for gw in group_witnesses
            }
        ):
            sub_ok = False
            violations.append(
                f"NON_MONOTONIC_CERTIFICATE[subgraph]: group_cardinality="
                f"{witness_subgraph.group_cardinality} does not match any GroupWitness."
            )
        if sub_ok:
            passed += 1

    # 3. OptimalityCertificate non-redundancy & ordering consistency.
    seen_opt: set[tuple[str, str, str]] = set()
    for oc in optimality_certificates:
        checked += 1
        osig = (oc.clause_id, oc.sort_by, oc.sort_dir.upper())
        ok = True
        if osig in seen_opt:
            ok = False
            violations.append(
                f"NON_MONOTONIC_CERTIFICATE[opt:{oc.clause_id}]: duplicate OptimalityCertificate "
                f"for sort_by='{oc.sort_by}', sort_dir='{oc.sort_dir}'."
            )
        else:
            seen_opt.add(osig)

        if oc.winner_value is not None and oc.runner_up_value is not None:
            direction = oc.sort_dir.upper()
            try:
                if direction == "DESC" and oc.winner_value < oc.runner_up_value:
                    ok = False
                    violations.append(
                        f"NON_MONOTONIC_CERTIFICATE[opt:{oc.clause_id}]: DESC ordering violated "
                        f"(winner={oc.winner_value!r} < runner_up={oc.runner_up_value!r})."
                    )
                elif direction == "ASC" and oc.winner_value > oc.runner_up_value:
                    ok = False
                    violations.append(
                        f"NON_MONOTONIC_CERTIFICATE[opt:{oc.clause_id}]: ASC ordering violated "
                        f"(winner={oc.winner_value!r} > runner_up={oc.runner_up_value!r})."
                    )
            except TypeError:
                ok = False
                violations.append(
                    f"NON_MONOTONIC_CERTIFICATE[opt:{oc.clause_id}]: incomparable "
                    f"winner/runner_up types ({type(oc.winner_value).__name__} vs "
                    f"{type(oc.runner_up_value).__name__})."
                )
        if oc.total_compared < len(oc.winner_element_ids):
            ok = False
            violations.append(
                f"NON_MONOTONIC_CERTIFICATE[opt:{oc.clause_id}]: total_compared="
                f"{oc.total_compared} < len(winner_element_ids)={len(oc.winner_element_ids)}."
            )
        if ok:
            passed += 1

    return ClassAuditResult(
        clause_class="NON_MONOTONIC_CERTIFICATE",
        checked_count=checked,
        passed_count=passed,
        passed=len(violations) == 0,
        violations=tuple(violations),
    )


def _default_retained_soft_score(
    witness_slice: WitnessSubgraph,
    candidate_rec: CandidateEvidenceRecord,
    clause_id: str,
) -> float:
    """Default deterministic Phase-1 soft score retention estimator on pruned W*(a_i)."""
    base_score = float(candidate_rec.clause_scores.get(clause_id, 0.0))
    node_eids = witness_slice.node_element_ids()
    if candidate_rec.element_id not in node_eids:
        return 0.0
    return base_score


def _audit_regime_b_soft(
    *,
    ranked_candidates: Sequence[RankedCandidate],
    clause_plan: ClausePlan,
    phase1_pool: Phase1RegimeBPool | None,
    retained_soft_scores: Mapping[str, Mapping[str, float]] | None = None,
    soft_score_evaluator: SoftScoreEvaluator | None = None,
    anchor_element_ids: frozenset[str] = frozenset(),
    allow_non_minimal_slices: bool = False,
) -> ClassAuditResult:
    """Audit Phase-1 soft-score/threshold preservation and edge non-redundancy in Regime B."""
    violations: list[str] = []
    checked = 0
    passed = 0

    soft_clause_ids = tuple(
        c.clause_id for c in clause_plan.clauses if c.mode == ClauseMode.SOFT
    )
    soft_thresholds: dict[str, float] = (
        dict(phase1_pool.soft_thresholds) if phase1_pool is not None else {}
    )
    cand_records: dict[str, CandidateEvidenceRecord] = (
        {c.element_id: c for c in phase1_pool.candidates} if phase1_pool is not None else {}
    )

    for cand in ranked_candidates:
        rec = cand_records.get(cand.element_id)
        wslice = cand.witness_slice
        node_eids = wslice.node_element_ids()

        # 1. Soft-score / threshold preservation check per SOFT clause.
        all_soft_keys = tuple(
            dict.fromkeys(
                [
                    *soft_clause_ids,
                    *sorted(soft_thresholds.keys()),
                    *(
                        sorted(retained_soft_scores[cand.element_id].keys())
                        if retained_soft_scores and cand.element_id in retained_soft_scores
                        else ()
                    ),
                ]
            )
        )
        for cid in all_soft_keys:
            threshold = soft_thresholds.get(cid, 0.0)
            phase1_score: float | None = (
                rec.clause_scores.get(cid) if rec is not None else None
            )
            if retained_soft_scores is not None and cand.element_id in retained_soft_scores:
                if cid in retained_soft_scores[cand.element_id]:
                    retained_val: float | None = float(
                        retained_soft_scores[cand.element_id][cid]
                    )
                else:
                    retained_val = phase1_score
            elif soft_score_evaluator is not None and rec is not None:
                retained_val = float(soft_score_evaluator(wslice, rec, cid))
            elif rec is not None and cid in rec.clause_scores:
                retained_val = _default_retained_soft_score(wslice, rec, cid)
            else:
                retained_val = None

            if retained_val is None and phase1_score is None:
                continue

            checked += 1
            score_ok = True
            eff_retained = 0.0 if retained_val is None else retained_val
            # Only require threshold preservation when Phase 1 satisfied the threshold
            # (or when an explicit retained_soft_scores entry is audited without Phase-1 scores).
            phase1_met_threshold = (
                phase1_score is None or phase1_score >= threshold - 1e-9
            )
            if phase1_met_threshold and eff_retained < threshold - 1e-9:
                score_ok = False
                violations.append(
                    f"REGIME_B_SOFT[{cand.domain_id}:{cid}]: pruned witness soft score "
                    f"{eff_retained:.4f} dropped below Phase-1 threshold {threshold:.4f}."
                )
            elif (
                not phase1_met_threshold
                and phase1_score is not None
                and eff_retained < phase1_score - 1e-6
            ):
                score_ok = False
                violations.append(
                    f"REGIME_B_SOFT[{cand.domain_id}:{cid}]: soft score regressed from "
                    f"{phase1_score:.4f} to {eff_retained:.4f}."
                )
            if score_ok:
                passed += 1

        # 2. Structural integrity & no redundant non-contributing edge inside W*(a_i).
        if not allow_non_minimal_slices and wslice.edges:
            for edge in wslice.edges:
                checked += 1
                edge_ok = True
                if edge.src not in node_eids or edge.tgt not in node_eids:
                    edge_ok = False
                    violations.append(
                        f"REGIME_B_SOFT[{cand.domain_id}:edge:{edge.edge_id}]: dangling endpoint "
                        f"({edge.src} -> {edge.tgt}) outside witness_slice."
                    )
                elif not _undirected_connected(cand.element_id, edge.src, wslice.edges):
                    edge_ok = False
                    violations.append(
                        f"REGIME_B_SOFT[{cand.domain_id}:edge:{edge.edge_id}]: disconnected "
                        f"non-contributing edge unreachable from candidate '{cand.element_id}'."
                    )
                if edge_ok:
                    passed += 1

            # Check for redundant cycle edges (e.g., both diamond paths kept).
            cycle_edges = _edges_have_redundant_cycle(wslice.edges)
            if cycle_edges:
                checked += 1
                violations.append(
                    f"REGIME_B_SOFT[{cand.domain_id}:cycle]: redundant cycle edges "
                    f"{sorted(cycle_edges)} remain in candidate witness_slice."
                )

            # Check for non-contributing dead-end leaf edges when anchor_element_ids is known.
            if anchor_element_ids:
                deg: dict[str, int] = {}
                for e in wslice.edges:
                    deg[e.src] = deg.get(e.src, 0) + 1
                    deg[e.tgt] = deg.get(e.tgt, 0) + 1
                for nid, d in sorted(deg.items()):
                    if (
                        d == 1
                        and nid != cand.element_id
                        and nid not in anchor_element_ids
                    ):
                        checked += 1
                        violations.append(
                            f"REGIME_B_SOFT[{cand.domain_id}:leaf:{nid}]: non-contributing "
                            "dead-end leaf node/edge not required by candidate or anchors."
                        )

    return ClassAuditResult(
        clause_class="REGIME_B_SOFT",
        checked_count=checked,
        passed_count=passed,
        passed=len(violations) == 0,
        violations=tuple(violations),
    )


def audit_witness_minimality(
    *,
    witness_subgraph: WitnessSubgraph,
    clause_plan: ClausePlan,
    clause_proofs: ClauseProofs | None = None,
    ranked_candidates: Sequence[RankedCandidate] = (),
    phase1_pool: Phase1RegimeBPool | None = None,
    trace_nodes: int | None = None,
    trace_edges: int | None = None,
    max_witness_nodes: int = 50,
    identity_props: frozenset[str] = DEFAULT_IDENTITY_PROPS,
    positive_satisfier: PositiveSatisfier | None = None,
    required_endpoint_pairs: Mapping[str, tuple[str, str]] | None = None,
    retained_soft_scores: Mapping[str, Mapping[str, float]] | None = None,
    soft_score_evaluator: SoftScoreEvaluator | None = None,
    anchor_element_ids: frozenset[str] = frozenset(),
    allow_multiple_derivations: bool = False,
    allow_unreferenced_props: bool = False,
    allow_non_minimal_slices: bool = False,
    witness_root: str | None = None,
    required_terminal_groups: Mapping[str, frozenset[str]] | None = None,
    row_derivation_edge_sets: Sequence[frozenset[str]] = (),
) -> MinimalityAuditReport:
    """Run all three class-specific deterministic minimality audits and build report.

    Pass `witness_root` + `required_terminal_groups` (derived from Phase-1 clause anchors, not
    from W*) to audit sufficiency and leave-one-out minimality against the specification.

    Pass `row_derivation_edge_sets` (Regime A, DISTINCT: the one derivation kept per output
    row) to check single-derivation minimality per row instead of on the union of rows: two
    rows sharing two nodes (same weapon, same country) form a cycle in the union although
    each row's derivation needs all of its edges.
    """
    proofs = clause_proofs or ClauseProofs()
    group_witnesses = (
        proofs.aggregate_results.group_witnesses
        if proofs.aggregate_results is not None
        else ()
    )
    opt_certs = (
        proofs.aggregate_results.optimality_certificates
        if proofs.aggregate_results is not None
        else ()
    )

    cert_node_ids: set[str] = set()
    for ac in proofs.absence_certificates:
        cert_node_ids.add(ac.subject_element_id)
    for gw in group_witnesses:
        cert_node_ids.update(gw.sampled_member_element_ids)
    for oc in opt_certs:
        cert_node_ids.update(oc.winner_element_ids)

    mono_res = _audit_monotonic_positive(
        witness_subgraph=witness_subgraph,
        positive_bindings=proofs.positive_bindings,
        clause_plan=clause_plan,
        identity_props=identity_props,
        positive_satisfier=positive_satisfier,
        required_endpoint_pairs=required_endpoint_pairs,
        allow_multiple_derivations=allow_multiple_derivations,
        allow_unreferenced_props=allow_unreferenced_props,
        certificate_node_ids=frozenset(cert_node_ids),
        witness_root=witness_root,
        required_terminal_groups=required_terminal_groups,
        row_derivation_edge_sets=row_derivation_edge_sets,
    )

    non_mono_res = _audit_non_monotonic_certificates(
        witness_subgraph=witness_subgraph,
        absence_certificates=proofs.absence_certificates,
        group_witnesses=group_witnesses,
        optimality_certificates=opt_certs,
        max_witness_nodes=max_witness_nodes,
    )

    soft_res = _audit_regime_b_soft(
        ranked_candidates=ranked_candidates,
        clause_plan=clause_plan,
        phase1_pool=phase1_pool,
        retained_soft_scores=retained_soft_scores,
        soft_score_evaluator=soft_score_evaluator,
        anchor_element_ids=anchor_element_ids,
        allow_non_minimal_slices=allow_non_minimal_slices,
    )

    by_class: dict[str, ClassAuditResult] = {
        "MONOTONIC_POSITIVE": mono_res,
        "NON_MONOTONIC_CERTIFICATE": non_mono_res,
        "REGIME_B_SOFT": soft_res,
    }
    all_violations = (
        *mono_res.violations,
        *non_mono_res.violations,
        *soft_res.violations,
    )
    w_nodes = len(witness_subgraph.nodes)
    w_edges = len(witness_subgraph.edges)
    eff_trace_nodes = max(w_nodes, trace_nodes if trace_nodes is not None else w_nodes)
    eff_trace_edges = max(w_edges, trace_edges if trace_edges is not None else w_edges)
    comp_ratio, size_factor = compute_compression_metrics(
        trace_nodes=eff_trace_nodes,
        witness_nodes=w_nodes,
    )

    return MinimalityAuditReport(
        passed=len(all_violations) == 0,
        by_clause_class=by_class,
        violations=all_violations,
        trace_nodes=eff_trace_nodes,
        witness_nodes=w_nodes,
        trace_edges=eff_trace_edges,
        witness_edges=w_edges,
        compression_ratio=comp_ratio,
        size_reduction_factor=size_factor,
    )
