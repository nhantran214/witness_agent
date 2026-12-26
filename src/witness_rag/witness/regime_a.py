"""Two-Phase Regime A Deterministic Witness Closure (KTD5, AE3, U5).

Phase 1 (`RegimeAPhase1Extractor`):
    Executes the verified CompiledQuery (PSJS single-query OR psjs_fallback_mode multi-stage)
    against the read-only client, captures exact EX rows, compact Ganepola-style why-provenance
    derivations (node/edge tuples per output row), and non-monotonic certificates:
    - GroupWitness (bounded sample <= max_witness_nodes with exact cardinality & truncation flag)
    - OptimalityCertificate (ORDER BY ... LIMIT k / ARGMAX)
    - AbsenceCertificate (NOT EXISTS / OPTIONAL MATCH ... IS NULL)
    All Phase-1 artifacts serialize cleanly into RetrievalTrace (`Phase1RegimeABindings`).

Phase 2 (`close_regime_a_offline`):
    100% PURE PYTHON, ZERO NEO4J, BIT-IDENTICAL DETERMINISTIC.
    - Separates `compiled_psjs_cypher` (full bindings for official PSJS) from minimal W*.
    - Under DISTINCT semantics, picks strictly ONE canonical minimal derivation per distinct
      output row sorted by canonical `(domain_id, rel_type, edge_id)` tuple (never set order!).
    - Under bag semantics, preserves all derivations deterministically.
    - Applies slim property projection pi_{S(Phi)} keeping only clause-referenced & identity props.
    - Runs class-specific `audit_witness_minimality` and returns a validated `WitnessArtifact`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.compiler.ast_compiler import (
    AggregatePlanSpec,
    AstCypherCompiler,
    CompiledQuery,
    PropertyFilter,
)
from witness_rag.compiler.sandbox import SandboxViolationError
from witness_rag.contracts.clauses import (
    ClauseMode,
    ClausePlan,
    ClauseStatus,
    ClauseType,
    DomainId,
    OutputMode,
)
from witness_rag.contracts.trace import Phase1RegimeABindings
from witness_rag.contracts.trace import RowDerivation as RowDerivation
from witness_rag.contracts.witness import (
    AbsenceCertificate,
    AggregateResult,
    ClauseProofs,
    CompletionStatus,
    GroupWitness,
    OptimalityCertificate,
    PositiveBinding,
    Regime,
    WitnessArtifact,
    WitnessEdge,
    WitnessNode,
    WitnessSubgraph,
)
from witness_rag.memory.workspace import Workspace
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.executor import GraphQueryClient
from witness_rag.operators.observation import sanitize_node_properties
from witness_rag.witness.minimality_audit import (
    DEFAULT_IDENTITY_PROPS,
    audit_witness_minimality,
)

# Round 6 §10: the per-hop binding join below multiplies paths. A 6-hop chain through hub
# nodes (movie test, 21/12) reached tens of millions of bindings and 37 GB RSS. Past
# BINDING_PRUNE_AT bindings, a hop keeps at most `max_witness_nodes` paths per combination of
# the variables read later (later hop sources, absence sources, returned / grouped / counted /
# target variables): every distinct output row and group member keeps a real derivation path,
# only duplicate paths to the same projection are dropped. MAX_BINDINGS is the hard stop
# (`bindings_truncated`). Joins below BINDING_PRUNE_AT are unchanged.
BINDING_PRUNE_AT = 100_000
MAX_BINDINGS = 200_000


class _BoundedJoin:
    """The bindings of one hop, bounded past BINDING_PRUNE_AT (see the constants above).

    `admit` is asked before a binding is copied, so a dropped path costs no memory. Below
    BINDING_PRUNE_AT every path is admitted, as before.
    """

    def __init__(self, dst_var: str, later_vars: tuple[str, ...], per_key_max: int) -> None:
        self.items: list[tuple[dict[str, str | None], list[str]]] = []
        self.dst_var = dst_var
        self.later_vars = later_vars
        self.per_key_max = per_key_max
        self.per_key: dict[tuple[str | None, ...], int] = defaultdict(int)
        self.dropped = 0
        self.truncated = False

    def admit(self, var_map: Mapping[str, str | None], dst: str | None) -> bool:
        key = tuple(dst if v == self.dst_var else var_map.get(v) for v in self.later_vars)
        if len(self.items) >= BINDING_PRUNE_AT:
            if self.per_key[key] >= self.per_key_max:
                self.dropped += 1
                return False
            if len(self.items) >= MAX_BINDINGS:
                self.dropped += 1
                self.truncated = True
                return False
        self.per_key[key] += 1
        return True


class Phase1RegimeAPayload(BaseModel):
    """Self-contained Phase-1 Regime A artifact enabling 0-Neo4j deterministic Phase-2 replay."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    compiled_psjs_cypher: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    psjs_fallback_mode: bool = False
    uses_distinct: bool = True
    exact_rows: tuple[dict[str, Any], ...] = Field(default=())
    columns: tuple[str, ...] = Field(default=())
    derivations: tuple[RowDerivation, ...] = Field(default=())
    captured_nodes: tuple[WitnessNode, ...] = Field(default=())
    captured_edges: tuple[WitnessEdge, ...] = Field(default=())
    clause_node_map: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    clause_edge_map: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    clause_prop_map: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    group_witnesses: tuple[GroupWitness, ...] = Field(default=())
    optimality_certificates: tuple[OptimalityCertificate, ...] = Field(default=())
    absence_certificates: tuple[AbsenceCertificate, ...] = Field(default=())
    trace_node_ids: tuple[str, ...] = Field(default=())
    trace_edge_ids: tuple[str, ...] = Field(default=())
    max_witness_nodes: int = Field(default=50, ge=1)
    # Round 6 §10: duplicate paths dropped by the bounded join, and whether its hard cap cut it.
    binding_paths_dropped: int = 0
    bindings_truncated: bool = False

    def to_trace_bindings(self) -> Phase1RegimeABindings:
        """Convert to canonical U1 `Phase1RegimeABindings` stored inside `RetrievalTrace`."""
        agg_res: AggregateResult | None = None
        if (
            self.exact_rows
            or self.columns
            or self.group_witnesses
            or self.optimality_certificates
        ):
            agg_res = AggregateResult(
                columns=self.columns,
                rows=self.exact_rows,
                group_witnesses=self.group_witnesses,
                optimality_certificates=self.optimality_certificates,
            )
        return Phase1RegimeABindings(
            compiled_psjs_cypher=self.compiled_psjs_cypher,
            psjs_fallback_mode=self.psjs_fallback_mode,
            distinct_semantics=self.uses_distinct,
            raw_rows=self.exact_rows,
            captured_nodes=self.captured_nodes,
            captured_edges=self.captured_edges,
            clause_node_map=dict(self.clause_node_map),
            clause_edge_map=dict(self.clause_edge_map),
            clause_prop_map=dict(self.clause_prop_map),
            absence_certificates=self.absence_certificates,
            aggregate_result=agg_res,
            row_derivations=self.derivations,
        )

    @classmethod
    def from_trace_bindings(
        cls,
        bindings: Phase1RegimeABindings,
        *,
        max_witness_nodes: int = 50,
    ) -> Phase1RegimeAPayload:
        """Reconstruct `Phase1RegimeAPayload` cleanly from `RetrievalTrace.phase1_regime_a`."""
        agg = bindings.aggregate_result
        columns = (
            agg.columns
            if agg is not None and agg.columns
            else (tuple(bindings.raw_rows[0].keys()) if bindings.raw_rows else ())
        )
        exact_rows = agg.rows if agg is not None and agg.rows else bindings.raw_rows
        return cls(
            compiled_psjs_cypher=bindings.compiled_psjs_cypher,
            psjs_fallback_mode=bindings.psjs_fallback_mode,
            uses_distinct=bindings.distinct_semantics,
            exact_rows=exact_rows,
            columns=columns,
            derivations=bindings.row_derivations,
            captured_nodes=bindings.captured_nodes,
            captured_edges=bindings.captured_edges,
            clause_node_map=dict(bindings.clause_node_map),
            clause_edge_map=dict(bindings.clause_edge_map),
            clause_prop_map=dict(bindings.clause_prop_map),
            group_witnesses=agg.group_witnesses if agg is not None else (),
            optimality_certificates=(
                agg.optimality_certificates if agg is not None else ()
            ),
            absence_certificates=bindings.absence_certificates,
            trace_node_ids=tuple(n.element_id for n in bindings.captured_nodes),
            trace_edge_ids=tuple(e.edge_id for e in bindings.captured_edges),
            max_witness_nodes=max_witness_nodes,
        )


def _canonical_node_key(node: WitnessNode) -> tuple[str, str]:
    return (str(node.domain_id), node.element_id)


def _canonical_edge_key(
    edge: WitnessEdge,
    nodes_by_eid: Mapping[str, WitnessNode],
) -> tuple[str, str, str, str]:
    src = nodes_by_eid.get(edge.src)
    dst = nodes_by_eid.get(edge.tgt)
    src_did = str(src.domain_id) if src is not None else edge.src
    dst_did = str(dst.domain_id) if dst is not None else edge.tgt
    return (src_did, edge.rel_type, dst_did, edge.edge_id)


def _canonical_row_signature(row: Mapping[str, Any]) -> str:
    return json.dumps(dict(row), sort_keys=True, ensure_ascii=False, default=str)


def select_distinct_row_derivations(payload: Phase1RegimeAPayload) -> tuple[RowDerivation, ...]:
    """The single canonical minimal derivation kept per distinct output row (DISTINCT semantics).

    Shared by the offline closure (which builds the witness from these derivations) and the
    minimality audit (which checks each row's derivation on its own: rows that share nodes
    legitimately form cycles in the union of their derivations). Returns () under bag
    semantics or when no per-row derivations were recorded.
    """
    if not (payload.derivations and payload.uses_distinct):
        return ()
    nodes_by_eid = {n.element_id: n for n in payload.captured_nodes}
    edges_by_eid = {e.edge_id: e for e in payload.captured_edges}

    def _node_key(eid: str) -> tuple[str, str]:
        node = nodes_by_eid.get(eid)
        return _canonical_node_key(node) if node is not None else (eid, eid)

    def _edge_key(eid: str) -> tuple[str, str, str, str]:
        edge = edges_by_eid.get(eid)
        return (
            _canonical_edge_key(edge, nodes_by_eid) if edge is not None else (eid, "", eid, eid)
        )

    by_row: dict[str, list[RowDerivation]] = defaultdict(list)
    for drv in payload.derivations:
        by_row[_canonical_row_signature(drv.output_row)].append(drv)
    return tuple(
        min(
            by_row[row_sig],
            key=lambda d: (
                len(d.edge_ids),
                len(d.node_element_ids),
                tuple(sorted(_edge_key(e) for e in d.edge_ids)),
                tuple(sorted(_node_key(n) for n in d.node_element_ids)),
            ),
        )
        for row_sig in sorted(by_row.keys())
    )


def row_derivation_edge_sets(payload: Phase1RegimeAPayload) -> tuple[frozenset[str], ...]:
    """Edge sets of the per-row derivations kept in the witness (for the minimality audit)."""
    return tuple(frozenset(d.edge_ids) for d in select_distinct_row_derivations(payload))


def _extract_referenced_props_from_spec(
    spec: AggregatePlanSpec,
    clause_plan: ClausePlan,
    domain_id_prop: str,
) -> dict[str, tuple[str, ...]]:
    """Derive exact clause -> referenced property mapping S(Phi) from AggregatePlanSpec."""
    props: list[str] = []
    for flt in spec.root_filters:
        props.append(flt.prop)
    for hop in spec.hops:
        for ef in hop.edge_filters:
            props.append(ef.prop)
        for df in hop.dst_filters:
            props.append(df.prop)
    for abs_c in spec.absence_constraints:
        for ef in abs_c.edge_filters:
            props.append(ef.prop)
    if spec.unwind_prop:
        props.append(spec.unwind_prop)
    for gb in spec.group_by:
        if "." in gb:
            props.append(gb.split(".", 1)[1])
    if spec.agg_prop:
        props.append(spec.agg_prop)
    for rf in spec.return_fields:
        if "." in rf:
            props.append(rf.split(".", 1)[1])
    if spec.sort_by and "." in spec.sort_by:
        props.append(spec.sort_by.split(".", 1)[1])
    if spec.compare is not None:
        props.extend(("name", spec.compare.prop))

    unique_props = tuple(dict.fromkeys(p for p in props if p and p != domain_id_prop))
    if not unique_props:
        return {}

    attr_clauses = [
        c.clause_id
        for c in clause_plan.clauses
        if c.type in (ClauseType.ATTRIBUTE_PREDICATE, ClauseType.AGGREGATION_ORDER)
    ]
    target_cid = (
        attr_clauses[0]
        if attr_clauses
        else (
            spec.bound_clause_ids[0]
            if spec.bound_clause_ids
            else clause_plan.clauses[0].clause_id
        )
    )
    return {target_cid: unique_props}


class RegimeAPhase1Extractor:
    """Online Phase-1 Regime A extractor capturing EX rows, provenance bindings & certificates."""

    def __init__(
        self,
        client: GraphQueryClient,
        registry: SchemaSymbolRegistry,
        compiler: AstCypherCompiler,
        *,
        max_witness_nodes: int = 50,
    ) -> None:
        self.client = client
        self.registry = registry
        self.compiler = compiler
        self.max_witness_nodes = max_witness_nodes
        # Set by _extract_plan_bindings (Round 6 §10).
        self.binding_paths_dropped = 0
        self.bindings_truncated = False

    def _hydrate_nodes(
        self, element_ids: Sequence[str]
    ) -> dict[str, WitnessNode]:
        unique_eids = list(dict.fromkeys(e for e in element_ids if e))
        if not unique_eids:
            return {}
        qres = self.client.hydrate_nodes_by_element_ids(unique_eids)
        nodes: dict[str, WitnessNode] = {}
        for row in qres.rows:
            eid = str(row["element_id"])
            did: DomainId = row["domain_id"]
            labels = tuple(str(x) for x in row.get("labels", ()))
            raw_props = (
                dict(row["props"]) if isinstance(row.get("props"), Mapping) else {}
            )
            clean_props = sanitize_node_properties(raw_props, max_list_len=128)
            is_cand = (
                bool(clean_props["is_candidate"])
                if isinstance(clean_props.get("is_candidate"), bool)
                else None
            )
            nodes[eid] = WitnessNode(
                domain_id=did,
                element_id=eid,
                labels=labels,
                projected_props=clean_props,
                is_candidate=is_cand,
            )
        return nodes

    def _extract_plan_bindings(
        self,
        spec: AggregatePlanSpec,
        clause_plan: ClausePlan,
        exact_rows: tuple[dict[str, Any], ...],
    ) -> tuple[
        dict[str, WitnessNode],
        dict[str, WitnessEdge],
        list[RowDerivation],
        list[GroupWitness],
        list[OptimalityCertificate],
        list[AbsenceCertificate],
    ]:
        """Extract why-provenance bindings and non-monotonic certificates via read-only ops."""
        if spec.compare is not None:
            # The compiled comparison reads the two named nodes only; whatever else the model
            # put in the plan did not run (and may not even name real relation types).
            spec = spec.model_copy(update={"hops": (), "absence_constraints": ()})
        did_prop = self.registry.domain_id_property
        nodes_map: dict[str, WitnessNode] = {}
        edges_map: dict[str, WitnessEdge] = {}

        # 1. Seed root bindings (a comparison binds exactly its two named nodes).
        root_filters: list[PropertyFilter] = (
            [PropertyFilter(prop="name", op="IN", value=list(spec.compare.names))]
            if spec.compare is not None
            else list(spec.root_filters)
        )
        if spec.root_entity_ref is not None:
            root_filters.append(
                PropertyFilter(
                    prop=did_prop,
                    op="=",
                    value=spec.root_entity_ref.domain_id,
                )
            )
        root_eids: list[str] = []
        if spec.root_element_ids and spec.root_entity_ref is None and spec.compare is None:
            hydrated_roots = self._hydrate_nodes(spec.root_element_ids)
            nodes_map.update(hydrated_roots)
            root_eids = list(hydrated_roots.keys())
        else:
            root_q = self.compiler.compile_exact_prop_search(
                spec.root_label,
                root_filters,
                limit=max(500, self.max_witness_nodes * 10),
            )
            root_res = self.client.execute_compiled(root_q)
            root_eids = [str(r["element_id"]) for r in root_res.rows if r.get("element_id")]

        # Each binding maps var_name -> element_id (or None) plus edge_ids list.
        bindings: list[tuple[dict[str, str | None], list[str]]] = [
            ({spec.root_var: eid}, []) for eid in root_eids
        ]
        var_labels: dict[str, str] = {
            spec.root_var: self.registry.resolve_label(spec.root_label)
        }
        self.binding_paths_dropped = 0
        self.bindings_truncated = False
        final_vars = {
            f.split(".", 1)[0] for f in (*spec.return_fields, *spec.group_by)
        } | {v for v in (spec.target_var, spec.agg_var) if v}
        final_vars |= {a.src_var for a in spec.absence_constraints}

        # 2. Step through each hop via compile_typed_expand to capture exact edge_ids.
        for hop_idx, hop in enumerate(spec.hops):
            norm_rel = self.registry.resolve_rel(hop.rel_type)
            src_lbl = hop.src_label or var_labels.get(hop.src_var)
            dst_lbl = (
                hop.dst_entity_ref.label
                if hop.dst_entity_ref is not None
                else hop.dst_label
            )
            if dst_lbl:
                var_labels[hop.dst_var] = self.registry.resolve_label(dst_lbl)

            src_eids_for_hop = list(
                dict.fromkeys(
                    b[0][hop.src_var]
                    for b in bindings
                    if b[0].get(hop.src_var) is not None
                )
            )
            dst_filters = list(hop.dst_filters)
            if hop.dst_entity_ref is not None:
                dst_filters.append(
                    PropertyFilter(
                        prop=did_prop,
                        op="=",
                        value=hop.dst_entity_ref.domain_id,
                    )
                )

            by_src: dict[str, list[tuple[str, str | None]]] = defaultdict(list)
            if src_eids_for_hop:
                exp_q = self.compiler.compile_typed_expand(
                    rel_type=norm_rel,
                    source_element_ids=[s for s in src_eids_for_hop if s is not None],
                    source_label=src_lbl,
                    target_label=dst_lbl,
                    direction=hop.direction,
                    max_hops=1,
                    edge_filters=hop.edge_filters,
                    target_filters=dst_filters,
                    limit=max(1000, self.max_witness_nodes * 20),
                )
                exp_res = self.client.execute_compiled(exp_q)
                for row in exp_res.rows:
                    seid = str(row.get("src_element_id", ""))
                    teid = str(row.get("element_id", ""))
                    edge_id = (
                        str(row["edge_id"]) if row.get("edge_id") is not None else None
                    )
                    if seid and teid:
                        by_src[seid].append((teid, edge_id))
                        if edge_id and edge_id not in edges_map:
                            edges_map[edge_id] = WitnessEdge(
                                edge_id=edge_id,
                                src=seid,
                                tgt=teid,
                                rel_type=norm_rel,
                            )

            later_vars = tuple(
                sorted(final_vars | {h.src_var for h in spec.hops[hop_idx + 1:]})
            )
            join = _BoundedJoin(hop.dst_var, later_vars, self.max_witness_nodes)
            next_bindings = join.items
            for var_map, eids in bindings:
                sval = var_map.get(hop.src_var)
                if sval is None:
                    if hop.optional and join.admit(var_map, None):
                        nm = dict(var_map)
                        nm[hop.dst_var] = None
                        next_bindings.append((nm, list(eids)))
                    continue
                stepped = by_src.get(sval, [])
                if stepped:
                    for teid, edge_id in stepped:
                        if not join.admit(var_map, teid):
                            continue
                        nm = dict(var_map)
                        nm[hop.dst_var] = teid
                        ne = list(eids)
                        if edge_id is not None:
                            ne.append(edge_id)
                        next_bindings.append((nm, ne))
                elif hop.optional and join.admit(var_map, None):
                    nm = dict(var_map)
                    nm[hop.dst_var] = None
                    next_bindings.append((nm, list(eids)))
            self.binding_paths_dropped += join.dropped
            self.bindings_truncated = self.bindings_truncated or join.truncated
            bindings = next_bindings

        # 3. Apply absence_constraints and collect AbsenceCertificates.
        absence_certs: list[AbsenceCertificate] = []
        for abs_c in spec.absence_constraints:
            src_eids_abs = list(
                dict.fromkeys(
                    b[0][abs_c.src_var]
                    for b in bindings
                    if b[0].get(abs_c.src_var) is not None
                )
            )
            if not src_eids_abs:
                continue
            src_lbl = abs_c.src_label or var_labels.get(abs_c.src_var)
            abs_q = self.compiler.compile_check_absence(
                source_element_ids=[s for s in src_eids_abs if s is not None],
                source_label=src_lbl,
                forbidden_rel=abs_c.forbidden_rel,
                direction=abs_c.direction,
                forbidden_target_label=abs_c.forbidden_target_label,
                forbidden_target_entity_ref=abs_c.forbidden_target_entity_ref,
                forbidden_target_element_ids=abs_c.forbidden_target_element_ids,
                edge_filters=abs_c.edge_filters,
                limit=max(500, len(src_eids_abs) + 10),
            )
            abs_res = self.client.execute_compiled(abs_q)
            passing_eids = {str(r["element_id"]) for r in abs_res.rows if r.get("element_id")}
            norm_rel = self.registry.resolve_rel(abs_c.forbidden_rel)
            tgt_lbl = (
                abs_c.forbidden_target_entity_ref.label
                if abs_c.forbidden_target_entity_ref is not None
                else abs_c.forbidden_target_label
            )
            dec = self.registry.infer_direction(
                norm_rel,
                src_label=src_lbl,
                dst_label=tgt_lbl,
                requested=abs_c.direction,
            )
            cid = abs_c.clause_id or next(
                (
                    c.clause_id
                    for c in clause_plan.clauses
                    if c.type == ClauseType.NEGATION_ABSENCE
                ),
                "absence",
            )
            for row in abs_res.rows:
                absence_certs.append(
                    AbsenceCertificate(
                        clause_id=cid,
                        subject_element_id=str(row["element_id"]),
                        subject_domain_id=row["domain_id"],
                        forbidden_rel=norm_rel,
                        direction=dec.direction,
                        forbidden_target_label=tgt_lbl,
                        verified_absent=True,
                        checked_candidate_count=len(src_eids_abs),
                    )
                )
            bindings = [
                b for b in bindings if b[0].get(abs_c.src_var) in passing_eids
            ]

        # 4. Hydrate all touched nodes.
        touched_eids = [
            eid
            for var_map, _ in bindings
            for eid in var_map.values()
            if eid is not None
        ]
        hydrated = self._hydrate_nodes(touched_eids)
        nodes_map.update(hydrated)

        def _eval_field(var_map: Mapping[str, str | None], field_expr: str) -> Any:
            if "." in field_expr:
                vname, pname = field_expr.split(".", 1)
                neid = var_map.get(vname)
                if neid is None or neid not in nodes_map:
                    return None
                return nodes_map[neid].projected_props.get(pname)
            neid = var_map.get(field_expr)
            if neid is None or neid not in nodes_map:
                return None
            return nodes_map[neid].domain_id

        derivations: list[RowDerivation] = []
        group_witnesses: list[GroupWitness] = []
        opt_certs: list[OptimalityCertificate] = []

        agg_clause_id = next(
            (
                c.clause_id
                for c in clause_plan.clauses
                if c.type == ClauseType.AGGREGATION_ORDER
            ),
            spec.bound_clause_ids[0] if spec.bound_clause_ids else "aggregate",
        )

        # 5. Build derivations / GroupWitnesses / OptimalityCertificates.
        if spec.compare is not None:
            # The one answer row derives from both compared nodes (their compared property).
            if exact_rows and nodes_map:
                derivations.append(
                    RowDerivation(
                        row_index=0,
                        output_row=dict(exact_rows[0]),
                        node_element_ids=tuple(sorted(nodes_map)),
                        edge_ids=(),
                        clause_ids=spec.bound_clause_ids,
                    )
                )
        elif spec.agg_fn is None:
            for idx, (var_map, eids) in enumerate(bindings):
                row_dict: dict[str, Any] = {}
                if spec.return_fields:
                    for rf in spec.return_fields:
                        alias = rf.replace(".", "_") if "." in rf else rf
                        row_dict[alias] = _eval_field(var_map, rf)
                else:
                    t_eid = var_map.get(spec.target_var)
                    row_dict["domain_id"] = (
                        nodes_map[t_eid].domain_id
                        if t_eid is not None and t_eid in nodes_map
                        else None
                    )
                used_nodes = tuple(
                    dict.fromkeys(v for v in var_map.values() if v is not None)
                )
                used_edges = tuple(dict.fromkeys(eids))
                derivations.append(
                    RowDerivation(
                        row_index=idx,
                        output_row=row_dict,
                        node_element_ids=used_nodes,
                        edge_ids=used_edges,
                        clause_ids=spec.bound_clause_ids,
                    )
                )
        else:
            # Partition bindings by group_by key.
            grouped_bindings: dict[str, list[tuple[dict[str, str | None], list[str]]]] = (
                defaultdict(list)
            )
            for b in bindings:
                gkey: dict[str, Any] = {}
                for gb in spec.group_by:
                    alias = gb.replace(".", "_") if "." in gb else gb
                    gkey[alias] = _eval_field(b[0], gb)
                grouped_bindings[_canonical_row_signature(gkey)].append(b)

            agg_var = spec.agg_var or spec.target_var
            for row_idx, row in enumerate(exact_rows):
                agg_val = row.get(spec.agg_alias)
                gkey_row = {k: v for k, v in row.items() if k != spec.agg_alias}
                matching = grouped_bindings.get(_canonical_row_signature(gkey_row), [])

                member_eids_raw = [
                    var_map[agg_var]
                    for var_map, _ in matching
                    if var_map.get(agg_var) is not None
                ]
                unique_members = sorted(
                    {m for m in member_eids_raw if m is not None},
                    key=lambda eid: (
                        str(nodes_map[eid].domain_id) if eid in nodes_map else eid,
                        eid,
                    ),
                )
                exact_card = (
                    int(agg_val)
                    if spec.agg_fn in ("COUNT", "COUNT_DISTINCT")
                    and isinstance(agg_val, int)
                    and not isinstance(agg_val, bool)
                    else len(unique_members)
                )
                exact_card = max(0, exact_card)
                sampled_members = tuple(unique_members[: self.max_witness_nodes])
                is_truncated = exact_card > self.max_witness_nodes
                group_witnesses.append(
                    GroupWitness(
                        clause_id=agg_clause_id,
                        group_key=gkey_row,
                        agg_fn=spec.agg_fn,
                        agg_value=agg_val,
                        exact_cardinality=exact_card,
                        sampled_member_element_ids=sampled_members,
                        truncated=is_truncated,
                    )
                )

                # Attach bounded representative derivation for this group.
                sampled_set = set(sampled_members)
                rep_nodes: list[str] = []
                rep_edges: list[str] = []
                seen_n: set[str] = set()
                seen_e: set[str] = set()
                for var_map, eids in matching:
                    m_eid = var_map.get(agg_var)
                    if m_eid is not None and m_eid not in sampled_set:
                        continue
                    for nid in var_map.values():
                        if nid is not None and nid not in seen_n:
                            seen_n.add(nid)
                            rep_nodes.append(nid)
                    for eid in eids:
                        if eid not in seen_e:
                            seen_e.add(eid)
                            rep_edges.append(eid)
                if rep_nodes or rep_edges:
                    derivations.append(
                        RowDerivation(
                            row_index=row_idx,
                            output_row=dict(row),
                            node_element_ids=tuple(rep_nodes),
                            edge_ids=tuple(rep_edges),
                            clause_ids=spec.bound_clause_ids,
                        )
                    )

        # 6. Build OptimalityCertificate for ORDER BY ... LIMIT k / ARGMAX.
        if spec.sort_by and exact_rows:
            sort_col = (
                spec.sort_by
                if spec.sort_by in exact_rows[0]
                else spec.sort_by.replace(".", "_")
            )
            full_rows_for_opt: Sequence[Mapping[str, Any]] = exact_rows
            if spec.limit is not None and len(exact_rows) < 2:
                unlimited_spec = spec.model_copy(update={"limit": None})
                unlim_compiled = self.compiler.compile_aggregate_project(unlimited_spec)
                try:
                    unlim_rows = self.client.execute_compiled(unlim_compiled).rows
                except SandboxViolationError as exc:
                    # Round 6 §10: without its LIMIT a hub-crossing query can exceed Neo4j's
                    # time or memory budget (the answer query itself finished); the
                    # certificate then compares the rows that query returned.
                    if exc.layer != "RUNTIME_LIMIT":
                        raise
                    unlim_rows = []
                if unlim_rows:
                    full_rows_for_opt = unlim_rows

            winner_val = full_rows_for_opt[0].get(sort_col)
            runner_up_val = (
                full_rows_for_opt[1].get(sort_col) if len(full_rows_for_opt) > 1 else None
            )

            # Identify winner element_id(s) deterministically from nodes_map if possible.
            winner_eids: list[str] = []
            if spec.group_by and exact_rows:
                first_gb = spec.group_by[0]
                gb_alias = first_gb.replace(".", "_") if "." in first_gb else first_gb
                winner_key_val = full_rows_for_opt[0].get(gb_alias)
                if winner_key_val is not None:
                    for eid_cand, wnode in sorted(
                        nodes_map.items(),
                        key=lambda kv: (str(kv[1].domain_id), kv[0]),
                    ):
                        if str(wnode.domain_id) == str(winner_key_val):
                            winner_eids.append(eid_cand)
                            break
            if (
                not winner_eids
                and group_witnesses
                and group_witnesses[0].sampled_member_element_ids
            ):
                if derivations and derivations[0].node_element_ids:
                    winner_eids.append(derivations[0].node_element_ids[0])
                else:
                    winner_eids.append(group_witnesses[0].sampled_member_element_ids[0])
            elif not winner_eids and derivations and derivations[0].node_element_ids:
                winner_eids.append(derivations[0].node_element_ids[0])

            opt_certs.append(
                OptimalityCertificate(
                    clause_id=agg_clause_id,
                    sort_by=spec.sort_by,
                    sort_dir=spec.sort_dir,
                    winner_element_ids=tuple(winner_eids),
                    winner_value=winner_val,
                    runner_up_value=runner_up_val,
                    total_compared=len(full_rows_for_opt),
                )
            )

        return (
            nodes_map,
            edges_map,
            derivations,
            group_witnesses,
            opt_certs,
            absence_certs,
        )

    def extract(
        self,
        *,
        compiled_query: CompiledQuery,
        clause_plan: ClausePlan,
        plan_spec: AggregatePlanSpec | None = None,
        cached_rows: Sequence[Mapping[str, Any]] | None = None,
        workspace: Workspace | None = None,
        extra_trace_nodes: Sequence[WitnessNode] = (),
        extra_trace_edges: Sequence[WitnessEdge] = (),
    ) -> Phase1RegimeAPayload:
        """Execute Phase 1 against read-only client (reusing cached_rows when available)."""
        self.binding_paths_dropped = 0
        self.bindings_truncated = False
        if cached_rows is not None:
            exact_rows = tuple(dict(r) for r in cached_rows)
        else:
            qres = self.client.execute_compiled(compiled_query)
            exact_rows = tuple(dict(r) for r in qres.rows)
        columns = tuple(exact_rows[0].keys()) if exact_rows else ()

        nodes_map: dict[str, WitnessNode] = {n.element_id: n for n in extra_trace_nodes}
        edges_map: dict[str, WitnessEdge] = {e.edge_id: e for e in extra_trace_edges}
        derivations: list[RowDerivation] = []
        group_witnesses: list[GroupWitness] = []
        opt_certs: list[OptimalityCertificate] = []
        absence_certs: list[AbsenceCertificate] = []
        clause_prop_map: dict[str, tuple[str, ...]] = {}

        if plan_spec is not None:
            (
                spec_nodes,
                spec_edges,
                spec_derivs,
                spec_gws,
                spec_opts,
                spec_abs,
            ) = self._extract_plan_bindings(plan_spec, clause_plan, exact_rows)
            nodes_map.update(spec_nodes)
            edges_map.update(spec_edges)
            derivations.extend(spec_derivs)
            group_witnesses.extend(spec_gws)
            opt_certs.extend(spec_opts)
            absence_certs.extend(spec_abs)
            clause_prop_map.update(
                _extract_referenced_props_from_spec(
                    plan_spec, clause_plan, self.registry.domain_id_property
                )
            )

        # Merge any certificates already recorded in workspace (e.g., CHECK_ABSENCE / UNION).
        trace_node_ids: list[str] = list(nodes_map.keys())
        if workspace is not None:
            for eid in workspace.provenance_dag.all_touched_element_ids():
                if eid not in trace_node_ids:
                    trace_node_ids.append(eid)
            for cert in workspace.witness_ledger.absence_certificates:
                absence_certs.append(cert)
            if not group_witnesses:
                group_witnesses.extend(workspace.witness_ledger.group_witnesses)
            if not opt_certs:
                opt_certs.extend(workspace.witness_ledger.optimality_certificates)

        # Hydrate any nodes referenced by absence certificates that aren't in nodes_map yet.
        missing_cert_eids = [
            c.subject_element_id
            for c in absence_certs
            if c.subject_element_id not in nodes_map
        ]
        if missing_cert_eids:
            nodes_map.update(self._hydrate_nodes(missing_cert_eids))

        sorted_nodes = tuple(sorted(nodes_map.values(), key=_canonical_node_key))
        sorted_edges = tuple(
            sorted(
                edges_map.values(),
                key=lambda e: _canonical_edge_key(e, nodes_map),
            )
        )

        clause_node_map: dict[str, tuple[str, ...]] = {}
        clause_edge_map: dict[str, tuple[str, ...]] = {}
        for cid in compiled_query.bound_clause_ids:
            clause_node_map[cid] = tuple(n.element_id for n in sorted_nodes)
            clause_edge_map[cid] = tuple(e.edge_id for e in sorted_edges)

        return Phase1RegimeAPayload(
            compiled_psjs_cypher=compiled_query.cypher,
            params=dict(compiled_query.params),
            psjs_fallback_mode=compiled_query.psjs_fallback_mode,
            uses_distinct=compiled_query.uses_distinct,
            exact_rows=exact_rows,
            columns=columns,
            derivations=tuple(derivations),
            captured_nodes=sorted_nodes,
            captured_edges=sorted_edges,
            clause_node_map=clause_node_map,
            clause_edge_map=clause_edge_map,
            clause_prop_map=clause_prop_map,
            group_witnesses=tuple(group_witnesses),
            optimality_certificates=tuple(opt_certs),
            absence_certificates=tuple(absence_certs),
            trace_node_ids=tuple(dict.fromkeys(trace_node_ids)),
            trace_edge_ids=tuple(e.edge_id for e in sorted_edges),
            max_witness_nodes=self.max_witness_nodes,
            binding_paths_dropped=self.binding_paths_dropped,
            bindings_truncated=self.bindings_truncated,
        )


def close_regime_a_offline(
    *,
    trace_id: str,
    db_snapshot_id: str,
    clause_plan: ClausePlan,
    phase1: Phase1RegimeAPayload | Phase1RegimeABindings,
    max_witness_nodes: int = 50,
    completion_status: CompletionStatus | None = None,
    identity_props: frozenset[str] = DEFAULT_IDENTITY_PROPS,
) -> WitnessArtifact:
    """Phase 2 Regime A offline witness closure: 100% pure Python, 0 Neo4j, bit-identical.

    - Preserves `compiled_psjs_cypher` untouched for official PSJS evaluation.
    - Under DISTINCT semantics, picks strictly ONE canonical minimal derivation per distinct
      output row sorted deterministically by `(domain_id, rel_type, edge_id)`.
    - Under bag semantics, retains all derivations faithfully.
    - Enforces bounded GroupWitness truncation and deduplicates all non-monotonic certificates.
    - Applies slim property projection pi_{S(Phi)} keeping only identity + clause-referenced props.
    """
    payload = (
        phase1
        if isinstance(phase1, Phase1RegimeAPayload)
        else Phase1RegimeAPayload.from_trace_bindings(
            phase1, max_witness_nodes=max_witness_nodes
        )
    )
    eff_max_nodes = min(max_witness_nodes, payload.max_witness_nodes)

    nodes_by_eid: dict[str, WitnessNode] = {
        n.element_id: n for n in payload.captured_nodes
    }
    edges_by_eid: dict[str, WitnessEdge] = {
        e.edge_id: e for e in payload.captured_edges
    }

    def _node_sort_key(eid: str) -> tuple[str, str]:
        node = nodes_by_eid.get(eid)
        return _canonical_node_key(node) if node is not None else (eid, eid)

    def _edge_sort_key(eid: str) -> tuple[str, str, str, str]:
        edge = edges_by_eid.get(eid)
        return (
            _canonical_edge_key(edge, nodes_by_eid)
            if edge is not None
            else (eid, "", eid, eid)
        )

    # 1. Normalize & deduplicate non-monotonic certificates deterministically.
    seen_abs: set[tuple[str, str, str, str, str | None]] = set()
    norm_abs: list[AbsenceCertificate] = []
    for cert in sorted(
        payload.absence_certificates,
        key=lambda c: (
            c.clause_id,
            str(c.subject_domain_id),
            c.subject_element_id,
            c.forbidden_rel,
            c.direction,
            c.forbidden_target_label or "",
        ),
    ):
        akey = (
            cert.clause_id,
            cert.subject_element_id,
            cert.forbidden_rel,
            cert.direction,
            cert.forbidden_target_label,
        )
        if akey not in seen_abs:
            seen_abs.add(akey)
            norm_abs.append(cert)

    seen_gw: set[tuple[str, str, str]] = set()
    norm_gws: list[GroupWitness] = []
    for gw in sorted(
        payload.group_witnesses,
        key=lambda g: (
            g.clause_id,
            _canonical_row_signature(g.group_key),
            g.agg_fn,
        ),
    ):
        gsig = (gw.clause_id, _canonical_row_signature(gw.group_key), gw.agg_fn)
        if gsig in seen_gw:
            continue
        seen_gw.add(gsig)
        unique_members = sorted(
            dict.fromkeys(gw.sampled_member_element_ids),
            key=_node_sort_key,
        )[: min(eff_max_nodes, gw.exact_cardinality)]
        norm_gws.append(
            gw.model_copy(
                update={
                    "sampled_member_element_ids": tuple(unique_members),
                    "truncated": gw.exact_cardinality > eff_max_nodes,
                }
            )
        )

    seen_opt: set[tuple[str, str, str]] = set()
    norm_opts: list[OptimalityCertificate] = []
    for oc in sorted(
        payload.optimality_certificates,
        key=lambda o: (o.clause_id, o.sort_by, o.sort_dir.upper()),
    ):
        osig = (oc.clause_id, oc.sort_by, oc.sort_dir.upper())
        if osig not in seen_opt:
            seen_opt.add(osig)
            sorted_winners = tuple(
                sorted(dict.fromkeys(oc.winner_element_ids), key=_node_sort_key)
            )
            norm_opts.append(
                oc.model_copy(update={"winner_element_ids": sorted_winners})
            )

    # 2. Select minimal derivations under DISTINCT vs bag semantics.
    selected_node_ids: set[str] = set()
    selected_edge_ids: set[str] = set()

    if payload.derivations:
        if payload.uses_distinct:
            for best in select_distinct_row_derivations(payload):
                selected_node_ids.update(best.node_element_ids)
                selected_edge_ids.update(best.edge_ids)
        else:
            ordered_derivs = sorted(
                payload.derivations,
                key=lambda d: (
                    d.row_index,
                    tuple(sorted(_edge_sort_key(e) for e in d.edge_ids)),
                    tuple(sorted(_node_sort_key(n) for n in d.node_element_ids)),
                ),
            )
            for drv in ordered_derivs:
                selected_node_ids.update(drv.node_element_ids)
                selected_edge_ids.update(drv.edge_ids)
    else:
        # Fallback when Phase1RegimeABindings did not record per-row derivations.
        for cid in sorted(payload.clause_node_map.keys()):
            selected_node_ids.update(payload.clause_node_map[cid])
        for cid in sorted(payload.clause_edge_map.keys()):
            selected_edge_ids.update(payload.clause_edge_map[cid])
        for gw in norm_gws:
            selected_node_ids.update(gw.sampled_member_element_ids)
        for oc in norm_opts:
            selected_node_ids.update(oc.winner_element_ids)
        for ac in norm_abs:
            selected_node_ids.add(ac.subject_element_id)

    # Always include certificate anchor subjects & edge endpoints in selected_node_ids.
    for ac in norm_abs:
        if ac.subject_element_id in nodes_by_eid:
            selected_node_ids.add(ac.subject_element_id)
    valid_selected_edges: list[WitnessEdge] = []
    for eid in sorted(selected_edge_ids, key=_edge_sort_key):
        edge = edges_by_eid.get(eid)
        if edge is not None and edge.src in nodes_by_eid and edge.tgt in nodes_by_eid:
            valid_selected_edges.append(edge)
            selected_node_ids.add(edge.src)
            selected_node_ids.add(edge.tgt)

    # 3. Apply slim property projection pi_{S(Phi)}.
    all_referenced_props: set[str] = {
        p for props in payload.clause_prop_map.values() for p in props
    }
    allowed_node_props = identity_props | all_referenced_props

    projected_nodes: list[WitnessNode] = []
    for nid in sorted(
        (n for n in selected_node_ids if n in nodes_by_eid),
        key=_node_sort_key,
    ):
        orig = nodes_by_eid[nid]
        slim_props = {
            k: orig.projected_props[k]
            for k in sorted(orig.projected_props.keys())
            if k in allowed_node_props
        }
        projected_nodes.append(orig.model_copy(update={"projected_props": slim_props}))

    projected_edges: list[WitnessEdge] = []
    for edge in valid_selected_edges:
        slim_eprops = {
            k: edge.projected_props[k]
            for k in sorted(edge.projected_props.keys())
            if k in all_referenced_props
        }
        projected_edges.append(edge.model_copy(update={"projected_props": slim_eprops}))

    witness_truncated = any(gw.truncated for gw in norm_gws)
    group_cardinality = (
        max(gw.exact_cardinality for gw in norm_gws) if norm_gws else None
    )

    witness_subgraph = WitnessSubgraph(
        nodes=tuple(projected_nodes),
        edges=tuple(projected_edges),
        witness_truncated=witness_truncated,
        group_cardinality=group_cardinality,
    )

    # 4. Construct PositiveBindings covering selected nodes/edges/referenced props.
    positive_bindings: list[PositiveBinding] = []
    pos_clauses = [
        c
        for c in clause_plan.clauses
        if c.mode == ClauseMode.HARD
        and c.type
        in (
            ClauseType.ANCHOR_ENTITY,
            ClauseType.STRUCTURAL_REL,
            ClauseType.ATTRIBUTE_PREDICATE,
        )
    ]
    witness_nids = tuple(n.element_id for n in projected_nodes)
    witness_eids = tuple(e.edge_id for e in projected_edges)

    if pos_clauses and (witness_nids or witness_eids):
        for clause in pos_clauses:
            c_nids = tuple(
                n
                for n in sorted(
                    payload.clause_node_map.get(clause.clause_id, witness_nids),
                    key=_node_sort_key,
                )
                if n in selected_node_ids and n in nodes_by_eid
            ) or witness_nids
            c_eids = tuple(
                e
                for e in sorted(
                    payload.clause_edge_map.get(clause.clause_id, witness_eids),
                    key=_edge_sort_key,
                )
                if e in {pe.edge_id for pe in projected_edges}
            ) or witness_eids
            # Include referenced props that actually exist on the bound nodes/edges.
            present_props = {
                k for n in projected_nodes for k in n.projected_props
            } | {k for e in projected_edges for k in e.projected_props}
            c_props = tuple(
                sorted(
                    p
                    for p in payload.clause_prop_map.get(
                        clause.clause_id, tuple(all_referenced_props)
                    )
                    if p in present_props
                )
            )
            positive_bindings.append(
                PositiveBinding(
                    clause_id=clause.clause_id,
                    node_element_ids=c_nids,
                    edge_ids=c_eids,
                    referenced_props=c_props,
                )
            )
    elif witness_nids or witness_eids:
        present_props = {
            k for n in projected_nodes for k in n.projected_props
        } | {k for e in projected_edges for k in e.projected_props}
        positive_bindings.append(
            PositiveBinding(
                clause_id=clause_plan.clauses[0].clause_id,
                node_element_ids=witness_nids,
                edge_ids=witness_eids,
                referenced_props=tuple(sorted(all_referenced_props & present_props)),
            )
        )

    agg_result: AggregateResult | None = None
    if payload.exact_rows or payload.columns or norm_gws or norm_opts:
        agg_result = AggregateResult(
            columns=payload.columns,
            rows=payload.exact_rows,
            group_witnesses=tuple(norm_gws),
            optimality_certificates=tuple(norm_opts),
        )

    clause_proofs = ClauseProofs(
        positive_bindings=tuple(positive_bindings),
        absence_certificates=tuple(norm_abs),
        aggregate_results=agg_result,
    )

    # 5. Run class-specific deterministic minimality audit.
    trace_node_count = max(
        len(set(payload.trace_node_ids) | set(nodes_by_eid.keys())),
        len(projected_nodes),
    )
    trace_edge_count = max(
        len(set(payload.trace_edge_ids) | set(edges_by_eid.keys())),
        len(projected_edges),
    )
    audit_report = audit_witness_minimality(
        witness_subgraph=witness_subgraph,
        clause_plan=clause_plan,
        clause_proofs=clause_proofs,
        trace_nodes=trace_node_count,
        trace_edges=trace_edge_count,
        max_witness_nodes=eff_max_nodes,
        identity_props=identity_props,
        allow_multiple_derivations=(not payload.uses_distinct or bool(norm_gws)),
        row_derivation_edge_sets=row_derivation_edge_sets(payload),
    )

    eff_status = completion_status
    if eff_status is None:
        eff_status = (
            CompletionStatus.VERIFIED_COMPLETE
            if (payload.exact_rows or norm_abs or projected_nodes)
            else CompletionStatus.EMPTY_VERIFIED
        )

    final_proofs = clause_proofs
    if (
        eff_status == CompletionStatus.PARTIAL_BUDGET_EXHAUSTED
        and not final_proofs.unverified_clauses
    ):
        unverified = tuple(
            c.clause_id for c in clause_plan.clauses if c.status != ClauseStatus.GROUNDED
        ) or (clause_plan.clauses[0].clause_id,)
        final_proofs = final_proofs.model_copy(update={"unverified_clauses": unverified})

    return WitnessArtifact(
        trace_id=trace_id,
        db_snapshot_id=db_snapshot_id,
        output_mode=OutputMode.EXACT_TABLE,
        regime=Regime.REGIME_A,
        completion_status=eff_status,
        compiled_psjs_cypher=payload.compiled_psjs_cypher or None,
        psjs_fallback_mode=payload.psjs_fallback_mode,
        witness_subgraph=witness_subgraph,
        clause_proofs=final_proofs,
        ranked_candidates=(),
        minimality_audit=audit_report.to_contract_audit(),
    )
