"""Clause cover of a ranked answer: a path from it to a node each HARD clause names.

Runs after the ranking is final, so it cannot change it. Paths come from the edges the agent saw;
a clause that was credited without one gets a read along the relation types the agent used, and
if that finds nothing the clause is recorded as MISSING. The answer being the named node itself
is not evidence. What a path cannot show (absence, order) and names that fit several nodes are
recorded too, so that the evidence level can take them into account.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping

from witness_rag.compiler.sandbox import SandboxViolationError
from witness_rag.contracts.clauses import Clause, ClauseMode, ClausePlan, ClauseType
from witness_rag.contracts.graph_elements import WitnessEdge
from witness_rag.contracts.proof import AnswerCover, ClauseSupport
from witness_rag.contracts.trace import Phase1RegimeBPool
from witness_rag.contracts.witness import RankedCandidate
from witness_rag.neo4j.schema_registry import escape_cypher_identifier
from witness_rag.operators.executor import GraphQueryClient
from witness_rag.witness.answer_proof import QUERY_TIMEOUT_S, read_edges, read_nodes
from witness_rag.witness.question_match import names

MAX_TRACE_HOPS = 3  # as the closure (`regime_b.close_regime_b_offline_with_audit`)
_NOT_POSITIVE = (ClauseType.NEGATION_ABSENCE, ClauseType.AGGREGATION_ORDER)


def _shortest_path(edges: Iterable[WitnessEdge], start: str, goals: frozenset[str]
                   ) -> tuple[str, tuple[str, ...]] | None:
    """(goal, edge ids) of a shortest path; ties by edge id."""
    near: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for e in edges:
        near[e.src].append((e.edge_id, e.tgt))
        near[e.tgt].append((e.edge_id, e.src))
    queue: deque[tuple[str, tuple[str, ...]]] = deque([(start, ())])
    seen = {start}
    while queue:
        at, path = queue.popleft()
        if len(path) == MAX_TRACE_HOPS:
            continue
        for eid, other in sorted(near[at]):
            if other in seen:
                continue
            if other in goals:
                return other, (*path, eid)
            seen.add(other)
            queue.append((other, (*path, eid)))
    return None


def _read_path(client: GraphQueryClient, answer: str, goals: frozenset[str],
               rel_types: Iterable[str]) -> tuple[str, tuple[str, ...]] | None:
    """A path of one or two edges of `rel_types` from the answer to a goal, from the graph."""
    rel = ":" + "|".join(escape_cypher_identifier(t) for t in sorted(rel_types))
    ends = ("UNWIND $goals AS gid MATCH (g) WHERE elementId(g) = gid "
            "MATCH (a) WHERE elementId(a) = $answer ")
    for pattern, ids in (
        (f"(a)-[r1{rel}]-(g)", "[elementId(r1)]"),
        (f"(a)-[r1{rel}]-(m)-[r2{rel}]-(g)", "[elementId(r1), elementId(r2)]"),
    ):
        middle = " WHERE m <> a AND m <> g" if "(m)" in pattern else ""
        rows = client.execute_read_safe(
            f"{ends}MATCH {pattern}{middle} RETURN gid, {ids} AS path ORDER BY gid, path LIMIT 1",
            {"goals": sorted(goals), "answer": answer}, timeout_s=QUERY_TIMEOUT_S, retry=False,
        ).rows
        if rows:
            return str(rows[0]["gid"]), tuple(rows[0]["path"])
    return None


def _anchors(clause: Clause, named: Mapping[str, tuple[str, ...]]) -> frozenset[str]:
    pinned = {ref.element_id for ref in clause.pinned_entities if ref.element_id}
    return frozenset(named.get(clause.clause_id, ())) | pinned


def build_answer_cover(
    top: RankedCandidate,
    plan: ClausePlan,
    pool: Phase1RegimeBPool,
    client: GraphQueryClient | None,
    question: str | None = None,
) -> AnswerCover:
    """The cover of `top`; `client=None` uses only the edges of the trace."""
    rel_types = {e.rel_type for e in pool.pool_edges}
    clauses: list[ClauseSupport] = []
    for clause in plan.clauses:
        if clause.mode != ClauseMode.HARD:
            continue
        cid, anchors = clause.clause_id, _anchors(clause, pool.anchor_clause_nodes)
        if clause.type in _NOT_POSITIVE:
            clauses.append(ClauseSupport(clause_id=cid, status="UNCHECKED"))
            continue
        known = {"clause_id": cid, "candidates": len(anchors),
                 "names_entity": clause.type == ClauseType.ANCHOR_ENTITY}
        goals = anchors - {top.element_id}
        if not goals:
            clauses.append(ClauseSupport.model_validate(
                {**known, "status": "SELF" if anchors else "UNANCHORED"}))
            continue
        found, source = _shortest_path(pool.pool_edges, top.element_id, goals), "TRACE"
        if (
            found is None and client is not None and rel_types
            and top.clause_satisfaction_mask.get(cid)
        ):
            source = "READ"
            try:
                found = _read_path(client, top.element_id, goals, rel_types)
            except SandboxViolationError:  # too slow: the clause stays without evidence
                found = None
        clauses.append(ClauseSupport.model_validate(
            {**known, "status": "MISSING"} if found is None else
            {**known, "status": "PATH", "anchor": found[0], "path": found[1], "source": source}
        ))
    wanted = {eid for c in clauses for eid in c.path}
    if client is not None:
        edges = read_edges(client, {eid: set() for eid in wanted})
        ids = {top.element_id, *(i for e in edges for i in (e.src, e.tgt))}
        nodes = read_nodes(client, {i: {"name"} for i in ids})
    else:
        edges = tuple(sorted((e for e in pool.pool_edges if e.edge_id in wanted),
                             key=lambda e: e.edge_id))
        ids = {top.element_id, *(i for e in edges for i in (e.src, e.tgt))}
        nodes = tuple(sorted((n for n in pool.pool_nodes if n.element_id in ids),
                             key=lambda n: n.element_id))
    if question is not None:
        name_of = {n.element_id: n.projected_props.get("name") for n in nodes}
        clauses = [
            c if c.anchor is None else c.model_copy(
                update={"in_question": names(question, name_of.get(c.anchor))})
            for c in clauses
        ]
    return AnswerCover(answer=top.element_id, nodes=nodes, edges=edges, clauses=tuple(clauses))
