"""Reading back the derivation of every row with the executed query (paper spec 4.1, 4.2)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import build_all_micro_fixtures
from witness_rag.compiler.ast_compiler import (
    AbsenceConstraintSpec,
    AggregatePlanSpec,
    AstCypherCompiler,
    CompareSpec,
    CompiledQuery,
    PropertyFilter,
    TraversalHopSpec,
)
from witness_rag.compiler.sandbox import SandboxViolationError
from witness_rag.contracts.clauses import OutputMode
from witness_rag.contracts.proof import AnswerProof, EvidenceLevel
from witness_rag.contracts.witness import (
    AggregateResult,
    ClauseProofs,
    CompletionStatus,
    MinimalityAudit,
    Regime,
    WitnessArtifact,
)
from witness_rag.witness import answer_proof
from witness_rag.witness.answer_proof import build_answer_proof
from witness_rag.witness.checker import check_proof, restated_cypher
from witness_rag.witness.evidence_level import with_evidence_level

FIXTURES = build_all_micro_fixtures(hub_degree=60)


def client_of(name: str) -> InMemoryMicroGraphClient:
    fx = FIXTURES[name]
    return InMemoryMicroGraphClient(fx.graph, fx.manifest)


def hop(src: str, rel: str, dst: str, rel_type: str, label: str, **kw: Any) -> TraversalHopSpec:
    return TraversalHopSpec(src_var=src, rel_var=rel, dst_var=dst, rel_type=rel_type,
                            dst_label=label, **kw)


def name_is(value: str) -> tuple[PropertyFilter, ...]:
    return (PropertyFilter(prop="name", value=value),)


def prove(client: InMemoryMicroGraphClient, spec: AggregatePlanSpec, **kw: Any
          ) -> tuple[AnswerProof, CompiledQuery]:
    compiled = client.compiler.compile_aggregate_project(spec)
    rows = client.execute_compiled(compiled).rows
    proof = build_answer_proof(client, compiled, rows, **kw)
    assert proof is not None
    return proof, compiled


def level(proof: AnswerProof | None, answer: Any = None) -> EvidenceLevel | None:
    """Evidence level of an artifact that answers with `answer` (default: the query's rows)."""
    rows = answer if answer is not None else (proof.rows if proof is not None else ())
    return with_evidence_level(WitnessArtifact(
        trace_id="t", db_snapshot_id="s", output_mode=OutputMode.EXACT_TABLE,
        regime=Regime.REGIME_A, completion_status=CompletionStatus.VERIFIED_COMPLETE,
        clause_proofs=ClauseProofs(aggregate_results=AggregateResult(rows=rows)),
        minimality_audit=MinimalityAudit(passed=True, trace_nodes=0, witness_nodes=0,
                                         compression_ratio=0.0),
        answer_proof=proof)).evidence_level


DIAMOND = AggregatePlanSpec(
    root_var="p", root_label="Person", root_filters=name_is("Alice"), target_var="t",
    hops=(hop("p", "r", "b", "LEADS", "Project"), hop("b", "w", "t", "WON", "Award")),
    return_fields=("t.name",),
)


def test_one_smallest_derivation_per_row() -> None:
    proof, _ = prove(client_of("diamond_symmetric"), DIAMOND)
    report = check_proof(proof)
    assert report.ok and proof.minimal and report.obligations == ()
    # Two paths lead to the award; exactly one is kept, with only the properties the query reads.
    assert len(proof.edges) == 2 and len(proof.nodes) == 3
    assert {tuple(n.projected_props) for n in proof.nodes} == {("name",), ()}


def test_edges_keep_the_direction_of_the_graph() -> None:
    client = client_of("diamond_symmetric")
    spec = AggregatePlanSpec(
        root_var="t", root_label="Award", root_filters=name_is("TargetPrize"), target_var="b",
        hops=(hop("t", "w", "b", "WON", "Project"),), return_fields=("b.name",))
    proof, _ = prove(client, spec)
    assert check_proof(proof).ok and len(proof.edges) == 2
    prize = client.element_id_for("t1")
    assert {e.tgt for e in proof.edges} == {prize}


def test_a_match_any_row_keeps_one_true_alternative() -> None:
    spec = AggregatePlanSpec(
        root_var="p", root_label="Person", match_any=True, target_var="p",
        hops=(hop("p", "r1", "m", "DIRECTED", "Movie"),
              hop("p", "r2", "a", "WON", "Award", dst_filters=name_is("NoiseAward"))),
        return_fields=("p.name",))
    proof, _ = prove(client_of("diamond_symmetric"), spec)
    assert {r["p_name"] for r in proof.rows} == {"Alice", "NoiseTwo"}
    assert check_proof(proof).ok
    assert sorted(d.branch[0] for d in proof.derivations if d.branch) == [0, 1]


@pytest.mark.parametrize(("fn", "prop"), [("COUNT", None), ("AVG", "citations"),
                                          ("SUM", "citations"), ("MIN", "citations"),
                                          ("MAX", "citations")])
def test_aggregates_over_groups(fn: Any, prop: str | None) -> None:
    spec = AggregatePlanSpec(
        root_var="v", root_label="Venue", target_var="v", group_by=("v.name",),
        hops=(hop("v", "r", "p", "PUBLISHED_IN", "Paper"),), agg_fn=fn, agg_var="p",
        agg_prop=prop, agg_alias="x")
    proof, _ = prove(client_of("large_aggregation"), spec)
    report = check_proof(proof)
    assert report.ok, report.errors
    by_name = {proof.rows[m.row]["v_name"]: m for m in proof.members}
    assert by_name["TopConf"].total == 70
    if fn in ("MIN", "MAX"):
        assert {m.recorded for m in proof.members} == {1} and report.truncated_rows == ()
    else:
        assert by_name["TopConf"].recorded == 50 and len(report.truncated_rows) == 1


def test_a_zero_count_is_kept_with_its_group() -> None:
    client = client_of("diamond_symmetric")
    spec = AggregatePlanSpec(
        root_var="p", root_label="Person", target_var="p", group_by=("p.name",),
        hops=(hop("p", "r1", "b", "LEADS", "Project"), hop("p", "r2", "m", "DIRECTED", "Movie")),
        agg_fn="COUNT", agg_var="m", agg_alias="n")
    proof, _ = prove(client, spec)
    assert {(r["p_name"], r["n"]) for r in proof.rows} == {("Alice", 1), ("NoiseOne", 0)}
    report = check_proof(proof)
    assert report.ok and "EMPTY_OPTIONAL" in report.obligations


def test_a_plain_count_counts_matches() -> None:
    """Without DISTINCT both paths to the award count, so both are members."""
    spec = DIAMOND.model_copy(update={"return_fields": (), "agg_fn": "COUNT", "agg_var": "t",
                                      "agg_alias": "n", "distinct_entity": False})
    proof, _ = prove(client_of("diamond_symmetric"), spec)
    assert proof.rows == ({"n": 2},) and len(proof.derivations) == 2 and check_proof(proof).ok


def test_the_smallest_match_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """Of two matches of one row, the one that reuses an edge has the smaller witness."""
    client = client_of("diamond_symmetric")
    compiled = client.compiler.compile_aggregate_project(DIAMOND)
    small, large = ["p", "r", "b", "r", "p"], ["p", "r", "b", "w", "t"]
    for order in ([small, large], [large, small]):
        def answer(cypher: str, *a: Any, order: Any = order, **kw: Any) -> Any:
            rows = [{"t_name": "X", "__d": d} for d in order] if "__d" in cypher else []
            return SimpleNamespace(rows=rows)

        monkeypatch.setattr(client, "execute_read_safe", answer)
        monkeypatch.setattr(client, "hydrate_nodes_by_element_ids",
                            lambda *a, **kw: SimpleNamespace(rows=[]))
        proof = build_answer_proof(client, compiled, [{"t_name": "X"}])
        assert proof is not None and list(proof.derivations[0].bindings.values()) == small


def test_a_stopped_aggregate_is_a_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    client = client_of("large_aggregation")
    spec = AggregatePlanSpec(root_var="p", root_label="Paper", target_var="p", agg_fn="COUNT",
                             agg_var="p", agg_alias="n")
    compiled = client.compiler.compile_aggregate_project(spec)

    def stop(*args: Any, **kw: Any) -> Any:
        raise SandboxViolationError(layer="RUNTIME_LIMIT", code="TIMEOUT", message="too slow",
                                    repair_hint="")

    monkeypatch.setattr(client, "execute_read_safe", stop)
    proof = build_answer_proof(client, compiled, [{"n": 120}])
    assert proof is not None and any("TIMEOUT" in g for g in proof.gaps)
    assert level(proof) == EvidenceLevel.NONE


def test_negation_is_left_to_a_certificate() -> None:
    spec = AggregatePlanSpec(
        root_var="p", root_label="Person", target_var="p", return_fields=("p.name",),
        absence_constraints=(AbsenceConstraintSpec(src_var="p", forbidden_rel="LEADS"),))
    proof, _ = prove(client_of("diamond_symmetric"), spec)
    report = check_proof(proof)
    assert [r["p_name"] for r in proof.rows] == ["NoiseTwo"]
    assert report.ok and report.obligations == ("ABSENCE",)


def test_comparison_of_two_nodes() -> None:
    spec = AggregatePlanSpec(root_label="Movie", compare=CompareSpec(
        names=("Starlight", "Echoes"), prop="year", op="DIFFERENCE"))
    proof, _ = prove(client_of("diamond_symmetric"), spec)
    assert proof.rows == ({"answer": 2},) and len(proof.nodes) == 2
    assert check_proof(proof).ok


def test_a_stopped_query_is_a_gap_and_not_a_silent_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    client = client_of("diamond_symmetric")
    compiled = client.compiler.compile_aggregate_project(DIAMOND)
    rows = client.execute_compiled(compiled).rows

    def stop(*args: Any, **kw: Any) -> Any:
        raise SandboxViolationError(layer="RUNTIME_LIMIT", code="TIMEOUT", message="too slow",
                                    repair_hint="")

    monkeypatch.setattr(client, "execute_read_safe", stop)
    proof = build_answer_proof(client, compiled, rows)
    assert proof is not None and proof.gaps and not proof.derivations
    report = check_proof(proof)
    assert not report.ok and level(proof) == EvidenceLevel.NONE


def test_evidence_level_follows_the_checker() -> None:
    proof, _ = prove(client_of("diamond_symmetric"), DIAMOND)
    assert level(proof) == EvidenceLevel.PROVEN
    assert level(None) == EvidenceLevel.NONE
    assert level(proof, ({"t_name": "Other"},)) == EvidenceLevel.PARTIAL
    two = proof.model_copy(update={"rows": (*proof.rows, {"t_name": "X"}), "gaps": ("cap",)})
    assert level(two) == EvidenceLevel.PARTIAL


def test_an_empty_result_has_its_own_level() -> None:
    spec = DIAMOND.model_copy(update={"root_filters": name_is("Nobody")})
    proof, _ = prove(client_of("diamond_symmetric"), spec)
    assert proof.rows == () and level(proof) == EvidenceLevel.EMPTY


@pytest.mark.parametrize(("limit", "cut", "expected"), [
    (1, True, EvidenceLevel.PARTIAL), (2, False, EvidenceLevel.PROVEN),
    (9, None, EvidenceLevel.PROVEN)])
def test_an_unsorted_limit_is_tried_with_one_row_more(
    limit: int, cut: bool | None, expected: EvidenceLevel,
) -> None:
    everyone = AggregatePlanSpec(root_var="p", root_label="Person", target_var="p",
                                 return_fields=("p.name",))
    client = client_of("diamond_symmetric")
    people = len(prove(client, everyone)[0].rows)
    assert people >= 2
    # `limit` 2 stands for exactly as many rows as there are.
    spec = everyone.model_copy(update={"limit": people if limit == 2 else limit})
    if limit == 9:
        assert people < 9
    proof, _ = prove(client, spec)
    assert proof.limit_cut is cut and level(proof) == expected
    top = spec.model_copy(update={"sort_by": "p.name", "sort_dir": "ASC"})
    assert prove(client, top)[0].limit_cut is None


def test_proof_survives_json() -> None:
    proof, _ = prove(client_of("diamond_symmetric"), DIAMOND)
    again = AnswerProof.model_validate_json(proof.model_dump_json())
    assert again == proof and check_proof(again).ok


def test_or_null_repairs_are_recorded() -> None:
    """`or_null` is hidden from plan dumps, so the resolved query must carry it."""
    client = client_of("diamond_symmetric")
    flt = PropertyFilter(prop="year", op=">=", value=2023, or_null=True)
    spec = AggregatePlanSpec(root_var="m", root_label="Movie", target_var="m",
                             root_filters=(flt,), return_fields=("m.name",))
    compiled = client.compiler.compile_aggregate_project(spec)
    assert compiled.query is not None and next(compiled.query.predicates()).or_null


def test_the_restated_query_has_the_parts_of_the_executed_one() -> None:
    fx = FIXTURES["diamond_symmetric"]
    compiler = AstCypherCompiler(client_of("diamond_symmetric").registry)
    assert fx.manifest is not None
    spec = DIAMOND.model_copy(update={"sort_by": "t.name", "sort_dir": "ASC", "limit": 3})
    query = compiler.compile_aggregate_project(spec).query
    assert query is not None
    cypher, params = restated_cypher(query)
    assert cypher == (
        "MATCH (`p`:`Person`) WHERE `p`.`name` = $c0 MATCH (`p`)-[`r`:`LEADS`]->(`b`:`Project`), "
        "(`b`)-[`w`:`WON`]->(`t`:`Award`) RETURN DISTINCT `t`.`name` AS `t_name` "
        "ORDER BY `t`.`name` ASC LIMIT $c1")
    assert params == {"c0": "Alice", "c1": 3}


def test_all_witness_queries_of_an_answer_share_one_time_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, clock, limits = client_of("diamond_symmetric"), [0.0], []
    compiled = client.compiler.compile_aggregate_project(DIAMOND)
    rows = client.execute_compiled(compiled).rows
    run = client.execute_read_safe

    def slow(*args: Any, **kwargs: Any) -> Any:
        limits.append(kwargs["timeout_s"])
        clock[0] += 3.0
        return run(*args, **kwargs)

    monkeypatch.setattr(answer_proof.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(client, "execute_read_safe", slow)
    reader = answer_proof._ProofReader(client, compiled, rows, max_members=50, max_matches=5000)
    assert reader._run(compiled.cypher, {}) and reader._run(compiled.cypher, {})
    assert limits == [5.0, 2.0]
    assert reader._run(compiled.cypher, {}) is None and len(limits) == 2
    assert reader.gaps == ["witness query stopped: TIME_LIMIT"]
