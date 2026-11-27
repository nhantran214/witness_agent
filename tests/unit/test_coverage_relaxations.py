"""Regime A coverage must judge clauses against what the question can constrain.

iter12: 12 of 19 budget-exhausted CypherBench queries had a correct table rejected because
the 14B planner typed output columns as ATTRIBUTE_PREDICATE ("The attack must have a name
and a date") or pinned an answer node to an anchor clause during exploration.
"""

from __future__ import annotations

from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture
from witness_rag.compiler.ast_compiler import (
    AggregatePlanSpec,
    AstCypherCompiler,
    PropertyFilter,
    TraversalHopSpec,
)
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseStatus,
    ClauseType,
    EntityRef,
)
from witness_rag.contracts.cues import has_attribute_literal_cue
from witness_rag.contracts.trace import OperatorName, OutputMode, QueryRequest
from witness_rag.memory.workspace import Workspace
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.executor import WitnessSubmissionPayload
from witness_rag.witness.verifier import ClauseVerifier, VerificationFeedback


def _verify(
    question: str, clauses: tuple[Clause, ...], bound: tuple[str, ...] | None = None
) -> VerificationFeedback:
    bound_ids = tuple(c.clause_id for c in clauses) if bound is None else bound
    fx = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
    registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
    compiler = AstCypherCompiler(registry)
    verifier = ClauseVerifier(registry, client=client, max_rejections=2)
    compiled = compiler.compile_aggregate_project(
        AggregatePlanSpec(
            root_var="p", root_label="Person",
            root_filters=(PropertyFilter(prop="name", op="=", value="Alice"),),
            hops=(TraversalHopSpec(src_var="p", rel_var="r", dst_var="j", rel_type="LEADS",
                                   dst_label="Project", direction="OUT"),),
            target_var="j", return_fields=("j.name", "j.status"),
            bound_clause_ids=bound_ids,
        )
    )
    rows = ({"j_name": "BridgeAlpha", "j_status": "Active"},)
    ws = Workspace(db_snapshot_id=fx.manifest.db_snapshot_id)
    ws, h_tbl = ws.allocate_table(
        operator=OperatorName.AGGREGATE_PROJECT, columns=("j_name", "j_status"), rows=rows,
        bound_clause_ids=bound_ids,
    )
    req = QueryRequest(query_id="q", query=question, output_mode=OutputMode.EXACT_TABLE)
    return verifier.verify(
        request=req, clause_plan=ClausePlan(clauses=clauses), workspace=ws,
        submission=WitnessSubmissionPayload(target_handle=h_tbl), compiled_query=compiled,
        phase1_rows=rows,
    )


def _clause(cid: str, ctype: ClauseType, desc: str, **kw: object) -> Clause:
    kw.setdefault("status", ClauseStatus.GROUNDED)
    return Clause(clause_id=cid, type=ctype, mode=ClauseMode.HARD, target_role="project",
                  description=desc, **kw)  # type: ignore[arg-type]


_ANCHOR = _clause("c1", ClauseType.ANCHOR_ENTITY, "Person named Alice",
                  pinned_entities=(EntityRef(label="Person", domain_id="a1",
                                             canonical_name="Alice"),))
_LEADS = _clause("c2", ClauseType.STRUCTURAL_REL, "Projects led by Alice")


def test_attribute_cue_detects_literals_comparisons_and_negation() -> None:
    assert has_attribute_literal_cue("attacks with at least 10 deaths")
    assert has_attribute_literal_cue("attacks on June 26, 2015")
    assert has_attribute_literal_cue("terrorists who are not citizens of Cuba")
    assert has_attribute_literal_cue("attacks before the Bologna massacre")
    assert not has_attribute_literal_cue(
        "What are the names and dates of terrorist attacks that took place in Norway?"
    )
    assert not has_attribute_literal_cue(
        "Provide the names of attacks that used a bomb, along with the number of injuries."
    )


def test_output_only_attribute_clause_does_not_block_a_question_without_a_literal() -> None:
    output_clause = _clause("c3", ClauseType.ATTRIBUTE_PREDICATE,
                            "The project must have a name and a status.")
    fb = _verify("What are the names and statuses of the projects Alice leads?",
                 (_ANCHOR, _LEADS, output_clause))
    assert fb.reason_code not in {"CLAUSE_TO_AST_COVERAGE_FAILED", "MISSING_HARD_CLAUSES"}, (
        fb.reason_code, fb.message
    )


def test_attribute_clause_with_a_question_literal_still_needs_a_filter() -> None:
    real_filter = _clause("c3", ClauseType.ATTRIBUTE_PREDICATE,
                          "The project must have status other than Archived.")
    fb = _verify("Which projects led by Alice are not archived?",
                 (_ANCHOR, _LEADS, real_filter))
    assert fb.accepted is False
    assert fb.reason_code == "CLAUSE_TO_AST_COVERAGE_FAILED"
    assert "c3" in fb.missing_hard_clause_ids


def test_pin_on_an_entity_the_question_does_not_name_is_not_required() -> None:
    """Live: TYPED_EXPAND from the target pinned the answer attack to anchor clause c1."""
    answer_pinned = _clause(
        "c1", ClauseType.ANCHOR_ENTITY, "Person named Alice",
        pinned_entities=(EntityRef(label="Person", domain_id="a1", canonical_name="Alice"),
                         EntityRef(label="Project", domain_id="b1",
                                   canonical_name="BridgeAlpha")),
    )
    fb = _verify("Which projects does Alice lead?", (answer_pinned, _LEADS))
    assert fb.reason_code != "CLAUSE_TO_AST_COVERAGE_FAILED", fb.message


def test_pin_on_an_entity_the_question_names_is_still_required() -> None:
    named_pin = _clause(
        "c1", ClauseType.ANCHOR_ENTITY, "Award named TargetPrize",
        pinned_entities=(EntityRef(label="Award", domain_id="t1",
                                   canonical_name="TargetPrize"),),
    )
    fb = _verify("Which projects led by Alice won the TargetPrize?", (named_pin, _LEADS))
    assert fb.reason_code == "CLAUSE_TO_AST_COVERAGE_FAILED"
    assert "c1" in fb.missing_hard_clause_ids


def test_unbound_output_only_attribute_clause_is_not_missing_evidence() -> None:
    """Live (pool path): 'The terrorist attack must have a name and a date.' never binds."""
    output_clause = _clause("c3", ClauseType.ATTRIBUTE_PREDICATE,
                            "The project must have a name and a status.",
                            status=ClauseStatus.PENDING)
    fb = _verify("What are the names and statuses of the projects Alice leads?",
                 (_ANCHOR, _LEADS, output_clause), bound=("c1", "c2"))
    assert fb.reason_code != "MISSING_HARD_CLAUSES", fb.message


def test_unbound_attribute_clause_with_a_literal_is_still_missing() -> None:
    real_filter = _clause("c3", ClauseType.ATTRIBUTE_PREDICATE, "Projects started after 2020",
                          status=ClauseStatus.PENDING)
    fb = _verify("Which projects led by Alice started after 2020?",
                 (_ANCHOR, _LEADS, real_filter), bound=("c1", "c2"))
    assert fb.reason_code == "MISSING_HARD_CLAUSES"


def test_compile_first_value_filter_survives_lineage_merge() -> None:
    """Live (iter13): 'attacks in the USA with at least 10 deaths' had its `>= 10` filter, yet
    the SUBMIT-time lineage merge of compiled queries dropped `has_value_filter`."""
    import json as _json

    from tests.unit.test_agent_orchestrator import (
        _COMPILE_FIRST_SCRIPT,
        _compile_first_orchestrator,
    )
    script = _json.loads(_json.dumps(_COMPILE_FIRST_SCRIPT))
    fn = script[0]["tool_calls"][0]["function"]
    args = _json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
    args["hops"][0]["rel_type"] = "ACTED_IN"
    args["hops"][0]["dst_label"] = "Movie"
    args["hops"][0]["dst_filters"] = [{"prop": "year", "op": ">", "value": 2023}]
    args["clause_ids"] = ["c1", "c2", "c3"]
    fn["arguments"] = _json.dumps(args)
    script[1]["tool_calls"][0]["function"]["arguments"] = _json.dumps(
        {"target_handle": "s_1", "claimed_clause_ids": ["c1", "c2", "c3"]}
    )
    orch, _ = _compile_first_orchestrator(script)
    plan = ClausePlan(clauses=(
        _ANCHOR,
        _clause("c2", ClauseType.STRUCTURAL_REL, "Movies Alice acted in"),
        _clause("c3", ClauseType.ATTRIBUTE_PREDICATE, "Movies released after 2023"),
    ))
    req = QueryRequest(query_id="q", query="Which movies released after 2023 did Alice act in?",
                       output_mode=OutputMode.EXACT_TABLE)
    res = orch.run(req, clause_plan=plan)
    # Person-Movie is a multi-relationship pair, so the designed spot-check comes next.
    assert not any("CLAUSE_TO_AST_COVERAGE_FAILED" in d for d in res.trace.error_diagnostics), (
        res.trace.error_diagnostics
    )
    assert "SPOT_CHECK_REQUIRED" in res.trace.error_diagnostics[0]
