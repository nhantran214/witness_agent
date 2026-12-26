"""Round 4 flags (docs/round4_notes.md): ast_repair_v2, superlative_one (default since 2026-12-20),
schema_path_hints and shape_checks_v2 (off).

The AST cases mirror AGGREGATE_PROJECT errors in the CypherBench dev runs (art, soccer,
terrorist_attack) that the model did not recover from.
"""

from __future__ import annotations

from typing import Any

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import _make_diamond_components, _make_two_clause_plan
from witness_rag.agent.orchestrator import AgentBudgetConfig
from witness_rag.compiler.ast_compiler import AggregatePlanSpec, CompiledQuery, TraversalHopSpec
from witness_rag.contracts.clauses import OperatorName, OutputMode
from witness_rag.memory.workspace import Workspace
from witness_rag.operators.ast_repair import (
    aggregate_sort_refs,
    dedupe_return_fields,
    is_superlative_one_question,
    superlative_one,
)
from witness_rag.runtime.experiment import PhaseAConfig
from witness_rag.witness.verifier import ClauseVerifier


def _run(args: dict[str, Any], *, v2: bool, question: str = "") -> Any:
    client, executor, _, snapshot_id = _make_diamond_components(output_mode=OutputMode.EXACT_TABLE)
    executor.output_mode = OutputMode.EXACT_TABLE
    executor.ast_repair_v2 = v2
    executor.question = question
    return executor.execute(
        OperatorName.AGGREGATE_PROJECT,
        args,
        Workspace(db_snapshot_id=snapshot_id),
        clause_plan=_make_two_clause_plan(),
        max_steps=10,
    )


def _hop(src: str, dst: str, rel: str, label: str, **kw: Any) -> dict[str, Any]:
    return {
        "src_var": src,
        "rel_var": f"r_{dst}",
        "dst_var": dst,
        "rel_type": rel,
        "direction": kw.pop("direction", "OUT"),
        "dst_label": label,
        **kw,
    }


def _registry() -> Any:
    client, _, _, _ = _make_diamond_components(output_mode=OutputMode.EXACT_TABLE)
    return client.registry


def test_flag_defaults() -> None:
    # ast_repair_v2, superlative_one: default since 2026-12-20; schema_path_hints stays off.
    for flag in ("ast_repair_v2", "superlative_one"):
        assert getattr(AgentBudgetConfig(), flag) is True
        assert PhaseAConfig.model_fields[flag].default is True
        assert getattr(legacy_budget(), flag) is False
    assert AgentBudgetConfig().shape_checks_v2 is False
    assert PhaseAConfig.model_fields["shape_checks_v2"].default is False
    assert AgentBudgetConfig().schema_path_hints is False
    assert PhaseAConfig.model_fields["schema_path_hints"].default is False


def test_attribute_hop_field_reads_the_attribute_not_the_source_name() -> None:
    """Live: `(club)-[country]->(c)` returning ['club.name', 'c.name'] compiled to
    `club.name AS club_name, club.name AS club_name` (Neo4j: duplicate column names)."""
    args = {
        "root_var": "p",
        "root_label": "Person",
        "hops": [_hop("p", "x", "role", "Role")],
        "target_var": "p",
        "return_fields": ["p.name", "x.name"],
    }
    old = _run(args, v2=False)
    new = _run(args, v2=True)
    assert new.ok, new.error_message
    assert new.compiled_query.cypher.count(" AS ") == 2
    assert {tuple(sorted(r)) for r in new.raw_rows} == {("p_name", "p_role")}
    assert "p.`role`" in new.compiled_query.cypher
    assert "p.`role`" not in (old.compiled_query.cypher if old.ok else "")


def test_sort_by_an_aggregate_alias_sorts_by_the_aggregate() -> None:
    """Live: sort_by 'movement_count' / 'count' -> UNKNOWN_NODE_PROPERTY."""
    args = {
        "root_var": "p",
        "root_label": "Person",
        "hops": [_hop("p", "proj", "LEADS", "Project")],
        "group_by": ["p.name"],
        "agg_fn": "COUNT",
        "agg_var": "cnt",
        "agg_prop": "proj.name",
        "target_var": "p",
        "return_fields": ["p.name", "project_count"],
        "sort_by": "project_count",
        "sort_dir": "DESC",
    }
    assert not _run(args, v2=False).ok
    res = _run(args, v2=True)
    assert res.ok, res.error_message
    assert [r["agg_value"] for r in res.raw_rows] == sorted(
        (r["agg_value"] for r in res.raw_rows), reverse=True
    )


def test_count_of_the_grouped_variable_counts_its_other_end() -> None:
    """Live: 'how many attacks employed each weapon' -> COUNT(w.name) group_by w.name."""
    args = {
        "root_var": "p",
        "root_label": "Person",
        "hops": [_hop("p", "proj", "LEADS", "Project")],
        "group_by": ["proj.name"],
        "agg_fn": "COUNT",
        "agg_var": "cnt",
        "agg_prop": "proj.name",
        "target_var": "proj",
        "return_fields": ["proj.name", "agg_value"],
    }
    assert not _run(args, v2=False).ok
    res = _run(args, v2=True, question="How many people lead each project?")
    assert res.ok, res.error_message
    counts = {r["proj_name"]: r["agg_value"] for r in res.raw_rows}
    assert counts and max(counts.values()) >= 2 and all(v >= 1 for v in counts.values())


def test_aggregate_the_question_never_asks_for_is_dropped() -> None:
    """Live: 'names and creation years of sculptures by X' planned as COUNT per sculpture."""
    args = {
        "root_var": "p",
        "root_label": "Person",
        "hops": [_hop("p", "proj", "LEADS", "Project")],
        "group_by": ["proj.name"],
        "agg_fn": "COUNT",
        "agg_var": "proj",
        "agg_prop": "name",
        "target_var": "proj",
        "return_fields": ["proj.name"],
    }
    res = _run(args, v2=True, question="Which projects are led by people?")
    assert res.ok, res.error_message
    assert "agg_value" not in res.raw_rows[0]


def test_aggregate_sort_refs_spec_level() -> None:
    reg = _registry()
    base = {
        "root_var": "p",
        "root_label": "Person",
        "target_var": "p",
        "agg_fn": "MAX",
        "agg_var": "p",
        "agg_prop": "role",
        "return_fields": ("p.name", "p.role"),
        "sort_by": "p.role",
        "sort_dir": "ASC",
    }
    spec = AggregatePlanSpec(**base)
    which, notes = aggregate_sort_refs(spec, reg, "Which person has the highest role?")
    assert which.agg_fn is None and which.limit == 1 and which.sort_dir == "DESC"
    assert which.return_fields == ("p.name",) and notes
    what, _ = aggregate_sort_refs(spec, reg, "What is the highest role of people?")
    assert what.agg_fn == "MAX" and what.sort_by is None
    alias, _ = aggregate_sort_refs(
        AggregatePlanSpec(**{**base, "sort_by": "max_role"}), reg, "What is the top role?"
    )
    assert alias.agg_fn == "MAX" and alias.sort_by is None
    untouched = AggregatePlanSpec(**{**base, "agg_fn": None, "agg_var": None, "agg_prop": None})
    assert aggregate_sort_refs(untouched, reg, "Which person?") == (untouched, ())


def test_dedupe_return_fields() -> None:
    reg = _registry()
    spec = AggregatePlanSpec(
        root_var="p",
        root_label="Person",
        target_var="p",
        return_fields=("p.name", "name", "p.role"),
    )
    out, notes = dedupe_return_fields(spec, reg)
    assert out.return_fields == ("p.name", "p.role") and notes
    assert dedupe_return_fields(out, reg) == (out, ())


def test_superlative_one_question_detection() -> None:
    for q in (
        "What is the name of the oldest club that Ciro Capuano has played for?",
        "Who is the tallest player in the stopper position?",
        "Which club, that has had a player win the X Award, was founded most recently?",
    ):
        assert is_superlative_one_question(q), q
    for q in (
        "What is the latest creation year of sculptures displayed at the X Museum?",
        "What are the names of the three oldest clubs?",
        "Which clubs were founded most recently?",
        "What is the difference in the longest lifespan between A and B?",
    ):
        assert not is_superlative_one_question(q), q


def test_superlative_one_spec_level() -> None:
    """Live: 'the name of the oldest club X played for' planned as RETURN c.name,
    MIN(c.inception_year) grouped by c.name: every club with its year (EX needs one name)."""
    reg = _registry()
    q = "Who is the person with the highest role?"
    grouped = AggregatePlanSpec(
        root_var="p",
        root_label="Person",
        target_var="p",
        agg_fn="MAX",
        agg_var="max_role",
        agg_prop="role",
        group_by=("p.name",),
        return_fields=("p.name", "max_role"),
    )
    out, notes = superlative_one(grouped, reg, q)
    assert notes and out.agg_fn is None and out.group_by == ()
    assert (out.sort_by, out.sort_dir, out.limit) == ("p.role", "DESC", 1)
    assert out.return_fields == ("p.name",)
    sorted_table = AggregatePlanSpec(
        root_var="p",
        root_label="Person",
        target_var="p",
        return_fields=("p.name", "p.role"),
        sort_by="p.role",
        sort_dir="ASC",
    )
    out, notes = superlative_one(sorted_table, reg, q)
    assert notes and out.limit == 1 and out.return_fields == ("p.name",)
    bare, _ = superlative_one(sorted_table.model_copy(update={"return_fields": ()}), reg, q)
    assert bare.return_fields == ("p.name",)
    # CB test (flight_accident): a stray UNWIND of the agg property made the rewrite
    # 'UNWIND .. RETURN DISTINCT .. ORDER BY n0.prop', which Neo4j rejects; left unchanged.
    unwound = grouped.model_copy(update={"unwind_prop": "role"})
    assert superlative_one(unwound, reg, q) == (unwound, ())
    asked, _ = superlative_one(sorted_table, reg, q + " And what is their role?")
    assert asked.return_fields == ("p.name", "p.role") and asked.limit == 1
    # Not a one-entity question, or a per-group extreme: untouched.
    assert superlative_one(grouped, reg, "What is the highest role?") == (grouped, ())
    per_group = grouped.model_copy(
        update={
            "hops": (
                TraversalHopSpec(
                    src_var="p", rel_var="r", dst_var="x", rel_type="LEADS", dst_label="Project"
                ),
            ),
            "group_by": ("x.name",),
            "return_fields": ("x.name", "max_role"),
        }
    )
    assert superlative_one(per_group, reg, q) == (per_group, ())


def test_superlative_one_executes_as_arg_max() -> None:
    args = {
        "root_var": "p",
        "root_label": "Person",
        "target_var": "p",
        "agg_fn": "MAX",
        "agg_var": "max_role",
        "agg_prop": "role",
        "group_by": ["p.name"],
        "return_fields": ["p.name", "max_role"],
    }
    client, executor, _, snapshot_id = _make_diamond_components(output_mode=OutputMode.EXACT_TABLE)
    executor.output_mode = OutputMode.EXACT_TABLE
    executor.superlative_one = True
    executor.question = "Who is the person with the highest role?"
    res = executor.execute(
        OperatorName.AGGREGATE_PROJECT,
        args,
        Workspace(db_snapshot_id=snapshot_id),
        clause_plan=_make_two_clause_plan(),
        max_steps=10,
    )
    assert res.ok, res.error_message
    assert len(res.raw_rows) == 1 and set(res.raw_rows[0]) == {"p_name"}


def _cq(
    cypher: str = "MATCH (n) RETURN n.name", *, agg: bool = False, names: tuple[str, ...] = ()
) -> CompiledQuery:
    return CompiledQuery(
        cypher=cypher,
        params={},
        compilation_mode="REGIME_A_PSJS",
        has_aggregation=agg,
        equality_bindings=tuple(("Club", "name", n) for n in names),
    )


def _shape(
    question: str, rows: list[dict[str, Any]], cq: CompiledQuery, *, v2: bool = True
) -> str | None:
    verifier = ClauseVerifier(_registry(), shape_checks_v2=v2)
    fb = verifier._answer_shape_rejection_v2("REGIME_A", question, cq, rows)
    return fb.reason_code if fb is not None else None


def test_shape_checks_v2_rejections() -> None:
    rows2 = [{"n_name": "A"}, {"n_name": "B"}]
    assert _shape("How many different countries have clubs in L?", rows2, _cq()) == (
        "COUNT_NOT_RETURNED"
    )
    assert _shape("How many clubs are there for each country?", rows2, _cq()) is None
    assert _shape("How many clubs?", [{"agg_value": 2}], _cq(agg=True)) is None
    assert (
        _shape(
            "Who died later, Ann Lee or Bob Ray?",
            [{"d": "1986-10-29"}],
            _cq(names=("Ann Lee", "Bob Ray")),
        )
        == "COMPARISON_NOT_ANSWERED"
    )
    assert (
        _shape(
            "Who died later, Ann Lee or Bob Ray?",
            [{"answer": "Bob Ray"}],
            _cq("... RETURN x AS answer", names=("Ann Lee", "Bob Ray")),
        )
        is None
    )
    assert (
        _shape(
            "Do A and B share the same year of establishment?", [{"y": 1938}], _cq(names=("A", "B"))
        )
        == "COMPARISON_NOT_ANSWERED"
    )
    assert (
        _shape(
            "Do A and B share the same year of establishment?",
            [{"answer": False}],
            _cq("... AS answer", names=("A", "B")),
        )
        is None
    )
    assert (
        _shape("Where was David H born?", [{"n0_name": "David H"}], _cq(names=("David H",)))
        == "ANSWER_REPEATS_GIVEN_ENTITY"
    )
    # The colon and mid-sentence forms of a choice question are comparisons: the answer is one
    # of the given names (cb4_shape1 rejected these as ANSWER_REPEATS_GIVEN_ENTITY).
    for question in (
        "Which had more injuries: the X bombing or the Y attack?",
        "Which sculpture, X bombing or Y attack, was created more recently?",
    ):
        assert (
            _shape(question, [{"n_name": "Y attack"}], _cq(names=("X bombing", "Y attack"))) is None
        )
    wide = [{f"c{i}": i for i in range(7)}]
    assert _shape("What are the names of players sorted by mass?", wide, _cq()) == (
        "WHOLE_NODE_TABLE"
    )
    assert _shape("Which attacks happened in France or Germany after 2000?", rows2, _cq()) is None
    off = ClauseVerifier(_registry(), shape_checks_v2=False, answer_shape_checks=True)
    assert (
        off._answer_shape_rejection(
            "REGIME_A", "How many different countries have clubs in L?", _cq(), rows2
        )
        is None
    )


def test_schema_path_hints_list_paths_from_anchor_to_answer_type() -> None:
    from tests.unit.test_round3_flags import _run_auto_b

    _, base_calls = _run_auto_b(frozenset({"Award"}))
    res, calls = _run_auto_b(frozenset({"Award"}), schema_path_hints=True)
    first_user = [m for m in calls[-1]["messages"] if m["role"] == "user"][0]["content"]
    assert "SCHEMA PATHS" in first_user
    assert "-> Award: 1 hop:" in first_user
    base_user = [m for m in base_calls[-1]["messages"] if m["role"] == "user"][0]["content"]
    assert "SCHEMA PATHS" not in base_user
    # No answer type -> no hint, prompt unchanged.
    _, none_calls = _run_auto_b(None, schema_path_hints=True)
    assert [c["messages"] for c in none_calls] == [c["messages"] for c in _run_auto_b(None)[1]]
    assert res.artifact is not None


def test_prop_filter_order_ops_tolerate_mixed_types() -> None:
    """CB test: ANCHOR_SEARCH with `number_of_injuries < '5'` on int properties raised TypeError
    and ended the run (RUNTIME_ERROR); numeric strings compare as numbers, others never match."""
    from witness_rag.compiler.ast_compiler import PropertyFilter
    from witness_rag.operators.executor import _matches_single_filter

    lt5 = PropertyFilter(prop="n", op="<", value="5")
    assert _matches_single_filter(3, lt5) is True
    assert _matches_single_filter(7, lt5) is False
    assert _matches_single_filter(3, PropertyFilter(prop="n", op=">=", value="abc")) is False
    assert (
        _matches_single_filter("2001-01-01", PropertyFilter(prop="d", op="<", value="2002")) is True
    )
