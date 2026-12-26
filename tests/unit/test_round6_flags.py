"""Round 6 flags (docs/round6_notes.md): ast_repair_v3 (Regime A) and gazetteer_anchors (Regime B).

The AST cases mirror AGGREGATE_PROJECT errors in the CypherBench dev runs (art, soccer,
terrorist_attack); both flags are off by default.
"""

from __future__ import annotations

from typing import Any

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import (
    _HAPPY_TOOL_SCRIPT,
    _make_diamond_components,
    _make_two_clause_plan,
)
from witness_rag.agent.orchestrator import AgentBudgetConfig, WitnessAgentOrchestrator
from witness_rag.compiler.ast_compiler import (
    AggregatePlanSpec,
    AstCypherCompiler,
    PropertyFilter,
    TraversalHopSpec,
)
from witness_rag.contracts.clauses import (
    OperatorName,
    OutputMode,
    QueryRequest,
    RelationTripleProfile,
    SchemaProfile,
)
from witness_rag.llm.adapter import DeterministicMockLLMAdapter
from witness_rag.memory.workspace import Workspace
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.ast_repair import (
    age_direction,
    count_named_other_end,
    drop_unrequested_limit,
    group_by_named_twin,
    has_count_cue,
    misplaced_root_names,
    names_return,
    null_comparisons,
    temporal_edge_filters,
    unwind_scalar,
)
from witness_rag.operators.gazetteer import NameGazetteer, build_gazetteer
from witness_rag.operators.registry import AggregateProjectInput
from witness_rag.runtime.experiment import PhaseAConfig


def _triple(src: str, rel: str, dst: str) -> RelationTripleProfile:
    return RelationTripleProfile(
        src_label=src, rel_type=rel, dst_label=dst, edge_count=10, reciprocity=0.0,
        median_out_deg=1.0, p99_out_deg=2.0,
    )


def _soccer() -> SchemaSymbolRegistry:
    """A CypherBench-soccer-like schema with typed properties and a dated relationship."""
    profile = SchemaProfile(
        node_labels=("Player", "Club", "Position"),
        relation_profiles=(
            _triple("Player", "playsFor", "Club"),
            _triple("Player", "playsPosition", "Position"),
        ),
        label_mapping={x: x for x in ("Player", "Club", "Position")},
        rel_mapping={x: x for x in ("playsFor", "playsPosition")},
        node_properties={
            "Player": {"name": "STR", "gender": "STR", "aliases": "LIST_STR",
                       "height_cm": "FLOAT"},
            "Club": {"name": "STR", "inception_year": "INT"},
            "Position": {"name": "STR"},
        },
        edge_properties={"playsFor": {"start_year": "INT", "end_year": "INT"}},
    )
    return SchemaSymbolRegistry(
        profile,
        node_properties_by_label=profile.node_properties,
        rel_properties_by_type=profile.edge_properties,
    )


def _hop(src: str, dst: str, rel: str, label: str, **kw: Any) -> TraversalHopSpec:
    return TraversalHopSpec(src_var=src, rel_var=f"r_{dst}", dst_var=dst, rel_type=rel,
                            direction="OUT", dst_label=label, **kw)


def _name(value: Any, op: str = "=") -> PropertyFilter:
    return PropertyFilter(prop="name", op=op, value=value)


def test_flag_defaults() -> None:
    # ast_repair_v3 (round6 §5) and ast_repair_v4 (§7.3) became defaults on 2026-12-21; the
    # gazetteer flags stay off. ast_repair_v5 (round11 §6): default since 2026-12-25.
    for flag in ("ast_repair_v3", "ast_repair_v4", "ast_repair_v5"):
        assert getattr(AgentBudgetConfig(), flag) is True
        assert PhaseAConfig.model_fields[flag].default is True
        assert getattr(legacy_budget(), flag) is False
    for flag in ("gazetteer_anchors", "gazetteer_bound_only"):
        assert getattr(AgentBudgetConfig(), flag) is False
        assert PhaseAConfig.model_fields[flag].default is False
        assert getattr(legacy_budget(), flag) is False


def test_or_null_is_hidden_from_the_tool_schema_and_dumps() -> None:
    f = PropertyFilter(prop="end_year", op=">=", value=1975, or_null=True)
    assert f.or_null and "or_null" not in f.model_dump()
    assert "or_null" not in str(AggregateProjectInput.model_json_schema())


def test_null_comparisons_become_is_null_tests() -> None:
    spec = AggregatePlanSpec(
        root_label="Player",
        root_filters=(PropertyFilter(prop="height_cm", op="!=", value=None),),
        hops=(_hop("n0", "c", "playsFor", "Club",
                   dst_filters=(PropertyFilter(prop="inception_year", op="=", value="null"),)),),
    )
    out, notes = null_comparisons(spec)
    assert out.root_filters[0].op == "IS_NOT_NULL"
    assert out.hops[0].dst_filters[0].op == "IS_NULL" and notes
    assert null_comparisons(out) == (out, ())


def test_root_name_copied_from_a_hop_or_the_label_is_dropped() -> None:
    """Live: 'How many players have either played for FK Mogren or ...' had root Player
    `name = 'FK Mogren'` beside the hop to Club `name = 'FK Mogren'`."""
    reg = _soccer()
    spec = AggregatePlanSpec(
        root_label="Player",
        root_filters=(_name("FK Mogren"), PropertyFilter(prop="gender", value="male")),
        hops=(_hop("n0", "c", "playsFor", "Club", dst_filters=(_name("FK Mogren"),)),),
    )
    out, notes = misplaced_root_names(spec, reg)
    assert [f.prop for f in out.root_filters] == ["gender"] and notes
    label_named = spec.model_copy(update={"root_filters": (_name("players"),)})
    assert misplaced_root_names(label_named, reg)[0].root_filters == ()
    # A root name nobody else carries is the root's own anchor: kept.
    own = spec.model_copy(update={"root_filters": (_name("Ronaldo"),)})
    assert misplaced_root_names(own, reg) == (own, ())


def test_unwind_of_a_scalar_is_removed_but_lists_keep_it() -> None:
    reg = _soccer()
    spec = AggregatePlanSpec(root_label="Player", unwind_prop="gender", return_fields=("gender",))
    out, notes = unwind_scalar(spec, reg)
    assert out.unwind_prop is None and "STR" in notes[0]
    listed = spec.model_copy(update={"unwind_prop": "aliases"})
    assert unwind_scalar(listed, reg) == (listed, ())


def test_in_year_x_becomes_an_interval_and_currently_an_open_one() -> None:
    reg = _soccer()
    spec = AggregatePlanSpec(
        root_label="Club", root_filters=(_name("A.C. ChievoVerona"),),
        hops=(TraversalHopSpec(
            src_var="n0", rel_var="r0", dst_var="p", rel_type="playsFor", direction="IN",
            dst_label="Player",
            edge_filters=(PropertyFilter(prop="start_year", value=1975),),
        ),),
        target_var="p", return_fields=("p.name",),
    )
    q = "Who are the players who were part of A.C. ChievoVerona in the year 1975?"
    out, notes = temporal_edge_filters(spec, reg, q)
    f1, f2 = out.hops[0].edge_filters
    assert (f1.prop, f1.op, f1.value) == ("start_year", "<=", 1975)
    assert (f2.prop, f2.op, f2.value, f2.or_null) == ("end_year", ">=", 1975, True) and notes
    cypher = AstCypherCompiler(reg).compile_aggregate_project(out).cypher
    assert "OR r0.`end_year` IS NULL)" in cypher

    bare = spec.model_copy(update={"hops": (spec.hops[0].model_copy(
        update={"edge_filters": ()}),)})
    now, _ = temporal_edge_filters(bare, reg, "Who currently plays for A.C. ChievoVerona?")
    assert [(f.prop, f.op) for f in now.hops[0].edge_filters] == [
        ("start_year", "IS_NOT_NULL"), ("end_year", "IS_NULL")]
    any_time = "Who has played for A.C. ChievoVerona, either currently or in the past?"
    assert temporal_edge_filters(bare, reg, any_time) == (bare, ())


def test_unrequested_limit_is_dropped() -> None:
    spec = AggregatePlanSpec(root_label="Club", limit=1000, return_fields=("n0.name",))
    out, notes = drop_unrequested_limit(spec, "What are the names of clubs founded after 1950?")
    assert out.limit is None and notes
    for q in ("What are the top 5 clubs by inception year?", "List the first three clubs."):
        assert drop_unrequested_limit(spec, q) == (spec, ())
    one = spec.model_copy(update={"limit": 1})
    assert drop_unrequested_limit(one, "Which club is the oldest?") == (one, ())


def test_how_many_counts_the_unnamed_end_not_the_named_entities() -> None:
    """Live: 'How many art movements are associated with either painting A or B' compiled to
    count(DISTINCT painting) with painting.name IN [A, B]."""
    reg = _soccer()
    spec = AggregatePlanSpec(
        root_label="Player", root_filters=(_name(["Ronaldo", "Kaka"], op="IN"),),
        hops=(_hop("n0", "c", "playsFor", "Club"),),
        agg_fn="COUNT", agg_var="count", agg_prop="name", return_fields=("count",),
    )
    q = "How many clubs have either Ronaldo or Kaka played for?"
    out, notes = count_named_other_end(spec, reg, q)
    assert (out.agg_fn, out.agg_var, out.agg_prop) == ("COUNT_DISTINCT", "c", None) and notes
    # The question counts the named label itself: unchanged.
    assert count_named_other_end(spec, reg, "How many players are Ronaldo or Kaka?") == (spec, ())


def test_grouping_by_the_named_entity_groups_by_a_twin() -> None:
    reg = _soccer()
    spec = AggregatePlanSpec(
        root_label="Player",
        hops=(_hop("n0", "g", "playsPosition", "Position", dst_filters=(_name("goalkeeper"),)),),
        group_by=("g.name",), agg_fn="COUNT", agg_var="n0",
        return_fields=("g.name", "agg_value"),
    )
    q = ("What are the positions of players who play as goalkeeper, and how many such players "
         "are there for each position?")
    out, notes = group_by_named_twin(spec, reg, q)
    twin = out.hops[-1]
    assert twin.rel_type == "playsPosition" and not twin.dst_filters
    assert out.group_by == (f"{twin.dst_var}.name",) and out.agg_var == "n0" and notes
    assert out.return_fields[0] == f"{twin.dst_var}.name"
    assert group_by_named_twin(spec, reg, q.replace("for each position", "overall")) == (spec, ())


def test_count_cue() -> None:
    assert has_count_cue("How many clubs ...") and has_count_cue("the number of goals")
    assert not has_count_cue("Players sorted by date of birth")


def test_executor_applies_v3_only_when_on() -> None:
    def run(v3: bool) -> str:
        client, executor, _, snapshot_id = _make_diamond_components(
            output_mode=OutputMode.EXACT_TABLE
        )
        executor.output_mode = OutputMode.EXACT_TABLE
        executor.ast_repair_v3 = v3
        executor.question = "What are the names of the projects Alice leads?"
        res = executor.execute(
            OperatorName.AGGREGATE_PROJECT,
            {"root_var": "a", "root_label": "Person", "root_filters": [
                {"prop": "name", "op": "=", "value": "Alice"}],
             "hops": [{"src_var": "a", "rel_var": "r", "dst_var": "p", "rel_type": "LEADS",
                       "direction": "OUT", "dst_label": "Project"}],
             "target_var": "p", "return_fields": ["p.name"], "limit": 1000},
            Workspace(db_snapshot_id=snapshot_id), clause_plan=_make_two_clause_plan(),
            max_steps=10,
        )
        assert res.ok
        return client.executed_queries[-1]

    assert "LIMIT" in run(False)
    assert "LIMIT" not in run(True)


def test_executor_marks_a_row_capped_table_truncated() -> None:
    """Round 6 §9: a table cut at the client's row cap is truncated and says so."""
    from dataclasses import replace

    client, executor, _, snapshot_id = _make_diamond_components(
        output_mode=OutputMode.EXACT_TABLE
    )
    real = client.execute_compiled
    client.execute_compiled = (  # type: ignore[method-assign]
        lambda compiled, **kw: replace(real(compiled, **kw), row_cap_hit=True)
    )
    executor.output_mode = OutputMode.EXACT_TABLE
    executor.question = "What are the names of the projects Alice leads?"
    res = executor.execute(
        OperatorName.AGGREGATE_PROJECT,
        {"root_var": "a", "root_label": "Person", "root_filters": [
            {"prop": "name", "op": "=", "value": "Alice"}],
         "hops": [{"src_var": "a", "rel_var": "r", "dst_var": "p", "rel_type": "LEADS",
                   "direction": "OUT", "dst_label": "Project"}],
         "target_var": "p", "return_fields": ["p.name"]},
        Workspace(db_snapshot_id=snapshot_id), clause_plan=_make_two_clause_plan(),
        max_steps=10,
    )
    assert res.ok and res.truncated
    assert any(n.startswith("[ROW_CAP]") for n in res.extra_notes)


# -- gazetteer -----------------------------------------------------------------------------


def test_gazetteer_longest_match_case_rule_and_generic_words() -> None:
    gaz = build_gazetteer(
        [
            ("papilloma", "e1", 1, "disease"),
            ("glandular papilloma", "e2", 2, "disease"),
            ("CAT", "e3", 3, "gene_protein"),
            ("pyropoikilocytosis, hereditary", "e4", 4, "disease"),
            ("disease", "e5", 5, "disease"),
            ("gene protein", "e6", 6, "gene_protein"),
        ],
        ["disease", "gene_protein"],
    )
    hits = gaz.match("Is a glandular papilloma linked to the cat gene and papilloma?")
    assert [h.entry.domain_id for h in hits] == [2, 1]  # nested 'papilloma' dropped once
    assert [h.entry.domain_id for h in gaz.match("Which disease binds CAT?")] == [3]
    assert [h.entry.domain_id for h in gaz.match("pyropoikilocytosis hereditary cases")] == [4]
    assert not NameGazetteer([("ab", "e", 9, "x")]).match("ab")


_REQ_GAZ = QueryRequest(
    query_id="q_gaz",
    query="Which award did projects led by Alice win, and which did NoiseTwo win?",
    output_mode=OutputMode.RANKED_ENTITIES,
)


def _run_gaz(**budget: Any) -> tuple[Any, list[dict[str, Any]]]:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    inner = DeterministicMockLLMAdapter(script=_HAPPY_TOOL_SCRIPT, model_id="mock-r6")
    calls: list[dict[str, Any]] = []

    class _Rec:
        model_id = "mock-r6"

        def generate(self, messages: Any, **kwargs: Any) -> Any:
            calls.append({"messages": [dict(m) for m in messages], **kwargs})
            return inner.generate(messages, **kwargs)

    orch = WitnessAgentOrchestrator(
        llm_adapter=_Rec(), executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(anchor_completion=True, **budget),
    )
    orch._answer_labels = lambda *a, **k: frozenset({"Award"})  # type: ignore[method-assign]
    return orch.run(_REQ_GAZ, clause_plan=_make_two_clause_plan()), calls


def test_gazetteer_anchor_adds_its_neighbours_without_changing_the_verified_answer() -> None:
    base, base_calls = _run_gaz()
    res, calls = _run_gaz(gazetteer_anchors=True)
    assert res.artifact is not None and base.artifact is not None
    notes = [d for d in res.trace.error_diagnostics if d.startswith("GAZETTEER")]
    # Alice is already pinned; NoiseTwo (written verbatim, no clause names it) is the new anchor.
    assert notes == ["GAZETTEER: NoiseTwo (Person) -> -"]
    names = {c.element_id for c in res.artifact.ranked_candidates} - {
        c.element_id for c in base.artifact.ranked_candidates
    }
    assert len(names) == 1  # NoiseAward, via NoiseTwo -[WON]-> NoiseAward
    new = next(c for c in res.artifact.ranked_candidates if c.element_id in names)
    assert not any(new.clause_satisfaction_mask.values())
    assert (
        res.artifact.ranked_candidates[0].element_id
        == base.artifact.ranked_candidates[0].element_id
    )
    assert res.artifact.completion_status == base.artifact.completion_status
    # No extra LLM call: lookups and expansions are system calls.
    assert len([c for c in calls if c.get("tools")]) == len(
        [c for c in base_calls if c.get("tools")]
    )


def test_gazetteer_bound_only_drops_anchors_no_clause_names() -> None:
    base, _ = _run_gaz()
    res, _ = _run_gaz(gazetteer_anchors=True, gazetteer_bound_only=True)
    assert res.artifact is not None and base.artifact is not None
    # NoiseTwo is bound to no clause, so nothing is added and the answer is the baseline's.
    assert not [d for d in res.trace.error_diagnostics if d.startswith("GAZETTEER")]
    assert [c.element_id for c in res.artifact.ranked_candidates] == [
        c.element_id for c in base.artifact.ranked_candidates
    ]


def test_names_question_with_no_return_fields_returns_the_target_name() -> None:
    """Live: 'What are the names of players who play as attacking midfielders, sorted by their
    height' with return_fields [] gave the bare node ids (then other columns), never names."""
    reg = _soccer()
    spec = AggregatePlanSpec(
        root_label="Player", hops=(_hop("n0", "p", "playsPosition", "Position",
                                        dst_filters=(_name("attacking midfielder"),)),),
        sort_by="n0.height_cm", sort_dir="ASC",
    )
    q = "What are the names of players who play as attacking midfielders, sorted by height?"
    out, notes = names_return(spec, reg, q)
    assert out.return_fields == ("n0.name",) and out.target_var == "n0" and notes
    cypher = AstCypherCompiler(reg).compile_aggregate_project(out).cypher
    assert "RETURN DISTINCT n0.`name`" in cypher
    # Fields already chosen, an aggregate, or no 'name' in the question: unchanged.
    for other in (
        spec.model_copy(update={"return_fields": ("n0.height_cm",)}),
        spec.model_copy(update={"agg_fn": "COUNT"}),
    ):
        assert names_return(other, reg, q) == (other, ())
    assert names_return(spec, reg, "Which players play as attacking midfielders?") == (spec, ())


def test_youngest_sorts_birth_dates_descending_and_oldest_ascending() -> None:
    spec = AggregatePlanSpec(root_label="Player", sort_by="n0.date_of_birth", sort_dir="ASC",
                             limit=1, return_fields=("n0.name",))
    out, notes = age_direction(spec, "Who is the youngest player of Inter Milan?")
    assert out.sort_dir == "DESC" and notes
    old = spec.model_copy(update={"sort_dir": "DESC"})
    assert age_direction(old, "Who is the oldest player of Inter Milan?")[0].sort_dir == "ASC"
    agg = AggregatePlanSpec(root_label="Player", agg_fn="MIN", agg_prop="date_of_birth",
                            group_by=("c.name",))
    assert age_direction(agg, "the youngest player of each club")[0].agg_fn == "MAX"
    # Already right, an ordering from youngest to oldest, or a non-birth sort: unchanged.
    right = spec.model_copy(update={"sort_dir": "DESC"})
    assert age_direction(right, "Who is the youngest player?") == (right, ())
    assert age_direction(spec, "Players from the youngest to the oldest.") == (spec, ())
    tall = spec.model_copy(update={"sort_by": "n0.height_cm"})
    assert age_direction(tall, "Who is the youngest tall player?") == (tall, ())


def test_tier2_prompt_budget_keeps_longer_descriptions_in_one_prompt() -> None:
    from tests.unit.test_round5_flags import _cand
    from witness_rag.witness.witness_rank import build_listwise_rerank_prompt

    # 8192 tokens + 40 candidates became the default on 2026-12-21 (round6 §8.1).
    assert AgentBudgetConfig().tier2_max_prompt_tokens == 8192
    assert PhaseAConfig.model_fields["tier2_max_prompt_tokens"].default == 8192
    assert AgentBudgetConfig().tier2_top_m == 40
    assert PhaseAConfig.model_fields["tier2_top_m"].default == 40
    assert legacy_budget().tier2_top_m == 25
    assert legacy_budget().tier2_max_prompt_tokens == 4000
    cands = [_cand(i) for i in range(1, 26)]
    # Token-dense text (~1 token per 2 characters), as gene/disease descriptions are.
    descs = {c.element_id: " ".join(f"{c.domain_id}q{j}z" for j in range(150)) for c in cands}

    def longest_desc(budget: int) -> int:
        prompt, _, packed = build_listwise_rerank_prompt(
            query="q", candidates=cands, top_m=25, max_prompt_tokens=budget, descriptions=descs,
        )
        assert len(packed) == 25
        return max(len(x) for x in prompt.split("description: ")[1:])

    assert longest_desc(8192) > longest_desc(4000)
