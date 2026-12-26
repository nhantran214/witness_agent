"""CypherBench template gold Cypher -> AGGREGATE_PROJECT AST (round 8, CB exemplar bank)."""

from __future__ import annotations

import pytest

from witness_rag.exemplars.cypher_to_ast import (
    UnsupportedCypher,
    convert_gold_cypher,
    cypher_literals,
)


def T(match: str, ret: str) -> dict[str, str]:  # noqa: N802 - mirrors `from_template`
    return {"match_category": match, "return_pattern_id": ret}


C_WING_HALF = (
    "MATCH (n:Player)-[r0:playsPosition]->(m0:Position {name: 'wing half'}),"
    "(n:Player)-[r1:playsFor]->(m1:Club {name: 'Sporting CP B'}) "
    "WITH DISTINCT n RETURN n.name, n.date_of_death"
)
C_PICHICHI = (
    "MATCH (n:Club)<-[r0:playsFor]-(m0:Player)-[r1:receivesAward]->"
    "(m1:Award {name: 'Pichichi Trophy'}) WITH DISTINCT n RETURN n.name "
    "ORDER BY n.inception_year ASC"
)


def test_two_branches_from_root() -> None:
    s = convert_gold_cypher(C_WING_HALF, T("basic_(n)-(m0*),(n)-(m1*)", "n_name_prop"))
    assert s.root_label == "Player" and s.root_var == "n" and s.target_var == "n"
    assert [h.src_var for h in s.hops] == ["n", "n"]
    assert [h.direction for h in s.hops] == ["OUT", "OUT"]
    assert s.hops[0].dst_filters[0].value == "wing half"
    assert s.hops[1].dst_filters[0].value == "Sporting CP B"
    assert s.hops[1].dst_label == "Club" and s.hops[1].rel_type == "playsFor"
    assert s.return_fields == ("n.name", "n.date_of_death")


def test_chain_with_incoming_edge_and_order() -> None:
    s = convert_gold_cypher(C_PICHICHI, T("basic_(n)-(m0)-(m1*)", "n_order_by"))
    assert s.hops[0].direction == "IN" and s.hops[0].dst_var == "m0"
    assert s.hops[1].src_var == "m0" and s.hops[1].direction == "OUT"
    assert (s.sort_by, s.sort_dir, s.limit) == ("n.inception_year", "ASC", None)


def test_argmax_is_sort_limit_one() -> None:
    c = ("MATCH (n:Player)-[r0:playsPosition]->(m0:Position {name: 'attacking midfielder'}) "
         "WITH DISTINCT n RETURN n.name ORDER BY n.date_of_birth DESC LIMIT 1")
    s = convert_gold_cypher(c, T("basic_(n)-(m0*)", "n_argmax"))
    assert (s.sort_by, s.sort_dir, s.limit) == ("n.date_of_birth", "DESC", 1)
    assert s.return_fields == ("n.name",)


def test_where_on_root() -> None:
    c = ("MATCH (n:Player)-[r0:receivesAward]->(m0:Award) WITH DISTINCT n "
         "WHERE n.height_cm > 170 RETURN n.name")
    s = convert_gold_cypher(c, T("basic_(n)-(m0)", "n_where"))
    f = s.root_filters[0]
    assert (f.prop, f.op, f.value, f.is_date) == ("height_cm", ">", 170, False)
    assert not s.hops[0].dst_filters


def test_where_date_literal() -> None:
    c = ("MATCH (n:Person) WITH DISTINCT n WHERE n.date_of_death = date('1950-04-17') "
         "RETURN n.name")
    f = convert_gold_cypher(c, T("basic_(n)", "n_where")).root_filters[0]
    assert (f.prop, f.op, f.value, f.is_date) == ("date_of_death", "=", "1950-04-17", True)


def test_optional_group_count() -> None:
    c = ("MATCH (n:Club)<-[r1:playsFor]-(m1:Player {name: 'Gianluca Festa'}) "
         "OPTIONAL MATCH (n:Club)-[r0:hasHomeVenue]->(m0:Venue) "
         "WITH n, count(DISTINCT m0) AS num RETURN n.name, num")
    s = convert_gold_cypher(c, T("special_optional-match", "n_m0_group_by_count"))
    assert [h.optional for h in s.hops] == [False, True]
    assert s.hops[1].dst_var == "m0"
    assert s.group_by == ("n.name",) and (s.agg_fn, s.agg_var) == ("COUNT", "m0")


def test_three_node_group_count() -> None:
    c = ("MATCH (n:Club)<-[r0:playsFor]-(m0:Player)-[r1:receivesAward]->"
         "(m1:Award {name: 'World Cup Golden Ball'}) WITH n, count(DISTINCT m0) AS num "
         "RETURN n.name, num")
    s = convert_gold_cypher(c, T("special_three-node-groupby", "n_m0_group_by_count"))
    assert s.group_by == ("n.name",) and (s.agg_fn, s.agg_var) == ("COUNT", "m0")
    assert s.hops[1].src_var == "m0"


def test_aggregates() -> None:
    s = convert_gold_cypher(
        "MATCH (n:ArtMovement) WITH DISTINCT n RETURN max(n.start_year)", T("basic_(n)", "n_agg")
    )
    assert (s.agg_fn, s.agg_var, s.agg_prop) == ("MAX", "n", "start_year")
    s = convert_gold_cypher(
        "MATCH (n:Genre) WITH DISTINCT n RETURN count(DISTINCT n)", T("basic_(n)", "n_agg")
    )
    assert (s.agg_fn, s.agg_var, s.agg_prop) == ("COUNT", "n", None)
    s = convert_gold_cypher(
        "MATCH (n:Painting)-[r0:createdBy]->(m0:Person {name: 'Jan Mandijn'}) WITH DISTINCT n "
        "RETURN count(DISTINCT n.country_of_origin)", T("basic_(n)-(m0*)", "n_agg"),
    )
    assert (s.agg_fn, s.agg_var, s.agg_prop) == ("COUNT_DISTINCT", "n", "country_of_origin")


def test_nested_temporal_property_is_unsupported() -> None:
    c = ("MATCH (n:Person)<-[r0:createdBy]-(m0:Sculpture) WITH DISTINCT n "
         "RETURN max(n.date_of_birth.year)")
    with pytest.raises(UnsupportedCypher):
        convert_gold_cypher(c, T("basic_(n)-(m0)", "n_agg"))


def test_comparison_arithmetic() -> None:
    c = ("MATCH (n:Player {name: 'Lucas Finazzi'}), (m0:Player {name: 'Gino Peruzzi'}) "
         "RETURN n.height_cm - m0.height_cm AS answer")
    s = convert_gold_cypher(c, T("special_comparison", "n_m0_comparison_arithmetic"))
    assert s.compare is not None and s.root_label == "Player"
    assert (s.compare.names, s.compare.prop, s.compare.op) == (
        ("Lucas Finazzi", "Gino Peruzzi"), "height_cm", "DIFFERENCE")


def test_comparison_argmax_and_boolean() -> None:
    c = ("MATCH (n:Painting {name: 'Head of a lion'}), (m0:Painting {name: 'Ecclesia'}) "
         "RETURN CASE WHEN n.creation_year > m0.creation_year THEN n.name ELSE m0.name END "
         "AS answer")
    s = convert_gold_cypher(c, T("special_comparison", "n_m0_comparison_argmax"))
    assert s.compare is not None and s.compare.op == "GREATER"
    c = ("MATCH (n:ArtMovement {name: 'A'}), (m0:ArtMovement {name: 'B'}) "
         "RETURN n.end_year = m0.end_year AS answer")
    s = convert_gold_cypher(c, T("special_comparison", "n_m0_comparison_boolean"))
    assert s.compare is not None and s.compare.op == "EQUAL"


def test_union_names() -> None:
    c = ("CALL { MATCH (n:Player)-[r0:playsFor]->(m0:Club {name: 'A.S. Roma'}) RETURN n, m0 as m "
         "UNION MATCH (n:Player)-[r1:playsFor]->(m1:Club {name: 'Paris Saint-Germain F.C.'}) "
         "RETURN n, m1 as m } WITH DISTINCT n RETURN n.name")
    s = convert_gold_cypher(c, T("special_union", "n_union_name"))
    assert s.match_any and len(s.hops) == 2
    assert [h.dst_filters[0].value for h in s.hops] == ["A.S. Roma", "Paris Saint-Germain F.C."]
    assert s.return_fields == ("n.name",)


def test_union_count() -> None:
    c = ("CALL { MATCH (n:Painting)-[r0:hasGenre]->(m0:Genre {name: 'portrait'}) RETURN n, m0 as m "
         "UNION MATCH (n:Painting)-[r1:associatedWith]->(m1:ArtMovement {name: 'academic art'}) "
         "RETURN n, m1 as m } WITH DISTINCT n RETURN count(n)")
    s = convert_gold_cypher(c, T("special_union", "n_union_count"))
    assert s.match_any and (s.agg_fn, s.agg_var) == ("COUNT", "n")


def test_time_sensitive_edge_filters() -> None:
    c = ("MATCH (n:Player)-[r0:playsFor]->(m0:Club {name: 'A.S.D. Casertana Calcio'}) "
         "WHERE r0.start_year <= 2000 AND (r0.end_year >= 2000 OR r0.end_year IS NULL) "
         "WITH DISTINCT n RETURN n.name")
    s = convert_gold_cypher(c, T("special_time-sensitive", "n_name_special"))
    # The open interval becomes the model's usual `start_year = Y`: ast_repair_v3
    # (temporal_edge_filters) rebuilds `<= Y` / `>= Y or null` from it. A copied `<=`/`>=`
    # pair without or_null would skip that repair and drop the still-open memberships.
    ef = s.hops[0].edge_filters
    assert [(f.prop, f.op, f.value) for f in ef] == [("start_year", "=", 2000)]


def test_open_interval_must_be_one_year() -> None:
    c = ("MATCH (n:Player)-[r0:playsFor]->(m0:Club {name: 'X'}) "
         "WHERE r0.start_year <= 2000 AND (r0.end_year >= 2001 OR r0.end_year IS NULL) "
         "WITH DISTINCT n RETURN n.name")
    with pytest.raises(UnsupportedCypher):
        convert_gold_cypher(c, T("special_time-sensitive", "n_name_special"))


def test_unwind_and_distinct_props() -> None:
    c = ("MATCH (n:TerroristAttack) WITH DISTINCT n UNWIND n.locations AS prop "
         "RETURN DISTINCT prop")
    s = convert_gold_cypher(c, T("basic_(n)", "n_prop_array_distinct"))
    assert s.unwind_prop == "locations" and s.return_fields == ("unwind_item",)
    s = convert_gold_cypher(
        "MATCH (n:Person) WITH DISTINCT n RETURN DISTINCT n.gender",
        T("basic_(n)", "n_prop_distinct"),
    )
    assert s.return_fields == ("n.gender",) and not s.hops


def test_root_name_filter() -> None:
    s = convert_gold_cypher(
        "MATCH (n:Player {name: 'Guilherme Siqueira'}) WITH DISTINCT n RETURN n.date_of_birth",
        T("basic_(n*)", "n_prop"),
    )
    assert [(f.prop, f.value) for f in s.root_filters] == [("name", "Guilherme Siqueira")]
    assert s.return_fields == ("n.date_of_birth",)


def test_literals_with_quotes_and_accents() -> None:
    c = ("MATCH (n:Person)<-[r0:createdBy]-(m0:Painting)-[r1:associatedWith]->"
         "(m1:ArtMovement {name: 'L\\'art pompier'}) WITH DISTINCT n RETURN n.name")
    s = convert_gold_cypher(c, T("basic_(n)-(m0)-(m1*)", "n_name"))
    assert s.hops[1].dst_filters[0].value == "L'art pompier"
    c2 = ("MATCH (n:Museum)<-[r0:displayedAt]-(m0:Sculpture {name: 'Figure of a Woman "
          "\"The Sphinx\"'}) WITH DISTINCT n RETURN n.name")
    assert convert_gold_cypher(c2, T("basic_(n)-(m0*)", "n_name")).hops[0].dst_filters[
        0].value == 'Figure of a Woman "The Sphinx"'
    assert cypher_literals(c) == {"L'art pompier": "ArtMovement"}
    assert cypher_literals(
        "MATCH (n:Painting)-[r0:displayedAt]->(m0:Museum {name: 'Condé Museum'}) "
        "WITH DISTINCT n WHERE n.place = 'Paimbœuf' RETURN n.name"
    ) == {"Condé Museum": "Museum", "Paimbœuf": "Painting"}


def test_unknown_shape_raises_unsupported() -> None:
    with pytest.raises(UnsupportedCypher):
        convert_gold_cypher("MATCH p=shortestPath((a)-[*]-(b)) RETURN p", T("x", "y"))
