"""Shared 6 mathematical micro-LPG verification fixtures consumed read-only by U3, U4, and U5.

Fixtures:
  1. diamond_symmetric: 2 redundant paths + 4 noise nodes + symmetric edges (rho=1.0)
     + multi-relation label pair (Person -> Movie via DIRECTED and ACTED_IN).
  2. hub_intersection: Hub node with configurable degree (default 50,000 for AE1) +
     low-degree anchor intersecting at exactly 2 target nodes + 3rd anchor for (m-1)/m test.
  3. negation_absence: Positive TREATS + negative NOT EXISTS CAUSES SevereToxicity (AE3).
  4. large_aggregation: 120 Paper nodes across 3 Venues exceeding max_witness_nodes=50
     for COUNT/AVG/ARGMAX with witness_truncated + OptimalityCertificate (AE3).
  5. union_components: Disconnected components (Researcher->Paper, Inventor->Patent)
     for UNION / SET_COMBINE and psjs_fallback_mode=True.
  6. typed_multiedge: LIST[STR] (with commas/quotes), ISO DATE, floats, and parallel edges.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from witness_rag.contracts.clauses import GraphManifest, SchemaProfile
from witness_rag.ingest.csv_exporter import (
    NormalizedEdge,
    NormalizedGraph,
    NormalizedNode,
    PropertyType,
)
from witness_rag.ingest.schema_profiler import compute_schema_hash, profile_normalized_graph


@dataclass(frozen=True)
class MicroFixtureBundle:
    """Self-contained synthetic LPG fixture with sealed manifest and ground-truth metadata."""

    name: str
    graph: NormalizedGraph
    schema_profile: SchemaProfile
    manifest: GraphManifest
    expectations: dict[str, Any]


def _seal_fixture(
    name: str,
    graph: NormalizedGraph,
    expectations: dict[str, Any],
) -> MicroFixtureBundle:
    profile = profile_normalized_graph(graph)
    schema_hash = compute_schema_hash(profile)
    manifest = GraphManifest(
        db_snapshot_id=f"micro-{name}-{schema_hash[:12]}",
        db_uuid=f"micro-uuid-{name}",
        schema_hash=schema_hash,
        embedding_model_id="deterministic-hash-test",
        embedding_dim=32,
        dataset_commit_sha="micro-fixture-v1",
        schema_profile=profile,
        domain_id_property=graph.domain_id_property,
    )
    return MicroFixtureBundle(
        name=name,
        graph=graph,
        schema_profile=profile,
        manifest=manifest,
        expectations=expectations,
    )


def build_diamond_symmetric_fixture() -> MicroFixtureBundle:
    """Fixture (a): Diamond 2-path redundancy + 4 noise nodes + rho=1.0 + multi-rel pair."""
    nodes = [
        NormalizedNode(
            "a1",
            ("Person",),
            {"name": "Alice", "role": "Director"},
            identity_text="Alice | Director",
            context_text="Alice directed and acted in sci-fi cinema and leads LabAlpha",
        ),
        NormalizedNode(
            "m1",
            ("Movie",),
            {"name": "Starlight", "genre": "SciFi", "year": 2024},
            property_types={"year": PropertyType.INT},
            identity_text="Starlight | SciFi",
            context_text="Award-winning 2024 sci-fi film Starlight",
        ),
        NormalizedNode(
            "m2",
            ("Movie",),
            {"name": "Echoes", "genre": "Drama", "year": 2022},
            property_types={"year": PropertyType.INT},
            identity_text="Echoes | Drama",
            context_text="Drama film Echoes",
        ),
        NormalizedNode(
            "s1",
            ("Studio",),
            {"name": "NovaPictures", "country": "US"},
            identity_text="NovaPictures | US",
            context_text="Studio NovaPictures producing sci-fi films",
        ),
        NormalizedNode(
            "s2",
            ("Studio",),
            {"name": "OrbitFilms", "country": "UK"},
            identity_text="OrbitFilms | UK",
            context_text="Studio OrbitFilms allied with NovaPictures",
        ),
        # Diamond intermediate bridge nodes (2 redundant paths a1 -> b1/b2 -> t1)
        NormalizedNode(
            "b1",
            ("Project",),
            {"name": "BridgeAlpha", "status": "Active"},
            identity_text="BridgeAlpha | Active",
            context_text="BridgeAlpha connects Alice to TargetPrize",
        ),
        NormalizedNode(
            "b2",
            ("Project",),
            {"name": "BridgeBeta", "status": "Active"},
            identity_text="BridgeBeta | Active",
            context_text="BridgeBeta also connects Alice to TargetPrize",
        ),
        NormalizedNode(
            "t1",
            ("Award",),
            {"name": "TargetPrize", "tier": "Gold"},
            identity_text="TargetPrize | Gold",
            context_text="Prestigious Gold award TargetPrize",
        ),
        # 4 distractor noise nodes visited during exploration trace
        NormalizedNode(
            "n1",
            ("Person",),
            {"name": "NoiseOne", "role": "Extra"},
            identity_text="NoiseOne",
            context_text="Unrelated extra",
        ),
        NormalizedNode(
            "n2",
            ("Person",),
            {"name": "NoiseTwo", "role": "Extra"},
            identity_text="NoiseTwo",
            context_text="Unrelated extra",
        ),
        NormalizedNode(
            "n3",
            ("Project",),
            {"name": "NoiseProj", "status": "Archived"},
            identity_text="NoiseProj",
            context_text="Cancelled project",
        ),
        NormalizedNode(
            "n4",
            ("Award",),
            {"name": "NoiseAward", "tier": "Bronze"},
            identity_text="NoiseAward",
            context_text="Unrelated bronze award",
        ),
    ]
    edges = [
        # Diamond 2 redundant paths: a1 -> b1 -> t1 and a1 -> b2 -> t1
        NormalizedEdge("a1", "b1", "LEADS"),
        NormalizedEdge("b1", "t1", "WON"),
        NormalizedEdge("a1", "b2", "LEADS"),
        NormalizedEdge("b2", "t1", "WON"),
        # Multi-relation label pair between Person and Movie (DIRECTED & ACTED_IN)
        NormalizedEdge("a1", "m1", "DIRECTED"),
        NormalizedEdge("a1", "m1", "ACTED_IN"),
        NormalizedEdge("a1", "m2", "ACTED_IN"),
        # Symmetric ALLIED_WITH between Studio nodes (reciprocity rho == 1.0)
        NormalizedEdge("s1", "s2", "ALLIED_WITH"),
        NormalizedEdge("s2", "s1", "ALLIED_WITH"),
        # Noise edges
        NormalizedEdge("a1", "n3", "LEADS"),
        NormalizedEdge("n1", "n3", "LEADS"),
        NormalizedEdge("n2", "n4", "WON"),
    ]
    graph = NormalizedGraph(
        name="micro_diamond_symmetric",
        benchmark="synthetic",
        domain_id_property="eid",
        dataset_commit_sha="micro-v1",
        nodes=nodes,
        edges=edges,
        label_mapping={lbl: lbl for lbl in ("Person", "Movie", "Studio", "Project", "Award")},
        rel_mapping={r: r for r in ("LEADS", "WON", "DIRECTED", "ACTED_IN", "ALLIED_WITH")},
    )
    return _seal_fixture(
        "diamond_symmetric",
        graph,
        expectations={
            "diamond_target": "t1",
            "redundant_bridges": ("b1", "b2"),
            "noise_nodes": ("n1", "n2", "n3", "n4"),
            "symmetric_rel": ("Studio", "ALLIED_WITH", "Studio"),
            "multi_rel_pair": ("Person", "Movie"),
        },
    )


def build_hub_intersection_fixture(hub_degree: int = 50_000) -> MicroFixtureBundle:
    """Fixture (b) covering AE1: hub with hub_degree edges + 2 exact intersection targets."""
    nodes: list[NormalizedNode] = [
        NormalizedNode(
            "hub_a",
            ("Anchor",),
            {"name": "MegaHubAnchor", "kind": "Hub"},
            identity_text="MegaHubAnchor",
            context_text="High-degree hub anchor connected to many items",
        ),
        NormalizedNode(
            "low_b",
            ("Anchor",),
            {"name": "RareAnchorB", "kind": "Selective"},
            identity_text="RareAnchorB",
            context_text="Selective anchor connected to only 5 items",
        ),
        NormalizedNode(
            "rare_c",
            ("Anchor",),
            {"name": "SoftAnchorC", "kind": "Selective"},
            identity_text="SoftAnchorC",
            context_text="Third anchor matching only 1 of the 2 intersection targets",
        ),
    ]
    edges: list[NormalizedEdge] = []

    # Create hub_degree target items linked to hub_a, plus 3 items linked only to low_b.
    for i in range(hub_degree):
        item_id = f"item_{i}"
        nodes.append(
            NormalizedNode(
                item_id,
                ("Item",),
                {"name": f"Item {i}", "bucket": "target" if i < 2 else "bulk"},
                identity_text=f"Item {i}",
                context_text=f"Synthetic benchmark item {i}",
            )
        )
        edges.append(NormalizedEdge("hub_a", item_id, "LINKED_TO"))

    # Extra 3 items connected only to low_b (not hub_a).
    for j in range(3):
        extra_id = f"only_b_{j}"
        nodes.append(
            NormalizedNode(
                extra_id,
                ("Item",),
                {"name": f"OnlyB {j}", "bucket": "only_b"},
                identity_text=f"OnlyB {j}",
                context_text="Item connected only to RareAnchorB",
            )
        )
        edges.append(NormalizedEdge("low_b", extra_id, "LINKED_TO"))

    # Exactly 2 targets satisfy BOTH hub_a AND low_b: item_0 and item_1.
    edges.append(NormalizedEdge("low_b", "item_0", "LINKED_TO"))
    edges.append(NormalizedEdge("low_b", "item_1", "LINKED_TO"))
    # Third anchor matches item_0 only (for 3/3 vs 2/3 Soft-Hard relaxation).
    edges.append(NormalizedEdge("rare_c", "item_0", "LINKED_TO"))

    graph = NormalizedGraph(
        name="micro_hub_intersection",
        benchmark="synthetic",
        domain_id_property="eid",
        dataset_commit_sha="micro-v1",
        nodes=nodes,
        edges=edges,
        label_mapping={"Anchor": "Anchor", "Item": "Item"},
        rel_mapping={"LINKED_TO": "LINKED_TO"},
    )
    return _seal_fixture(
        "hub_intersection",
        graph,
        expectations={
            "hub_anchor": "hub_a",
            "hub_degree": hub_degree,
            "selective_anchor": "low_b",
            "third_anchor": "rare_c",
            "exact_2_anchor_targets": ("item_0", "item_1"),
            "exact_3_anchor_targets": ("item_0",),
            "relaxed_2_of_3_targets": ("item_0", "item_1"),
        },
    )


def build_negation_absence_fixture() -> MicroFixtureBundle:
    """Fixture (c) covering AE3: NOT EXISTS and OPTIONAL MATCH ... IS NULL."""
    nodes = [
        NormalizedNode(
            "d1",
            ("Drug",),
            {"name": "SafeCure", "approved": True},
            property_types={"approved": PropertyType.BOOL},
            identity_text="SafeCure",
            context_text="Safe hypertension drug",
        ),
        NormalizedNode(
            "d2",
            ("Drug",),
            {"name": "RiskyCure", "approved": True},
            property_types={"approved": PropertyType.BOOL},
            identity_text="RiskyCure",
            context_text="Hypertension drug with severe toxicity",
        ),
        NormalizedNode(
            "d3",
            ("Drug",),
            {"name": "MildCure", "approved": True},
            property_types={"approved": PropertyType.BOOL},
            identity_text="MildCure",
            context_text="Hypertension drug with mild nausea",
        ),
        NormalizedNode(
            "dis1",
            ("Disease",),
            {"name": "Hypertension"},
            identity_text="Hypertension",
            context_text="Elevated blood pressure",
        ),
        NormalizedNode(
            "se_severe",
            ("SideEffect",),
            {"name": "SevereToxicity", "severity": "High"},
            identity_text="SevereToxicity",
            context_text="Severe organ toxicity",
        ),
        NormalizedNode(
            "se_mild",
            ("SideEffect",),
            {"name": "MildNausea", "severity": "Low"},
            identity_text="MildNausea",
            context_text="Mild nausea",
        ),
    ]
    edges = [
        NormalizedEdge("d1", "dis1", "TREATS"),
        NormalizedEdge("d2", "dis1", "TREATS"),
        NormalizedEdge("d3", "dis1", "TREATS"),
        NormalizedEdge("d2", "se_severe", "CAUSES"),
        NormalizedEdge("d3", "se_mild", "CAUSES"),
    ]
    graph = NormalizedGraph(
        name="micro_negation_absence",
        benchmark="synthetic",
        domain_id_property="eid",
        dataset_commit_sha="micro-v1",
        nodes=nodes,
        edges=edges,
        label_mapping={"Drug": "Drug", "Disease": "Disease", "SideEffect": "SideEffect"},
        rel_mapping={"TREATS": "TREATS", "CAUSES": "CAUSES"},
    )
    return _seal_fixture(
        "negation_absence",
        graph,
        expectations={
            "drugs_without_any_side_effect": ("d1",),
            "drugs_without_severe_toxicity": ("d1", "d3"),
        },
    )


def build_large_aggregation_fixture(n_members: int = 120) -> MicroFixtureBundle:
    """Fixture (d) covering AE3: COUNT / AVG / ARGMAX exceeding max_witness_nodes=50."""
    nodes: list[NormalizedNode] = [
        NormalizedNode(
            "v_top",
            ("Venue",),
            {"name": "TopConf", "tier": "A*"},
            identity_text="TopConf",
            context_text="Premier venue",
        ),
        NormalizedNode(
            "v_mid",
            ("Venue",),
            {"name": "MidConf", "tier": "A"},
            identity_text="MidConf",
            context_text="Mid venue",
        ),
        NormalizedNode(
            "v_low",
            ("Venue",),
            {"name": "LowConf", "tier": "B"},
            identity_text="LowConf",
            context_text="Small venue",
        ),
    ]
    edges: list[NormalizedEdge] = []

    # 70 papers in v_top (exceeds max_witness_nodes=50), 35 in v_mid, 15 in v_low.
    split_counts = [("v_top", 70, 100), ("v_mid", 35, 50), ("v_low", n_members - 105, 10)]
    idx = 0
    for venue_id, count, base_cites in split_counts:
        for k in range(max(0, count)):
            pid = f"paper_{idx}"
            cites = base_cites + k
            nodes.append(
                NormalizedNode(
                    pid,
                    ("Paper",),
                    {"name": f"Paper {idx}", "citations": cites, "year": 2020 + (k % 6)},
                    property_types={"citations": PropertyType.INT, "year": PropertyType.INT},
                    identity_text=f"Paper {idx}",
                    context_text=f"Research paper {idx} published in {venue_id}",
                )
            )
            edges.append(NormalizedEdge(pid, venue_id, "PUBLISHED_IN"))
            idx += 1

    graph = NormalizedGraph(
        name="micro_large_aggregation",
        benchmark="synthetic",
        domain_id_property="eid",
        dataset_commit_sha="micro-v1",
        nodes=nodes,
        edges=edges,
        label_mapping={"Venue": "Venue", "Paper": "Paper"},
        rel_mapping={"PUBLISHED_IN": "PUBLISHED_IN"},
    )
    return _seal_fixture(
        "large_aggregation",
        graph,
        expectations={
            "total_papers": idx,
            "v_top_count": 70,
            "argmax_venue": "v_top",
            "max_citations_paper": "paper_69",
        },
    )


def build_union_components_fixture() -> MicroFixtureBundle:
    """Fixture (e): Multi-component disconnected graph for UNION and psjs_fallback_mode=True."""
    nodes = [
        NormalizedNode(
            "r1",
            ("Researcher",),
            {"name": "Dr. Lin", "field": "Graphs"},
            identity_text="Dr. Lin",
            context_text="Graph researcher",
        ),
        NormalizedNode(
            "p1",
            ("Paper",),
            {"name": "Provenance Paper"},
            identity_text="Provenance Paper",
            context_text="Paper on why-provenance",
        ),
        NormalizedNode(
            "i1",
            ("Inventor",),
            {"name": "Eng. Sato", "field": "Hardware"},
            identity_text="Eng. Sato",
            context_text="Hardware inventor",
        ),
        NormalizedNode(
            "pat1",
            ("Patent",),
            {"name": "Graph Accelerator"},
            identity_text="Graph Accelerator",
            context_text="Patent on graph engine",
        ),
    ]
    edges = [
        NormalizedEdge("r1", "p1", "AUTHORED"),
        NormalizedEdge("i1", "pat1", "FILED"),
    ]
    graph = NormalizedGraph(
        name="micro_union_components",
        benchmark="synthetic",
        domain_id_property="eid",
        dataset_commit_sha="micro-v1",
        nodes=nodes,
        edges=edges,
        label_mapping={
            "Researcher": "Researcher",
            "Paper": "Paper",
            "Inventor": "Inventor",
            "Patent": "Patent",
        },
        rel_mapping={"AUTHORED": "AUTHORED", "FILED": "FILED"},
    )
    return _seal_fixture(
        "union_components",
        graph,
        expectations={
            "component_1_nodes": ("r1", "p1"),
            "component_2_nodes": ("i1", "pat1"),
        },
    )


def build_typed_multiedge_fixture() -> MicroFixtureBundle:
    """Fixture (f): LIST[STR] (commas/quotes), ISO DATE, floats, and parallel multi-edges."""
    nodes = [
        NormalizedNode(
            "g1",
            ("Gene",),
            {
                "name": "BRCA1/2",
                "tags": ["DNA repair", 'tumor, "suppressor"', "C++"],
                "discovered_date": "1994-10-07",
                "score": 0.98,
            },
            property_types={
                "tags": PropertyType.LIST_STR,
                "discovered_date": PropertyType.DATE,
                "score": PropertyType.FLOAT,
            },
            identity_text="BRCA1/2",
            context_text="Tumor suppressor gene BRCA1/2 involved in DNA repair",
        ),
        NormalizedNode(
            "g2",
            ("Gene",),
            {
                "name": "TP53",
                "tags": ["apoptosis", "DNA repair"],
                "discovered_date": "1979-05-01",
                "score": 0.95,
            },
            property_types={
                "tags": PropertyType.LIST_STR,
                "discovered_date": PropertyType.DATE,
                "score": PropertyType.FLOAT,
            },
            identity_text="TP53",
            context_text="Cellular tumor antigen p53",
        ),
    ]
    edges = [
        NormalizedEdge(
            "g1",
            "g2",
            "INTERACTS_WITH",
            {"weight": 0.91, "evidence": "experimental", "recorded_date": "2023-03-15"},
            property_types={"weight": PropertyType.FLOAT, "recorded_date": PropertyType.DATE},
        ),
        NormalizedEdge(
            "g1",
            "g2",
            "INTERACTS_WITH",
            {"weight": 0.62, "evidence": "text_mining", "recorded_date": "2024-01-10"},
            property_types={"weight": PropertyType.FLOAT, "recorded_date": PropertyType.DATE},
        ),
    ]
    graph = NormalizedGraph(
        name="micro_typed_multiedge",
        benchmark="synthetic",
        domain_id_property="eid",
        dataset_commit_sha="micro-v1",
        nodes=nodes,
        edges=edges,
        label_mapping={"Gene": "Gene"},
        rel_mapping={"INTERACTS_WITH": "INTERACTS_WITH"},
    )
    return _seal_fixture(
        "typed_multiedge",
        graph,
        expectations={
            "parallel_edge_count": 2,
            "high_weight_evidence": "experimental",
            "date_after_1990_gene": "g1",
        },
    )


def build_all_micro_fixtures(*, hub_degree: int = 500) -> dict[str, MicroFixtureBundle]:
    """Build all 6 shared micro-LPG fixtures (use hub_degree=50_000 for AE1 scale tests)."""
    return {
        "diamond_symmetric": build_diamond_symmetric_fixture(),
        "hub_intersection": build_hub_intersection_fixture(hub_degree=hub_degree),
        "negation_absence": build_negation_absence_fixture(),
        "large_aggregation": build_large_aggregation_fixture(),
        "union_components": build_union_components_fixture(),
        "typed_multiedge": build_typed_multiedge_fixture(),
    }


from tests.fixtures.in_memory_client import InMemoryMicroGraphClient  # noqa: E402, F401
