"""Unit tests for U2: VectorStore, SchemaProfiler, CSV exporter, loaders, parity, and lifecycle."""

from __future__ import annotations

import csv
import json
import os
import pickle
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import neo4j
import neo4j.exceptions
import numpy as np
import pytest
import torch

from witness_rag.contracts.clauses import GraphManifest
from witness_rag.infra.container_manager import (
    Neo4jContainerManager,
    RamBudgetExceededError,
    TestSplitGuardError,
    WriteCanaryFailedError,
    assert_ram_budget,
    assert_split_allowed,
    load_manifest,
    load_profiles_config,
    parse_neo4j_auth,
    seal_manifest,
)
from witness_rag.ingest.csv_exporter import (
    ARRAY_DELIMITER,
    NormalizedEdge,
    NormalizedGraph,
    NormalizedNode,
    PropertyType,
    SymbolBijection,
    export_to_neo4j_csv,
)
from witness_rag.ingest.cypherbench_loader import (
    CypherBenchQuestion,
    load_cypherbench_simplekg,
)
from witness_rag.ingest.parity_gate import (
    ex_results_match,
    prepare_cypher5_compat,
    run_cypherbench_blind_test_parity,
    run_cypherbench_dev_parity,
    run_stark_sanity_gate,
)
from witness_rag.ingest.schema_profiler import compute_schema_hash, profile_normalized_graph
from witness_rag.ingest.stark_loader import (
    ReviewSidecarStore,
    StarkQARecord,
    UnsafePickleError,
    compute_file_sha256,
    evaluate_context_retention,
    load_stark_from_dir,
    safe_load_pickle,
)
from witness_rag.vector.faiss_mmap import DeterministicHashEmbedder, DiskBackedFaissVectorStore
from witness_rag.vector.protocol import VectorChannel


def _build_sample_graph() -> NormalizedGraph:
    nodes = [
        NormalizedNode(
            domain_id="p1",
            labels=("Person",),
            properties={
                "name": "Alice",
                "role": "Engineer",
                "birth_date": "1990-05-12",
                "tags": ["ai", "graph,db"],
            },
            property_types={"birth_date": PropertyType.DATE, "tags": PropertyType.LIST_STR},
            identity_text="Alice | Engineer",
            context_text="Alice works on graph databases and medical AI",
        ),
        NormalizedNode(
            domain_id="p2",
            labels=("Person",),
            properties={
                "name": "Bob",
                "role": "Engineer",
                "birth_date": "1988-01-03",
                "tags": ["nlp"],
            },
            property_types={"birth_date": PropertyType.DATE, "tags": PropertyType.LIST_STR},
            identity_text="Bob | Engineer",
            context_text="Bob researches natural language processing",
        ),
        NormalizedNode(
            domain_id="p3",
            labels=("Person",),
            properties={
                "name": "Carol",
                "role": "Manager",
                "birth_date": "1985-11-20",
                "tags": ["ops"],
            },
            property_types={"birth_date": PropertyType.DATE, "tags": PropertyType.LIST_STR},
            identity_text="Carol | Manager",
            context_text="Carol manages engineering teams",
        ),
        NormalizedNode(
            domain_id="c1",
            labels=("Company",),
            properties={"name": "GraphCorp", "sector": "Tech"},
            identity_text="GraphCorp | Tech",
            context_text="GraphCorp builds Neo4j knowledge graphs",
        ),
    ]
    edges = [
        # Symmetric KNOWS between p1 <-> p2 (rho = 1.0)
        NormalizedEdge("p1", "p2", "KNOWS"),
        NormalizedEdge("p2", "p1", "KNOWS"),
        # Directed WORKS_AT (rho = 0.0, many-to-one since each person works at 1 company)
        NormalizedEdge("p1", "c1", "WORKS_AT", {"since": 2021}),
        NormalizedEdge("p2", "c1", "WORKS_AT", {"since": 2022}),
        NormalizedEdge("p3", "c1", "WORKS_AT", {"since": 2020}),
        # Self loop on p3
        NormalizedEdge("p3", "p3", "MENTORS"),
    ]
    return NormalizedGraph(
        name="sample_graph",
        benchmark="cypherbench",
        domain_id_property="eid",
        dataset_commit_sha="deadbeef",
        nodes=nodes,
        edges=edges,
        label_mapping={"Person": "Person", "Company": "Company"},
        rel_mapping={"KNOWS": "KNOWS", "WORKS_AT": "WORKS_AT", "MENTORS": "MENTORS"},
    )


def test_schema_profiler_reciprocity_fanout_and_enum_samples() -> None:
    graph = _build_sample_graph()
    profile = profile_normalized_graph(graph)

    assert profile.node_labels == ("Company", "Person")
    assert profile.node_counts == {"Company": 1, "Person": 3}

    by_triple = {(r.src_label, r.rel_type, r.dst_label): r for r in profile.relation_profiles}
    knows = by_triple[("Person", "KNOWS", "Person")]
    assert knows.edge_count == 2
    assert knows.reciprocity == pytest.approx(1.0)
    assert knows.is_many_to_one is True
    assert knows.has_self_loops is False

    works = by_triple[("Person", "WORKS_AT", "Company")]
    assert works.edge_count == 3
    assert works.reciprocity == pytest.approx(0.0)
    assert works.median_out_deg == pytest.approx(1.0)
    assert works.is_many_to_one is True

    mentors = by_triple[("Person", "MENTORS", "Person")]
    assert mentors.has_self_loops is True
    assert mentors.reciprocity == pytest.approx(0.0)

    assert profile.enum_samples["Person.role"] == ("Engineer", "Manager")
    assert compute_schema_hash(profile) == compute_schema_hash(profile)


def test_csv_exporter_preserves_types_and_unit_separator(tmp_path: Path) -> None:
    graph = _build_sample_graph()
    res = export_to_neo4j_csv(graph, tmp_path / "csv")
    assert res.node_count == 4
    assert res.edge_count == 6
    assert res.manifest_path.exists()

    person_csv = [p for p in res.node_csv_files if "Person" in p.name][0]
    with person_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    assert "birth_date:date" in header
    assert "tags:string[]" in header
    tags_col = header.index("tags:string[]")
    alice_row = [r for r in rows[1:] if r[0] == "p1"][0]
    # Comma inside "graph,db" is safely separated by \x1f, never split by comma!
    assert alice_row[tags_col] == f"ai{ARRAY_DELIMITER}graph,db"

    admin_args = res.neo4j_admin_args()
    assert "--bad-tolerance=0" in admin_args
    assert f"--array-delimiter={ARRAY_DELIMITER}" in admin_args
    # `--nodes` / `--relationships` are multi-value (arity 1..*) in neo4j-admin, so a trailing
    # positional database name would be swallowed as an extra CSV path. It must come first.
    assert admin_args[:5] == ["neo4j-admin", "database", "import", "full", "neo4j"]
    assert admin_args[-1].startswith("--")

    # SymbolBijection guarantees uniqueness on colliding raw labels.
    bij = SymbolBijection(uppercase=False)
    a = bij.normalize("gene/protein")
    b = bij.normalize("gene-protein")
    assert a == "gene_protein"
    assert b == "gene_protein_2"
    assert bij.normalize("gene/protein") == a


def test_disk_backed_vector_store_memmap_and_ivf_ondisk(tmp_path: Path) -> None:
    embedder = DeterministicHashEmbedder(dim=32)

    # 1. Exact memmap float16 mode (small graph).
    small_dir = tmp_path / "vec_small"
    store = DiskBackedFaissVectorStore.build_from_texts(
        small_dir,
        db_snapshot_id="snap-small-1",
        embedder=embedder,
        domain_ids=[10, 20, 30],
        labels_list=[("drug",), ("disease",), ("drug",)],
        identity_texts=["Aspirin analgesic", "Diabetes mellitus", "Ibuprofen painkiller"],
        context_texts=[
            "reduces fever and inflammation in cardiovascular patients",
            "chronic metabolic blood sugar insulin disorder",
            "anti-inflammatory medication for joint pain",
        ],
        element_ids=["4:db:10", "4:db:20", "4:db:30"],
        ivf_threshold=4096,
    )
    assert store.backend_mode == "memmap_fp16_exact"
    qvec = embedder.encode(["Aspirin fever"], is_query=True)[0]
    hits = store.search(qvec, channel=VectorChannel.BOTH, top_k=2, allowed_labels={"drug"})
    assert len(hits) == 2
    assert hits[0].domain_id == 10
    assert hits[0].element_id == "4:db:10"
    assert store.lookup_element(20) == ("4:db:20", ("disease",))

    cand_scores = store.score_candidates(qvec, [10, 20], channel=VectorChannel.BOTH)
    assert cand_scores[10] > cand_scores[20]
    store.close()

    # Snapshot mismatch must fail loudly.
    with pytest.raises(ValueError, match="snapshot mismatch"):
        DiskBackedFaissVectorStore(small_dir, expected_db_snapshot_id="wrong-snap")

    # 2. Disk-backed IndexIVFScalarQuantizer(QT_fp16) + OnDiskInvertedLists mode.
    n = 400
    dim = 32
    rng = np.random.default_rng(7)
    id_vecs = rng.standard_normal((n, dim)).astype(np.float32)
    ctx_vecs = rng.standard_normal((n, dim)).astype(np.float32)
    ivf_dir = tmp_path / "vec_ivf"
    ivf_store = DiskBackedFaissVectorStore.build(
        ivf_dir,
        db_snapshot_id="snap-ivf-1",
        embedding_model_id="test-ivf",
        domain_ids=[f"e{i}" for i in range(n)],
        labels_list=[("paper",) for _ in range(n)],
        identity_vectors=id_vecs,
        context_vectors=ctx_vecs,
        ivf_threshold=200,
        nlist=8,
        nprobe=8,
    )
    assert ivf_store.backend_mode == "ivf_sqfp16_ondisk"
    assert (ivf_dir / "identity.ivfdata").exists()
    assert (ivf_dir / "context.ivfdata").exists()
    ivf_store.bind_neo4j_element_ids([("e0", "4:ivf:0", ("paper",))])
    res = ivf_store.search(id_vecs[0], channel=VectorChannel.IDENTITY, top_k=3)
    assert res[0].domain_id == "e0"
    assert res[0].element_id == "4:ivf:0"
    ivf_store.close()


def test_stark_loader_restricted_unpickler_and_review_sidecar(tmp_path: Path) -> None:
    # 1. RestrictedUnpickler blocks arbitrary code execution payloads.
    class _EvilPayload:
        def __reduce__(self) -> tuple[Any, tuple[str]]:
            return (os.system, ("echo PWNED",))

    evil_pkl = tmp_path / "evil.pkl"
    evil_pkl.write_bytes(pickle.dumps(_EvilPayload()))
    with pytest.raises(UnsafePickleError):
        safe_load_pickle(evil_pkl)

    # 2. Build a synthetic STaRK processed dir with duplicate `id` (stark#28) and long review.
    proc = tmp_path / "processed"
    proc.mkdir()
    torch.save(torch.tensor([[0, 1], [1, 2]], dtype=torch.long), proc / "edge_index.pt")
    torch.save(torch.tensor([0, 1, 0], dtype=torch.long), proc / "node_types.pt")
    torch.save(torch.tensor([0, 0], dtype=torch.long), proc / "edge_types.pt")

    long_review = "Great waterproof hiking jacket! " + ("detailed review text " * 200) + " TAIL_CUE"
    node_info = {
        0: {
            "id": "DUP_ID",
            "name": "TrailJacket",
            "review": [{"summary": "Top", "reviewText": long_review}],
        },
        1: {"id": "DUP_ID", "name": "BrandX", "description": "Outdoor apparel maker"},
        2: {"id": "UNIQUE", "name": "RainShell", "description": "Lightweight rain gear"},
    }
    (proc / "node_info.pkl").write_bytes(pickle.dumps(node_info))
    (proc / "node_type_dict.pkl").write_bytes(pickle.dumps({0: "product", 1: "brand/maker"}))
    (proc / "edge_type_dict.pkl").write_bytes(pickle.dumps({0: "produced by"}))

    qa_dir = tmp_path / "qa" / "amazon"
    (qa_dir / "stark_qa").mkdir(parents=True)
    (qa_dir / "split").mkdir()
    (qa_dir / "stark_qa" / "stark_qa.csv").write_text(
        'id,query,answer_ids\nq1,"waterproof hiking jacket TAIL_CUE","[0]"\n',
        encoding="utf-8",
    )
    (qa_dir / "split" / "val.index").write_text("q1\n")

    sha_map = {"node_info.pkl": compute_file_sha256(proc / "node_info.pkl")}
    sidecar_path = tmp_path / "reviews.sqlite"
    loaded = load_stark_from_dir(
        "amazon",
        proc,
        dataset_commit_sha="sha-stark",
        qa_dir=qa_dir,
        sidecar_db_path=sidecar_path,
        max_context_chars=600,
        expected_sha256=sha_map,
    )
    assert len(loaded.graph.nodes) == 3
    # Keyed by node_idx (0, 1, 2) even though node 0 and 1 share duplicate `id`.
    assert [n.domain_id for n in loaded.graph.nodes] == [0, 1, 2]
    assert loaded.graph.nodes[0].is_candidate is True
    assert loaded.graph.nodes[1].is_candidate is False
    assert loaded.graph.label_mapping["brand/maker"] == "brand_maker"
    assert len(loaded.graph.nodes[0].context_text) <= 605

    sidecar = ReviewSidecarStore(sidecar_path, read_only=True)
    full_txt = sidecar.get_text(0)
    assert full_txt is not None and len(full_txt) > 3000
    retention = evaluate_context_retention(
        loaded.qa_records["val"],
        {int(n.domain_id): n.context_text for n in loaded.graph.nodes},
        sidecar,
    )
    assert retention["retention_rate"] == pytest.approx(1.0)
    sidecar.close()


def test_cypherbench_loader_preserves_date_and_list_types(tmp_path: Path) -> None:
    """Uses the real HF `megagonlabs/cypherbench` SimpleKG layout (entities/relations)."""
    kg_path = tmp_path / "terrorist_attack_simplekg.json"
    kg_path.write_text(
        json.dumps(
            {
                "schema": {"name": "terrorist_attack", "entities": [], "relations": []},
                "entities": [
                    {
                        "eid": "TerroristAttack#Q1",
                        "label": "TerroristAttack",
                        "name": "Incident A",
                        "aliases": ["Attack A", "A; \"quoted\", alias"],
                        "description": "attack in 2019",
                        "properties": {
                            "date": "2019-07-04",
                            "number_of_injuries": 12,
                            "locations": ["Metro, North", "Port"],
                        },
                        "provenance": ["https://en.wikipedia.org/wiki/Incident_A"],
                    },
                    {
                        "eid": "Country#Q2",
                        "label": "Country",
                        "name": "Metroland",
                        "aliases": [],
                        "description": None,
                        "properties": {},
                        "provenance": [],
                    },
                ],
                "relations": [
                    {
                        "rid": "0",
                        "label": "occursIn",
                        "subj_id": "TerroristAttack#Q1",
                        "obj_id": "Country#Q2",
                        "properties": {},
                        "provenance": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    schema_path = tmp_path / "terrorist_attack_schema.json"
    schema_path.write_text(
        json.dumps(
            {
                "name": "terrorist_attack",
                "entities": [
                    {
                        "label": "TerroristAttack",
                        "description": None,
                        "properties": {
                            "number_of_injuries": "int",
                            "date": "date",
                            "locations": "list[str]",
                        },
                    },
                    {"label": "Country", "description": None, "properties": {}},
                ],
                "relations": [
                    {
                        "label": "occursIn",
                        "subj_label": "TerroristAttack",
                        "obj_label": "Country",
                        "properties": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    questions_path = tmp_path / "train.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "qid": "q-1",
                    "graph": "terrorist_attack",
                    "gold_cypher": "MATCH (n:TerroristAttack) RETURN n.name, n.date",
                    "nl_question": "Which attacks happened, and when?",
                    "answer_json": "[[\"Incident A\", \"2019-07-04\"]]",
                    "from_template": {
                        "match_category": "basic_(n)",
                        "match_cypher": "MATCH (n)",
                        "return_pattern_id": "n_name_prop",
                        "return_cypher": "${match_cypher} RETURN n.name, n.${prop}",
                    },
                },
                {
                    "qid": "q-other",
                    "graph": "art",
                    "gold_cypher": "MATCH (n:Painting) RETURN n.name",
                    "nl_question": "Other graph",
                    "answer_json": "[]",
                    "from_template": {},
                },
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_cypherbench_simplekg(
        "terrorist_attack",
        kg_path,
        dataset_commit_sha="cb-sha",
        schema_json_path=schema_path,
        questions_paths={"train": questions_path},
    )
    assert len(loaded.graph.nodes) == 2
    assert len(loaded.graph.edges) == 1
    atk = next(n for n in loaded.graph.nodes if n.domain_id == "TerroristAttack#Q1")
    assert atk.labels == ("TerroristAttack",)
    assert atk.property_types["date"] == PropertyType.DATE
    assert atk.property_types["locations"] == PropertyType.LIST_STR
    assert atk.properties["number_of_injuries"] == 12
    # Top-level SimpleKG fields become node properties, as in the official loader
    # (cypherbench neo4j_connector excludes eid/description/aliases/provenance from its schema).
    assert atk.properties["name"] == "Incident A"
    assert atk.properties["aliases"] == ["Attack A", 'A; "quoted", alias']
    assert atk.property_types["aliases"] == PropertyType.LIST_STR
    assert atk.properties["description"] == "attack in 2019"
    assert atk.property_types["provenance"] == PropertyType.LIST_STR
    assert "Attack A" in atk.identity_text and "Incident A" in atk.identity_text
    country = next(n for n in loaded.graph.nodes if n.domain_id == "Country#Q2")
    assert "description" not in country.properties  # null values are not stored
    edge = loaded.graph.edges[0]
    assert (edge.src_id, edge.dst_id, edge.rel_type) == (
        "TerroristAttack#Q1",
        "Country#Q2",
        "occursIn",
    )

    assert [q.qid for q in loaded.questions] == ["q-1"]
    q = loaded.questions[0]
    assert q.question == "Which attacks happened, and when?"
    assert q.split == "train"
    assert q.match_category == "basic_(n)"
    assert q.return_category == "n_name_prop"
    assert q.answer_rows == (("Incident A", "2019-07-04"),)


def test_cypherbench_loader_rejects_unknown_layout(tmp_path: Path) -> None:
    """A file without `entities` must fail loudly instead of silently loading 0 nodes."""
    kg_path = tmp_path / "bad.json"
    kg_path.write_text(json.dumps({"nodes": [{"eid": "x", "label": "A"}], "edges": []}))
    with pytest.raises(ValueError, match="entities"):
        load_cypherbench_simplekg("bad", kg_path, dataset_commit_sha="x")


def test_cypherbench_loader_rejects_dangling_and_duplicate_ids(tmp_path: Path) -> None:
    base = {
        "entities": [
            {"eid": "A#1", "label": "A", "name": "a", "properties": {}},
            {"eid": "A#1", "label": "A", "name": "dup", "properties": {}},
        ],
        "relations": [],
    }
    kg_path = tmp_path / "dup.json"
    kg_path.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="Duplicate entity eid"):
        load_cypherbench_simplekg("dup", kg_path, dataset_commit_sha="x")

    base["entities"] = base["entities"][:1]
    base["relations"] = [{"rid": "0", "label": "r", "subj_id": "A#1", "obj_id": "A#404"}]
    kg_path.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="unknown entity"):
        load_cypherbench_simplekg("dup", kg_path, dataset_commit_sha="x")


def test_parity_gates_ex_blind_leakfree_and_stark_sanity(tmp_path: Path) -> None:
    # Column-order invariance for CypherBench EX.
    assert ex_results_match(
        [{"a": "Alice", "c": 2}, {"a": "Bob", "c": 1}],
        [{"cnt": 1.0, "person": "Bob"}, {"cnt": 2, "person": "Alice"}],
    )
    assert prepare_cypher5_compat(
        "CALL { MATCH (n) RETURN n UNION MATCH (m) RETURN m } RETURN n"
    ).startswith("CYPHER 5 ")

    class _MockExec:
        def run_read(
            self, cypher: str, params: Mapping[str, Any] | None = None
        ) -> list[dict[str, Any]]:
            if "FAIL_QUERY" in cypher:
                raise RuntimeError("TypeError: invalid date coercion")
            if "ft_identity" in cypher or "ft_context" in cypher:
                return [{"found": True}]
            if "identity_text AS identity_text" in cypher:
                return [{"node_idx": 0, "identity_text": "item", "context_text": "desc"}]
            if "is_candidate" in cypher:
                return [{"node_idx": 0, "element_id": "4:db:0"}]
            return [{"ans": "SECRET_TEST_ROW_VALUE"}]

    mock_exec = _MockExec()
    dev_q = [CypherBenchQuestion("q1", "terrorist_attack", "Who?", "MATCH (n) RETURN n", "dev")]
    dev_rep = run_cypherbench_dev_parity(
        "terrorist_attack",
        dev_q,
        mock_exec,
        reference_rows_by_qid={"q1": [{"col_x": "SECRET_TEST_ROW_VALUE"}]},
    )
    assert dev_rep.passed_gate is True

    # Blind test parity gate MUST NOT leak query text, qid, or row values!
    test_qs = [
        CypherBenchQuestion("secret_qid_99", "politics", "Secret Q?", "MATCH (n) RETURN n", "test"),
        CypherBenchQuestion("secret_qid_100", "politics", "Bad Q?", "FAIL_QUERY", "test"),
    ]
    blind_rep = run_cypherbench_blind_test_parity("politics", test_qs, mock_exec)
    safe_json = blind_rep.to_safe_json()
    assert blind_rep.passed_gate is False
    assert blind_rep.type_errors == 1
    assert "secret_qid" not in safe_json
    assert "SECRET_TEST_ROW_VALUE" not in safe_json
    assert "FAIL_QUERY" not in safe_json

    # STaRK sanity gate verifies answer_ids + vector element_id + fulltext.
    embedder = DeterministicHashEmbedder(dim=16)
    vs = DiskBackedFaissVectorStore.build_from_texts(
        tmp_path / "vs",
        db_snapshot_id="snap-s",
        embedder=embedder,
        domain_ids=[0],
        labels_list=[("product",)],
        identity_texts=["item"],
        context_texts=["desc"],
        element_ids=["4:db:0"],
    )
    sanity = run_stark_sanity_gate(
        "stark_prime",
        [StarkQARecord("q1", "find item", (0,), "val")],
        mock_exec,
        vector_store=vs,
    )
    assert sanity.passed_gate is True
    vs.close()


def test_container_manager_ram_guard_split_guard_and_zero_cli_secret(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_profiles_config(repo_root / "configs" / "neo4j_profiles.yaml")

    # Every shipped profile satisfies <= 24.0 GiB host RAM ceiling.
    for pname, prof in cfg.profiles.items():
        used = assert_ram_budget(prof, cfg.host_budget)
        assert used <= 24.0, f"Profile {pname} exceeded 24 GiB ({used})"

    # Oversized profile must be rejected.
    huge = cfg.profiles["stark_mag"].model_copy(update={"neo4j_heap_gib": 12.0})
    with pytest.raises(RamBudgetExceededError):
        assert_ram_budget(huge, cfg.host_budget)

    # Test split guard blocks test graphs without explicit --allow-test-eval.
    with pytest.raises(TestSplitGuardError):
        assert_split_allowed(
            "stark_mag",
            cfg.profiles["stark_mag"],
            cfg.split_governance,
            allow_test_eval=False,
        )
    assert_split_allowed(
        "stark_mag",
        cfg.profiles["stark_mag"],
        cfg.split_governance,
        allow_test_eval=True,
    )

    # NEO4J_AUTH is mandatory (no default password).
    with pytest.raises(ValueError, match="NEO4J_AUTH"):
        parse_neo4j_auth({})

    # Record Docker commands; assert password never leaks in CLI and docker kill is never used.
    recorded_cmds: list[list[str]] = []

    def _fake_runner(
        cmd: list[str], env: dict[str, str] | None, check: bool
    ) -> subprocess.CompletedProcess[str]:
        del env, check
        recorded_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    secret_pw = "UltraSecretNeo4jPass_2026!"
    mgr = Neo4jContainerManager(
        compose_file=repo_root / "docker" / "docker-compose.neo4j.yaml",
        profiles_config=cfg,
        command_runner=_fake_runner,
        env={"NEO4J_AUTH": f"neo4j/{secret_pw}"},
    )
    mgr.start_write_mode(cfg.profiles["cypherbench_terrorist_attack"])
    mgr.stop_active_container(timeout_s=60)

    joined_cmds = "\n".join(" ".join(c) for c in recorded_cmds)
    assert secret_pw not in joined_cmds
    assert "docker kill" not in joined_cmds
    assert "docker stop --time 60 kg-neo4j" in joined_cmds

    # Write canary MUST fail loudly if a mock driver allows a write.
    class _UnsafeSession:
        def __enter__(self) -> _UnsafeSession:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, _q: str) -> Any:
            class _Res:
                def consume(self) -> None:
                    return None

            return _Res()

    class _UnsafeDriver:
        def session(self, **_kwargs: Any) -> _UnsafeSession:
            return _UnsafeSession()

    with pytest.raises(WriteCanaryFailedError):
        Neo4jContainerManager.verify_write_rejection_canary(_UnsafeDriver())  # type: ignore[arg-type]

    # Only an engine-level read-only rejection counts as a pass. Connection failures, syntax
    # errors or auth errors prove nothing about read-only mode and must fail closed.
    def _raising_driver(exc: BaseException) -> Any:
        class _Session(_UnsafeSession):
            def run(self, _q: str) -> Any:
                raise exc

        class _Driver:
            def session(self, **_kwargs: Any) -> _Session:
                return _Session()

        return _Driver()

    read_only_rejection = neo4j.exceptions.Neo4jError._hydrate_neo4j(
        code="Neo.ClientError.General.WriteOnReadOnlyAccessDatabase",
        message="This database is read-only, writing or modifying is not allowed.",
    )
    Neo4jContainerManager.verify_write_rejection_canary(_raising_driver(read_only_rejection))

    inconclusive = [
        neo4j.exceptions.ServiceUnavailable("connection refused"),
        neo4j.exceptions.Neo4jError._hydrate_neo4j(
            code="Neo.ClientError.Statement.SyntaxError", message="Invalid input"
        ),
        neo4j.exceptions.Neo4jError._hydrate_neo4j(
            code="Neo.ClientError.Security.Unauthorized", message="auth failure"
        ),
        RuntimeError("unexpected"),
    ]
    for exc in inconclusive:
        with pytest.raises(WriteCanaryFailedError):
            Neo4jContainerManager.verify_write_rejection_canary(_raising_driver(exc))

    # Manifest seal & reload round-trip.
    prof_obj = profile_normalized_graph(_build_sample_graph())
    manifest = GraphManifest(
        db_snapshot_id="snap-test-1",
        db_uuid="store-123",
        schema_hash=compute_schema_hash(prof_obj),
        embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
        embedding_dim=1024,
        dataset_commit_sha="abc123",
        schema_profile=prof_obj,
        domain_id_property="eid",
    )
    mpath = seal_manifest(tmp_path / "manifest.json", manifest)
    assert load_manifest(mpath) == manifest


def test_compose_network_is_loopback_reachable_without_egress() -> None:
    """Docker never publishes ports for `internal: true` networks, which would make Bolt
    unreachable from the host. No-egress must instead come from disabling IP masquerade."""
    import yaml

    compose_path = Path(__file__).resolve().parents[2] / "docker" / "docker-compose.neo4j.yaml"
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))

    for svc_name in ("neo4j-ingest", "neo4j-serve"):
        svc = compose["services"][svc_name]
        assert svc["ports"], svc_name
        for port in svc["ports"]:
            assert str(port).startswith("127.0.0.1:"), (svc_name, port)
        for net_name in svc["networks"]:
            net = compose["networks"][net_name]
            assert not net.get("internal", False), (
                f"{net_name}: internal networks drop published ports"
            )
            opts = net.get("driver_opts", {})
            assert opts.get("com.docker.network.bridge.enable_ip_masquerade") == "false", (
                f"{net_name}: must disable masquerade so the container has no egress route"
            )


def test_build_image_needs_no_runtime_env(tmp_path: Path) -> None:
    """Image build must not go through compose interpolation: the compose file requires
    `${NEO4J_VOLUME_NAME:?}` / `${NEO4J_AUTH:?}`, which do not exist at build time."""
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_profiles_config(repo_root / "configs" / "neo4j_profiles.yaml")
    recorded: list[tuple[list[str], dict[str, str] | None]] = []

    def _runner(
        cmd: list[str], env: dict[str, str] | None, check: bool
    ) -> subprocess.CompletedProcess[str]:
        del check
        recorded.append((cmd, env))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    mgr = Neo4jContainerManager(
        compose_file=repo_root / "docker" / "docker-compose.neo4j.yaml",
        profiles_config=cfg,
        command_runner=_runner,
        env={},
    )
    mgr.build_image()

    assert len(recorded) == 1
    cmd, _env = recorded[0]
    assert cmd[:2] == ["docker", "build"]
    assert "compose" not in cmd
    assert cmd[cmd.index("-t") + 1] == Neo4jContainerManager.IMAGE_NAME
    dockerfile = Path(cmd[cmd.index("-f") + 1])
    assert dockerfile.name == "Dockerfile.neo4j-community" and dockerfile.is_file()
    assert Path(cmd[-1]) == dockerfile.parent


def test_cypherbench_ex_equal_matches_official_semantics() -> None:
    """Port of megagonlabs/cypherbench `metrics/execution_accuracy.py` (to_hashable+result_eq)."""
    import neo4j.time

    from witness_rag.ingest.parity_gate import cypherbench_ex_equal

    # Column permutation is free; row order is free without ORDER BY.
    assert cypherbench_ex_equal(
        [["Alice", 2], ["Bob", 1]], [[1, "Bob"], [2, "Alice"]], order_matters=False
    )
    # ...but matters when the gold query has ORDER BY.
    assert not cypherbench_ex_equal(
        [["Alice", 2], ["Bob", 1]], [["Bob", 1], ["Alice", 2]], order_matters=True
    )
    assert cypherbench_ex_equal(
        [["Alice", 2], ["Bob", 1]], [[2, "Alice"], [1, "Bob"]], order_matters=True
    )
    # Duplicates are counted (multiset), not collapsed.
    assert not cypherbench_ex_equal(
        [["a"], ["a"], ["b"]], [["a"], ["b"], ["b"]], order_matters=False
    )
    # Neo4j dates compare equal to their ISO string in answer_json; lists are order-free.
    assert cypherbench_ex_equal(
        [[neo4j.time.Date(2008, 11, 26), ["y", "x"]]],
        [["2008-11-26", ["x", "y"]]],
        order_matters=False,
    )
    # A column mapping must be a consistent permutation for all rows.
    assert not cypherbench_ex_equal([[1, 2], [3, 4]], [[1, 2], [4, 3]], order_matters=False)
    # Empty vs empty matches; empty vs non-empty and shape mismatches do not.
    assert cypherbench_ex_equal([], [], order_matters=False)
    assert not cypherbench_ex_equal([], [["x"]], order_matters=False)
    assert not cypherbench_ex_equal([["x", 1]], [["x"]], order_matters=False)
    # int/float numerically equal values hash equal (as in Python / the official code).
    assert cypherbench_ex_equal([[25000]], [[25000.0]], order_matters=False)


def test_parity_gate_uses_answer_rows_and_fails_closed_without_reference() -> None:
    class _Exec:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        def run_read(
            self, cypher: str, params: Mapping[str, Any] | None = None
        ) -> list[dict[str, Any]]:
            return self.rows

    gold = "MATCH (n:A) RETURN n.name, n.cnt"
    with_ref = CypherBenchQuestion(
        "q1", "terrorist_attack", "Q?", gold, "train", answer_rows=(("x", 1),)
    )
    ok = run_cypherbench_dev_parity(
        "terrorist_attack", [with_ref], _Exec([{"n.name": "x", "n.cnt": 1}])
    )
    assert ok.passed_gate and ok.passed == 1

    wrong = run_cypherbench_dev_parity(
        "terrorist_attack", [with_ref], _Exec([{"n.name": "x", "n.cnt": 2}])
    )
    assert not wrong.passed_gate
    assert wrong.failures[0].error_type == "ex_mismatch"

    # A query that merely executes without a reference result proves nothing about parity.
    no_ref = CypherBenchQuestion("q2", "terrorist_attack", "Q?", gold, "train")
    missing = run_cypherbench_dev_parity("terrorist_attack", [no_ref], _Exec([{"a": 1}]))
    assert not missing.passed_gate
    assert missing.failures[0].error_type == "missing_reference"

    blind = run_cypherbench_blind_test_parity("politics", [no_ref], _Exec([{"a": 1}]))
    assert not blind.passed_gate and blind.failed == 1


def test_dev_parity_report_failure_breakdown() -> None:
    from witness_rag.ingest.parity_gate import DevParityFailure, DevParityReport

    rep = DevParityReport(
        graph_name="g",
        total=3,
        passed=1,
        failed=2,
        failures=(
            DevParityFailure("a", "ex_mismatch", "x"),
            DevParityFailure("b", "execution_error", "y"),
        ),
    )
    assert rep.failure_breakdown() == {"ex_mismatch": 1, "execution_error": 1}


def test_ingest_cli_refuses_cypherbench_without_questions(tmp_path: Path) -> None:
    """Without gold questions the parity gate cannot run, so the volume must not be sealed."""
    import importlib.util

    repo_root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "ingest_graph_cli", repo_root / "scripts" / "ingest_graph.py"
    )
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    kg = tmp_path / "kg.json"
    kg.write_text(json.dumps({"entities": [], "relations": []}))
    with pytest.raises(SystemExit, match="--qa-path"):
        cli.main(
            [
                "--graph", "cypherbench_terrorist_attack",
                "--profiles", str(repo_root / "configs" / "neo4j_profiles.yaml"),
                "--input-dir", str(kg),
                "--artifacts-dir", str(tmp_path / "out"),
                "--embedder", "hash_test",
                "--skip-docker",
            ]
        )


class _TieExec:
    """Serves the gold query (DB storage order) and the sort-key-augmented verification query."""

    def __init__(self, ordered: list[tuple[str, Any]]) -> None:
        self.ordered = ordered  # (name, sort_key) in this DB's ORDER BY result order
        self.queries: list[str] = []

    def run_read(
        self, cypher: str, params: Mapping[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        self.queries.append(cypher)
        if "__parity_sort_key" in cypher:
            assert "LIMIT" not in cypher and "ORDER BY" not in cypher
            return [{"n.name": n, "__parity_sort_key": k} for n, k in self.ordered]
        rows = [{"n.name": n} for n, _ in self.ordered]
        return rows[:1] if "LIMIT 1" in cypher else rows


def test_parity_order_by_ties_are_verified_not_ignored() -> None:
    """Gold ORDER BY on tied/null keys has no defined order between ties; the gate must prove
    the reference is *a* valid ordering on this DB (same key sequence), not skip the check."""
    # DESC puts nulls first in Cypher; 'b' and 'c' tie on null, 'd' and 'e' tie on 1.
    db = [("c", None), ("b", None), ("e", 1), ("d", 1), ("a", 0)]
    exec_ = _TieExec(db)
    gold_full = "MATCH (n:A) WITH DISTINCT n RETURN n.name ORDER BY n.deaths DESC"
    gold_top1 = gold_full + " LIMIT 1"

    def _q(qid: str, gold: str, answer: tuple[tuple[Any, ...], ...]) -> CypherBenchQuestion:
        return CypherBenchQuestion(qid, "g", "?", gold, "train", answer_rows=answer)

    questions = [
        # Same rows, different order only inside tie groups -> tie-equivalent.
        _q("full_ok", gold_full, (("b",), ("c",), ("d",), ("e",), ("a",))),
        # LIMIT 1 picks the other row of the leading null tie group -> tie-equivalent.
        _q("top1_ok", gold_top1, (("b",),)),
    ]
    rep = run_cypherbench_dev_parity("g", questions, exec_)
    assert rep.passed_gate, rep.failures
    assert rep.tie_equivalent == 2

    bad = [
        # Order violates the key sequence (non-tied rows swapped) -> real mismatch.
        _q("full_bad", gold_full, (("b",), ("c",), ("a",), ("d",), ("e",))),
        # Reference top-1 is not in the leading tie group -> real mismatch.
        _q("top1_bad", gold_top1, (("d",),)),
        # Reference contains a row that does not exist on this DB -> real mismatch.
        _q("top1_missing", gold_top1, (("zzz",),)),
    ]
    rep_bad = run_cypherbench_dev_parity("g", bad, _TieExec(db))
    assert rep_bad.passed == 0 and rep_bad.tie_equivalent == 0
    assert {f.error_type for f in rep_bad.failures} == {"ex_mismatch"}

    blind = run_cypherbench_blind_test_parity("g", questions, _TieExec(db))
    assert blind.passed_gate and blind.tie_equivalent == 2


def test_dataset_pins_are_full_commit_shas() -> None:
    """`main` is a moving branch, not a pin: reproducibility needs a 40-hex commit SHA."""
    from pydantic import ValidationError

    from witness_rag.infra.container_manager import DatasetPinConfig

    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_profiles_config(repo_root / "configs" / "neo4j_profiles.yaml")
    for src in cfg.datasets.values():
        assert re.fullmatch(r"[0-9a-f]{40}", src.pinned_commit_sha), src
    with pytest.raises(ValidationError):
        DatasetPinConfig(hf_repo_id="x/y", pinned_commit_sha="main", domain_id_property="eid")


def _write_real_stark_qa_layout(qa_root: Path) -> None:
    """Mirror HF `snap-stanford/stark` layout: qa/<ds>/stark_qa/*.csv + qa/<ds>/split/*.index."""
    (qa_root / "stark_qa").mkdir(parents=True)
    (qa_root / "split").mkdir()
    (qa_root / "stark_qa" / "stark_qa.csv").write_text(
        "id,query,answer_ids\n"
        '0,"drug for strongyloidiasis targeting CYP3A4","[1]"\n'
        '1,"q one","[0]"\n'
        '2,"q two","[0, 1]"\n'
        '3,"q three","[1]"\n',
        encoding="utf-8",
    )
    (qa_root / "stark_qa" / "stark_qa_human_generated_eval.csv").write_text(
        'id,query,answer_ids\n0,"human question","[1]"\n', encoding="utf-8"
    )
    (qa_root / "split" / "train.index").write_text("1\n2\n")
    (qa_root / "split" / "val.index").write_text("0\n")
    (qa_root / "split" / "test.index").write_text("3\n")
    (qa_root / "split" / "test-0.1.index").write_text("3\n")


def _write_prime_like_processed(proc: Path) -> None:
    proc.mkdir(parents=True)
    torch.save(torch.tensor([[0, 1], [1, 0]], dtype=torch.long), proc / "edge_index.pt")
    torch.save(torch.tensor([0, 1], dtype=torch.long), proc / "node_types.pt")
    torch.save(torch.tensor([0, 0], dtype=torch.long), proc / "edge_types.pt")
    node_info = {
        0: {
            "id": "1576",
            "type": "gene/protein",
            "name": "CYP3A4",
            "source": "NCBI",
            "details": {
                "query": "CYP3A4",
                "_id": "1576",
                "_score": 17.9,
                "alias": ["CP33", "CYP3A3", "HLP"],
                "summary": "This gene encodes a member of the cytochrome P450 superfamily.",
                "group_id_bert": float("nan"),
            },
        },
        1: {
            "id": "DB00602",
            "type": "drug",
            "name": "Ivermectin",
            "source": "DrugBank",
            "details": {
                "description": "Ivermectin is a broad-spectrum anti-parasite medication.",
                "indication": "Treatment of strongyloidiasis of the intestinal tract.",
            },
        },
    }
    (proc / "node_info.pkl").write_bytes(pickle.dumps(node_info))
    (proc / "node_type_dict.pkl").write_bytes(pickle.dumps({0: "gene/protein", 1: "drug"}))
    (proc / "edge_type_dict.pkl").write_bytes(pickle.dumps({0: "target"}))


def test_stark_loader_uses_official_split_index_files(tmp_path: Path) -> None:
    proc = tmp_path / "processed"
    _write_prime_like_processed(proc)
    qa_root = tmp_path / "qa" / "prime"
    _write_real_stark_qa_layout(qa_root)

    loaded = load_stark_from_dir("prime", proc, dataset_commit_sha="sha", qa_dir=qa_root)
    by_split = {k: [r.query_id for r in v] for k, v in loaded.qa_records.items()}
    assert by_split == {
        "train": ["1", "2"],
        "val": ["0"],
        "test": ["3"],
        "test-0.1": ["3"],
        # Human-generated ids restart at 0, so they are namespaced to avoid collisions.
        "human_generated_eval": ["human:0"],
    }
    assert loaded.qa_records["train"][1].answer_ids == (0, 1)
    assert all(r.split == "val" for r in loaded.qa_records["val"])


def test_stark_loader_rejects_split_ids_missing_from_qa_csv(tmp_path: Path) -> None:
    proc = tmp_path / "processed"
    _write_prime_like_processed(proc)
    qa_root = tmp_path / "qa" / "prime"
    _write_real_stark_qa_layout(qa_root)
    (qa_root / "split" / "val.index").write_text("0\n999\n")
    with pytest.raises(ValueError, match="999"):
        load_stark_from_dir("prime", proc, dataset_commit_sha="sha", qa_dir=qa_root)


def test_stark_loader_flattens_details_dict_into_texts(tmp_path: Path) -> None:
    """PRIME keeps most text in a nested `details` dict (aliases, descriptions, indications)."""
    proc = tmp_path / "processed"
    _write_prime_like_processed(proc)
    loaded = load_stark_from_dir("prime", proc, dataset_commit_sha="sha")
    gene, drug = loaded.graph.nodes
    # Aliases are identity signals (anchor search by synonym).
    assert "CYP3A4" in gene.identity_text and "CYP3A3" in gene.identity_text
    assert "cytochrome P450" in gene.context_text
    # Lookup bookkeeping and NaN never leak into indexed text.
    for junk in ("_score", "_id", "17.9", "nan", "query:"):
        assert junk not in gene.context_text, junk
    assert "strongyloidiasis" in drug.context_text
    assert "anti-parasite" in drug.context_text


def test_stark_details_put_descriptive_keys_before_codes(tmp_path: Path) -> None:
    """Real PRIME drugs carry many `atc_*` codes that sort before `description`; the bounded
    context window must keep the descriptive fields first."""
    proc = tmp_path / "processed"
    _write_prime_like_processed(proc)
    info = pickle.loads((proc / "node_info.pkl").read_bytes())
    info[1]["details"].update({f"atc_{i}": "x" * 400 for i in range(1, 6)})
    (proc / "node_info.pkl").write_bytes(pickle.dumps(info))
    drug = load_stark_from_dir("prime", proc, dataset_commit_sha="sha").graph.nodes[1]
    assert drug.context_text.startswith("description: Ivermectin")
    assert drug.context_text.index("indication") < drug.context_text.index("atc_1")


class _FulltextExec:
    """Fake Neo4j: answer nodes exist; fulltext returns only nodes listed in `hits`."""

    def __init__(self, hits: dict[str, set[int]]) -> None:
        self.hits = hits  # index name -> node_idx values the index can find

    def run_read(
        self, cypher: str, params: Mapping[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        p = dict(params or {})
        if "is_candidate" in cypher:
            return [{"node_idx": i, "element_id": f"4:db:{i}"} for i in p["ids"]]
        if "identity_text AS identity_text" in cypher:
            return [
                {"node_idx": i, "identity_text": f"Name{i} | SRC", "context_text": f"ctx words {i}"}
                for i in p["ids"]
            ]
        for index in ("ft_identity", "ft_context"):
            if index in cypher:
                found = p["target"] in self.hits[index]
                return [{"found": found}]
        raise AssertionError(cypher)


def test_stark_sanity_fulltext_must_find_answer_nodes_by_their_own_text() -> None:
    qa = [StarkQARecord("q1", "?", (0, 1), "val")]
    ok = run_stark_sanity_gate(
        "stark_prime", qa, _FulltextExec({"ft_identity": {0, 1}, "ft_context": {0, 1}})
    )
    assert ok.passed_gate and ok.fulltext_identity_ok and ok.fulltext_context_ok

    # An index that answers queries but cannot find the nodes it should index must fail.
    broken = run_stark_sanity_gate(
        "stark_prime", qa, _FulltextExec({"ft_identity": {0, 1}, "ft_context": set()})
    )
    assert broken.fulltext_identity_ok and not broken.fulltext_context_ok
    assert not broken.passed_gate


def test_fetch_element_id_mappings_streams_once_and_rejects_duplicates() -> None:
    """SKIP/LIMIT without ORDER BY has no stable order, so pages can skip or repeat nodes."""
    rows = [
        {"did": 0, "eid": "4:x:0", "lbls": ["drug"]},
        {"did": 1, "eid": "4:x:1", "lbls": ["disease"]},
    ]
    queries: list[str] = []

    class _Session:
        def __enter__(self) -> _Session:
            return self

        def __exit__(self, *a: object) -> None:
            return None

        def run(self, q: str, params: Any = None) -> Any:
            queries.append(q)
            return iter(rows)

    class _Driver:
        def session(self, **_k: Any) -> _Session:
            return _Session()

    got = Neo4jContainerManager.fetch_element_id_mappings(
        _Driver(), domain_id_property="node_idx"  # type: ignore[arg-type]
    )
    assert got == [(0, "4:x:0", ("drug",)), (1, "4:x:1", ("disease",))]
    assert len(queries) == 1 and "SKIP" not in queries[0]

    rows.append({"did": 1, "eid": "4:x:9", "lbls": ["disease"]})
    with pytest.raises(ValueError, match="Duplicate"):
        Neo4jContainerManager.fetch_element_id_mappings(
            _Driver(), domain_id_property="node_idx"  # type: ignore[arg-type]
        )


def test_qwen3_embedder_bounds_sequence_length_and_uses_fp16_on_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default Qwen3-Embedding max_seq_length (32k) in fp32 OOMs a 16 GiB GPU at ingest."""
    import sys
    import types

    from witness_rag.vector.faiss_mmap import Qwen3Embedder

    created: list[dict[str, Any]] = []

    class _FakeST:
        def __init__(self, model_id: str, device: str, **kwargs: Any) -> None:
            created.append({"device": device, **kwargs})
            self.max_seq_length = 32768

    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.SentenceTransformer = _FakeST  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)

    gpu = Qwen3Embedder(device="cuda")._load()
    assert gpu.max_seq_length == 512
    assert created[-1]["model_kwargs"]["torch_dtype"] == torch.float16

    cpu = Qwen3Embedder(device="cpu")._load()
    assert cpu.max_seq_length == 512
    assert "model_kwargs" not in created[-1]  # CPU stays fp32


def test_stark_sanity_fulltext_check_is_not_rank_limited() -> None:
    """Boilerplate phrases ("This gene encodes a protein") match thousands of nodes; the gate
    checks index membership, so a top-k cap would report healthy indexes as broken."""

    class _CrowdedExec(_FulltextExec):
        def run_read(
            self, cypher: str, params: Mapping[str, Any] | None = None
        ) -> list[dict[str, Any]]:
            if ("ft_identity" in cypher or "ft_context" in cypher) and "limit" in cypher:
                return [{"found": False}]  # target crowded out of the capped top-k
            return super().run_read(cypher, params)

    qa = [StarkQARecord("q1", "?", (0, 1), "val")]
    rep = run_stark_sanity_gate(
        "stark_prime", qa, _CrowdedExec({"ft_identity": {0, 1}, "ft_context": {0, 1}})
    )
    assert rep.fulltext_identity_ok and rep.fulltext_context_ok


def test_schema_profile_records_property_catalog_and_registry_uses_it() -> None:
    """Without a property catalog the agent guesses names (e.g. `canonical_name`) and the
    registry cannot suggest the real one."""
    from witness_rag.contracts.clauses import GraphManifest
    from witness_rag.neo4j.schema_registry import SchemaRepairError, SchemaSymbolRegistry

    profile = profile_normalized_graph(_build_sample_graph())
    assert profile.node_properties["Person"]["birth_date"] == PropertyType.DATE.value
    assert profile.node_properties["Person"]["tags"] == PropertyType.LIST_STR.value
    assert profile.node_properties["Person"]["name"] == PropertyType.STR.value

    manifest = GraphManifest(
        db_snapshot_id="s", db_uuid="u", schema_hash=compute_schema_hash(profile),
        embedding_model_id="m", embedding_dim=4, dataset_commit_sha="c",
        schema_profile=profile, domain_id_property="eid",
    )
    reg = SchemaSymbolRegistry.from_manifest(manifest)
    assert reg.resolve_property("name", label="Person") == "name"
    with pytest.raises(SchemaRepairError) as exc_info:
        reg.resolve_property("full_name", label="Person")
    assert "name" in exc_info.value.suggestions
    assert "birth_date" in reg.render_schema_summary()
