"""STaRK-protocol document port (stark_qa 1.1.0 PrimeSKB.get_doc_info) and retrievers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from witness_rag.baselines.stark_protocol import (
    StarkPrimeDocuments,
    StarkProtocolIndex,
    StarkProtocolRetriever,
    build_protocol_index,
    compact_text,
)
from witness_rag.contracts.clauses import OutputMode, QueryRequest
from witness_rag.vector.faiss_mmap import DeterministicHashEmbedder

NODE_TYPE_DICT = {0: "drug", 1: "gene/protein", 2: "disease"}
EDGE_TYPE_DICT = {0: "ppi", 1: "target", 2: "indication"}


def _docs() -> StarkPrimeDocuments:
    node_info = {
        0: {"id": "DB1", "type": "drug", "name": "aspirin", "source": "DrugBank",
            "details": {"description": "pain relief", "drugbank_id": "DB1", "_x": 1,
                        "half_life": "nan", "mechanism": ""}},
        1: {"id": "G1", "type": "gene/protein", "name": "PTGS1", "source": "NCBI",
            "details": {"alias": ["COX1"], "genomic_pos": [{"chr": "9"}, {"chr": "X"}],
                        "interpro": {"desc": "COX family"},
                        "generif": [{"text": "a b"}, {"text": "c"}], "other": "z"}},
        2: {"id": "G2", "type": "gene/protein", "name": "PTGS2", "source": "NCBI",
            "details": {}},
        3: {"id": "D1", "type": "disease", "name": "headache", "source": "MONDO"},
    }
    # Undirected, with a duplicated edge (0-1 target) as in the released file.
    pairs = [(0, 1, 1), (0, 1, 1), (0, 2, 1), (1, 2, 0), (0, 3, 2)]
    src, dst, et = [], [], []
    for a, b, t in pairs:
        src += [a, b]
        dst += [b, a]
        et += [t, t]
    return StarkPrimeDocuments(
        node_info=node_info,
        node_types=np.array([0, 1, 1, 2]),
        node_type_dict=NODE_TYPE_DICT,
        edge_index=np.array([src, dst]),
        edge_types=np.array(et),
        edge_type_dict=EDGE_TYPE_DICT,
    )


def test_doc_info_without_relations_skips_ids_private_and_empty_details() -> None:
    assert _docs().get_doc_info(0) == (
        "- name: aspirin\n- type: drug\n- source: DrugBank\n"
        "- details:\n  - description: pain relief\n"
    )


def test_gene_protein_details_are_explained_and_flattened() -> None:
    assert _docs().get_doc_info(1) == (
        "- name: PTGS1\n- type: gene/protein\n- source: NCBI\n- details:\n"
        "  - alias (other gene names): ['COX1']\n"
        "  - genomic_pos (genomic position): {'chr': '9'}\n"
        "  - interpro (protein family and classification information): ['COX family']\n"
        "  - generif (PubMed text): a b; c\n"
        "  - other: z\n"
    )


def test_empty_details_block_is_dropped() -> None:
    assert _docs().get_doc_info(3) == "- name: headache\n- type: disease\n- source: MONDO\n"


def test_relations_grouped_by_edge_then_node_type_with_unique_neighbors() -> None:
    doc = _docs().get_doc_info(0, add_rel=True)
    assert doc.endswith(
        "- relations:"
        "\n  target: {gene/protein: (PTGS1, PTGS2),}"
        "\n  indication: {disease: (headache),}"
    )


def test_compact_matches_stark_compact_text() -> None:
    doc = _docs().get_doc_info(3, add_rel=True, compact=True)
    assert doc == compact_text(_docs().get_doc_info(3, add_rel=True))
    assert doc.startswith("name: headache. type: disease. source: MONDO. relations:")


def test_directed_edge_index_is_rejected() -> None:
    with pytest.raises(ValueError, match="undirected"):
        StarkPrimeDocuments(
            node_info={0: {"name": "a"}, 1: {"name": "b"}},
            node_types=np.array([0, 0]),
            node_type_dict={0: "drug"},
            edge_index=np.array([[0], [1]]),
            edge_types=np.array([0]),
            edge_type_dict={0: "ppi"},
        )


@pytest.fixture(scope="module")
def index(tmp_path_factory: pytest.TempPathFactory) -> StarkProtocolIndex:
    out: Path = tmp_path_factory.mktemp("stark_protocol")
    build_protocol_index(_docs(), out, embedder=DeterministicHashEmbedder(dim=16))
    return StarkProtocolIndex(out)


def _req(q: str) -> QueryRequest:
    return QueryRequest(query_id="q1", query=q, output_mode=OutputMode.RANKED_ENTITIES)


def test_bm25_ranks_the_matching_document_first(index: StarkProtocolIndex) -> None:
    r = StarkProtocolRetriever(index=index, method="bm25", db_snapshot_id="s")
    out = r.run(_req("which drug gives pain relief"), top_k=2)
    assert out.ranked_candidates[0] == 0
    assert out.baseline_name == "bm25"


def test_vss_and_hybrid_return_every_candidate_once(index: StarkProtocolIndex) -> None:
    emb = DeterministicHashEmbedder(dim=16)
    for method in ("vss", "hybrid_rag"):
        r = StarkProtocolRetriever(index=index, method=method, db_snapshot_id="s", embedder=emb)
        out = r.run(_req("headache"), top_k=4)
        assert sorted(out.ranked_candidates) == [0, 1, 2, 3]


def test_node_type_order_follows_python_set_iteration_like_stark() -> None:
    # Types 1 and 9 collide in an 8-slot set: iteration follows insertion (neighbor id) order.
    node_info = {i: {"name": f"n{i}", "type": "t"} for i in range(3)}
    docs = StarkPrimeDocuments(
        node_info=node_info,
        node_types=np.array([0, 9, 1]),
        node_type_dict={0: "t0", 1: "t1", 9: "t9"},
        edge_index=np.array([[0, 0, 1, 2], [1, 2, 0, 0]]),
        edge_types=np.array([0, 0, 0, 0]),
        edge_type_dict={0: "ppi"},
    )
    assert docs.get_rel_info(0) == "- relations:\n  ppi: {t9: (n1),t1: (n2),}"
