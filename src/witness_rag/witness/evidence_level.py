"""The evidence level of an artifact: how far its answer is supported, by its own record.

It says nothing about whether the query, or the ranking, was the right reading of the question.
"""

from __future__ import annotations

from witness_rag.contracts.proof import EvidenceLevel
from witness_rag.contracts.witness import Regime, WitnessArtifact
from witness_rag.witness.checker import check_answer, check_cover, check_proof

_NAMES_A_NODE = ("PATH", "MISSING", "SELF")


def table_evidence_level(artifact: WitnessArtifact) -> EvidenceLevel:
    """EXACT_TABLE: what the stand-alone checker accepts of the recorded proof."""
    proof = artifact.answer_proof
    if proof is None:
        return EvidenceLevel.NONE
    report = check_proof(proof)
    agg = artifact.clause_proofs.aggregate_results
    unsupported = check_answer(proof, agg.rows if agg is not None else ())
    if report.ok and not unsupported and not report.cut:
        return EvidenceLevel.PROVEN if proof.rows else EvidenceLevel.EMPTY
    return EvidenceLevel.PARTIAL if report.proven_rows else EvidenceLevel.NONE


def ranked_evidence_level(artifact: WitnessArtifact) -> EvidenceLevel:
    """RANKED_ENTITIES: how many of the clauses that name a node have a path to it.

    COVERED also needs every entity the question names to be resolved to one node, and no HARD
    clause that a path cannot show (an absence, an order).
    """
    cover = artifact.answer_cover
    if cover is None or check_cover(cover):
        return EvidenceLevel.NONE
    named = [c.status == "PATH" for c in cover.clauses if c.status in _NAMES_A_NODE]
    settled = all(
        c.candidates == 1 if c.status in _NAMES_A_NODE
        else c.status == "UNANCHORED" and not c.names_entity
        for c in cover.clauses
    )
    if not named:
        return EvidenceLevel.TEXT_ONLY
    if all(named) and settled:
        return EvidenceLevel.COVERED
    return EvidenceLevel.PARTIAL if any(named) else EvidenceLevel.NONE


def with_evidence_level(artifact: WitnessArtifact) -> WitnessArtifact:
    level = (
        table_evidence_level(artifact)
        if artifact.regime == Regime.REGIME_A else ranked_evidence_level(artifact)
    )
    return artifact.model_copy(update={"evidence_level": level})
