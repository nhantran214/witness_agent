"""Round 8b: the question's CypherBench MATCH shape, predicted from its clause plan.

Exemplars help when they share the question's MATCH shape and hurt when they do not (round 8
A/B: 3/3 same shape 23 won / 10 lost, 0/3 same 67 / 78; docs/round8_notes.md §3). The clause plan
exists before the first AGGREGATE_PROJECT turn, so the shape costs no LLM call. Offline (dev,
unseen questions) the classifier picks the gold shape for ~82% of questions (§4).
A small scikit-learn model: no LLM weights are trained.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from witness_rag.contracts.clauses import ClauseType

FEATURES_VERSION = 1
_TYPES = list(ClauseType)
_CUES = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\bsame\b",
    r"\bboth\b",
    r"\beither\b|\bor\b",
    r"\bhow many\b|\bnumber of\b",
    r"\beach\b|\bper\b|\bfor every\b",
    r"\bmore\b|\bless\b|\bfewer\b|\bhigher\b|\blower\b|\bolder\b|\byounger\b|\bearlier\b|\blater\b",
    r"\btop\b|\bmost\b|\bhighest\b|\blowest\b|\blargest\b|\bsmallest\b",
    r"\bin (?:the year )?\d{4}\b|\bcurrently\b",
    r"\balso\b|\band\b.*\band\b",
    r"\bat least\b|\bany\b",
    r"\bdifference\b|\bhow much (?:older|more)",
))


def shape_features(question: str, clause_types: Sequence[ClauseType | str]) -> list[float]:
    """Clause-type counts, the clause count, then one 0/1 per question cue."""
    counts = Counter(ClauseType(t) for t in clause_types)
    return [
        *(float(counts.get(t, 0)) for t in _TYPES),
        float(len(clause_types)),
        *(1.0 if cue.search(question) else 0.0 for cue in _CUES),
    ]


class ShapeClassifier:
    """Gradient-boosted trees over `shape_features`; predict -> (shape, probability)."""

    def __init__(self, model: Any) -> None:
        self.model = model

    @classmethod
    def fit(
        cls,
        questions: Sequence[str],
        plans: Sequence[Sequence[ClauseType | str]],
        shapes: Sequence[str],
    ) -> ShapeClassifier:
        from sklearn.ensemble import GradientBoostingClassifier

        x = [shape_features(q, p) for q, p in zip(questions, plans, strict=True)]
        return cls(GradientBoostingClassifier(random_state=0).fit(x, list(shapes)))

    def predict(
        self, question: str, clause_types: Sequence[ClauseType | str]
    ) -> tuple[str, float]:
        proba = self.model.predict_proba([shape_features(question, clause_types)])[0]
        best = int(proba.argmax())
        return str(self.model.classes_[best]), float(proba[best])

    def save(self, path: Path) -> None:
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"features_version": FEATURES_VERSION, "model": self.model}, path)

    @classmethod
    def load(cls, path: Path) -> ShapeClassifier:
        import joblib

        blob = joblib.load(path)
        if blob.get("features_version") != FEATURES_VERSION:
            raise ValueError(f"{path}: features_version {blob.get('features_version')}")
        return cls(blob["model"])
