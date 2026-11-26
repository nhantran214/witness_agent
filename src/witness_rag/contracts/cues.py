"""Lexical cues shared by the clause planner and the verifier (no agent/witness imports)."""

from __future__ import annotations

import re

# Aggregation / ordering semantics. An AGGREGATION_ORDER clause without any of these only
# restates what to return ("Names and death tolls of attacks that ..."), and a question
# without any of them asks for no aggregate.
_AGGREGATION_SIGNAL_RE = re.compile(
    r"\b(?:count\w*|how many|number of|amount|average|mean|median|sum|total|max\w*|min\w*|"
    r"most|least|fewest|fewer|more|less|greater|smaller|larger|higher|lower|highest|lowest|"
    r"largest|smallest|biggest|oldest|youngest|earliest|latest|newest|top|rank\w*|sort\w*|"
    r"order\w*|ascending|descending|compar\w*|difference|differ\w*|per|each)\b",
    re.IGNORECASE,
)


def has_aggregation_cue(text: str) -> bool:
    """True when the text asks for counting, an aggregate, a comparison or an ordering."""
    return _AGGREGATION_SIGNAL_RE.search(text or "") is not None
