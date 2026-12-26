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


# Literals an attribute filter can be built from: numbers, dates, comparisons and negation.
# A question without any of them has no attribute filter to apply (except a bare category
# word), so an ATTRIBUTE_PREDICATE clause planned for it names an output column.
_ATTRIBUTE_LITERAL_RE = re.compile(
    r"\d|['\"]"
    r"|\b(?:january|february|march|april|may|june|july|august|september|october|november|"
    r"december)\b"
    r"|\b(?:more|less|fewer|greater|higher|lower|larger|smaller|older|younger|earlier|later)"
    r"\s+than\b"
    r"|\b(?:at least|at most|over|under|above|below|before|after|since|until|between|"
    r"exceed\w*|within|prior to)\b"
    r"|\b(?:not|no|never|without|except|excluding|other than|besides|neither|nor)\b|n't\b",
    re.IGNORECASE,
)


def has_attribute_literal_cue(text: str) -> bool:
    """True when the text carries a number, date, comparison or negation to filter on."""
    return _ATTRIBUTE_LITERAL_RE.search(text or "") is not None


# The question asks for distinct values ('unique genders', 'different nicknames'), not for
# one row per entity.
_DISTINCT_VALUE_RE = re.compile(r"\b(?:unique|distinct|different)\b", re.IGNORECASE)


def has_distinct_value_cue(text: str) -> bool:
    """True when the question asks for distinct values rather than one row per entity."""
    return _DISTINCT_VALUE_RE.search(text or "") is not None
