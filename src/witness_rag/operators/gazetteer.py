"""Verbatim entity-name gazetteer for Regime B anchors (Round 6, docs/round6_notes.md §0.2).

On STaRK val, 58% of the runs that never reach a gold answer searched no anchor adjacent to
it, while 37.5% of them have a gold neighbour whose name is written verbatim in the question
(docs/round4_notes.md §9). The gazetteer finds those names deterministically: the question's
token n-grams are looked up in an index of every node name (loaded once per graph with a
read-only query), keeping the longest non-nested matches.

- Names are compared on folded word tokens (`pyropoikilocytosis, hereditary` matches
  'pyropoikilocytosis hereditary').
- A one-token name that the graph writes with capitals (gene symbols such as `CAT`, `REST`) must
  appear in the question with the same spelling, so English words do not match symbols.
- Generic words (label names, 'disease', 'protein', ...) are ignored, and so are names shorter
  than 4 characters, except 3-character symbols ('TNF', 'RB1').
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from witness_rag.contracts.clauses import DomainId

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*")
_GENERIC = frozenset(
    """
    disease diseases disorder disorders syndrome syndromes condition conditions gene genes
    protein proteins drug drugs medication medications pathway pathways phenotype phenotypes
    anatomy exposure exposures cell cells effect effects symptom symptoms treatment treatments
    therapy human humans function functions process processes component components binding
    activity expression development regulation response pain tissue tissues body type form
    """.split()  # noqa: SIM905
)
MAX_NAME_TOKENS = 10
MIN_NAME_CHARS = 4
# Symbol-like one-token names ('TNF', 'RB1') match case-sensitively, so 3 characters suffice.
MIN_SYMBOL_CHARS = 3


def _fold_tokens(text: str) -> list[str]:
    return [t.casefold() for t in _TOKEN_RE.findall(text)]


@dataclass(frozen=True)
class GazetteerEntry:
    name: str
    element_id: str
    domain_id: DomainId
    label: str


@dataclass(frozen=True)
class GazetteerHit:
    entry: GazetteerEntry
    surface: str
    start: int  # token span in the question
    end: int


class NameGazetteer:
    """Folded-name index over (name, element_id, domain_id, label) rows."""

    def __init__(
        self,
        rows: Iterable[tuple[str, str, DomainId, str]],
        *,
        extra_generic: Iterable[str] = (),
    ) -> None:
        self._index: dict[str, list[GazetteerEntry]] = {}
        generic = set(_GENERIC) | {w.casefold() for w in extra_generic}
        for name, element_id, domain_id, label in rows:
            if not isinstance(name, str):
                continue
            toks = _fold_tokens(name)
            if not toks or len(toks) > MAX_NAME_TOKENS:
                continue
            key = " ".join(toks)
            symbol = len(toks) == 1 and any(c.isupper() or c.isdigit() for c in name)
            if key in generic or len(key) < (MIN_SYMBOL_CHARS if symbol else MIN_NAME_CHARS):
                continue
            self._index.setdefault(key, []).append(
                GazetteerEntry(name=name, element_id=element_id, domain_id=domain_id, label=label)
            )

    def __len__(self) -> int:
        return len(self._index)

    def match(self, question: str) -> list[GazetteerHit]:
        """Longest non-nested verbatim name matches, in question order."""
        surface = _TOKEN_RE.findall(question)
        folded = [t.casefold() for t in surface]
        spans: list[tuple[int, int, list[GazetteerEntry]]] = []
        for i in range(len(folded)):
            for j in range(min(len(folded), i + MAX_NAME_TOKENS), i, -1):
                entries = self._index.get(" ".join(folded[i:j]))
                if not entries:
                    continue
                text = " ".join(surface[i:j])
                kept = [e for e in entries if self._case_ok(e.name, text)]
                if kept:
                    spans.append((i, j, kept))
                    break
        out: list[GazetteerHit] = []
        for i, j, entries in spans:
            if any(a <= i and j <= b and (b - a) > (j - i) for a, b, _ in spans):
                continue  # nested in a longer match
            text = " ".join(surface[i:j])
            out.extend(GazetteerHit(entry=e, surface=text, start=i, end=j) for e in entries)
        return out

    @staticmethod
    def _case_ok(name: str, text: str) -> bool:
        toks = _TOKEN_RE.findall(name)
        if len(toks) == 1 and any(c.isupper() for c in name):
            return bool(toks[0] == text)
        return True


def build_gazetteer(
    rows: Sequence[tuple[str, str, DomainId, str]], labels: Iterable[str]
) -> NameGazetteer:
    """Gazetteer whose generic words also include the graph's label names ('gene_protein')."""
    extra: set[str] = set()
    for label in labels:
        words = _fold_tokens(label.replace("_", " "))
        extra.add(" ".join(words))
        extra.update(words)
    return NameGazetteer(rows, extra_generic=extra)
