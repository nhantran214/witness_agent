"""Round 11 G1 + G2: graph evidence for the ranked answers of Regime B.

STaRK questions name entities ("a drug for asthma that targets IL5"). The answer is usually
directly connected to those nodes, yet the ranking LLM often puts a less connected candidate
first. After the LLM's ranking, `GraphEvidenceReranker` re-sorts the first K candidates by the
number of question names each one has an edge to; equal counts keep the LLM's order. It uses the
question text and the graph only, needs no LLM call, and every reordering is backed by edges
that go into the artifact (`WitnessArtifact.graph_evidence`), apart from the minimal witness.

G2 (optional) then looks for the one node of the answer type that is connected to at least two
names and to more names than the first answer, and puts it first. Such a node met no clause of
the plan, so its clause mask is all False and the answer is reported as relaxed.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol

from witness_rag.contracts.graph_evidence import GraphCandidate
from witness_rag.contracts.witness import EvidenceEdge, RankedCandidate, WitnessSubgraph

_MAX_NAME_WORDS = 12
_MIN_NAME_CHARS = 3
# A one-word name must be this long or contain a digit ("p53"), else common words match nodes.
_MIN_SINGLE_WORD_CHARS = 4
# G2: a name with more distinct neighbours than this says little about any one of them.
HUB_CAP = 5_000


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _usable(phrase: str, n_words: int) -> bool:
    return (
        n_words > 1
        or len(phrase) >= _MIN_SINGLE_WORD_CHARS
        or any(ch.isdigit() for ch in phrase)
    )


class MentionIndex:
    """Lower-cased, punctuation-free node name -> element ids of the nodes that carry it."""

    def __init__(self, by_name: Mapping[str, Sequence[str]]) -> None:
        self._by_name = by_name

    @classmethod
    def from_rows(cls, rows: Iterable[tuple[str, str]]) -> MentionIndex:
        """Build from (element_id, name) rows."""
        by_name: dict[str, list[str]] = {}
        for element_id, name in rows:
            if not isinstance(name, str):
                continue
            key = " ".join(_words(name))
            if len(key) >= _MIN_NAME_CHARS:
                by_name.setdefault(key, []).append(element_id)
        return cls(by_name)

    def find(self, question: str) -> dict[str, str]:
        """element_id -> matched name, longest phrase first, without overlaps.

        A phrase also matches without its final "s". Nodes that share a name map to the same
        string, so they count as one name.
        """
        words = _words(question)
        used = [False] * len(words)
        out: dict[str, str] = {}
        for size in range(min(_MAX_NAME_WORDS, len(words)), 0, -1):
            for start in range(len(words) - size + 1):
                if any(used[start : start + size]):
                    continue
                phrase = " ".join(words[start : start + size])
                for key in (phrase, phrase.removesuffix("s")):
                    if key in self._by_name and _usable(key, size):
                        out.update(dict.fromkeys(self._by_name[key], key))
                        used[start : start + size] = [True] * size
                        break
        return out


_INDEXES: dict[str, MentionIndex] = {}
_INDEX_LOCK = threading.Lock()


def mention_index_for(client: Any, labels: Sequence[str]) -> MentionIndex:
    """The graph's MentionIndex, read once per snapshot and process (workers share it)."""
    key = client.manifest.db_snapshot_id
    with _INDEX_LOCK:
        index = _INDEXES.get(key)
        if index is None:
            rows = client.name_index(list(labels))
            index = MentionIndex.from_rows((eid, name) for name, eid, _, _ in rows)
            _INDEXES[key] = index
        return index


def rerank_by_evidence(
    ranked: tuple[RankedCandidate, ...],
    evidence: Mapping[str, Sequence[EvidenceEdge]],
    k: int,
) -> tuple[RankedCandidate, ...]:
    """Stable sort of the first k candidates by distinct names in `evidence`; ranks renumbered."""

    def names(cand: RankedCandidate) -> int:
        return len({e.mention for e in evidence.get(cand.element_id, ())})

    order = [*sorted(ranked[:k], key=names, reverse=True), *ranked[k:]]
    return tuple(
        c if c.rank == i else c.model_copy(update={"rank": i}) for i, c in enumerate(order, 1)
    )


class EdgeLookup(Protocol):
    """`ReadOnlyNeo4jClient.edges_between`."""

    def __call__(
        self, left: Sequence[str], right: Sequence[str], *, limit: int
    ) -> list[tuple[str, str, str, str]]: ...


class NeighbourLookup(Protocol):
    """`ReadOnlyNeo4jClient.common_neighbours`: the two best candidates, best first."""

    def __call__(
        self, mentions: Mapping[str, str], labels: Sequence[str], *, hub_cap: int
    ) -> list[GraphCandidate]: ...


class GraphEvidenceReranker:
    """`post_rank` hook of the Regime B closure: one bounded read, then `rerank_by_evidence`.

    A failed read keeps the ranking as it was and is reported in `note`.
    """

    def __init__(
        self,
        mentions: Mapping[str, str],
        edges_between: EdgeLookup,
        *,
        k: int,
        common_neighbours: NeighbourLookup | None = None,
    ) -> None:
        self._mentions = mentions
        self._edges_between = edges_between
        self._k = k
        self._common_neighbours = common_neighbours
        self._evidence: dict[str, list[EvidenceEdge]] = {}
        self.note: str | None = None

    def evidence_for(self, element_id: str) -> tuple[EvidenceEdge, ...]:
        """Edges between this candidate and the names of the question."""
        return tuple(self._evidence.get(element_id, ()))

    def __call__(self, ranked: tuple[RankedCandidate, ...]) -> tuple[RankedCandidate, ...]:
        if not ranked or not self._mentions:
            return ranked
        head = [c.element_id for c in ranked[: self._k]]
        named = sorted(self._mentions)
        try:
            rows = self._edges_between(head, named, limit=len(head) * len(named))
        except Exception as exc:  # noqa: BLE001 - evidence is optional; the LLM order stands
            self.note = f"GRAPH_EVIDENCE_ERROR: {type(exc).__name__}: {exc}"[:300]
            return ranked
        for cand, node, rel_type, edge_id in rows:
            if cand != node:
                self._evidence.setdefault(cand, []).append(
                    EvidenceEdge(
                        mention=self._mentions[node],
                        mention_element_id=node,
                        rel_type=rel_type,
                        edge_id=edge_id,
                    )
                )
        out = rerank_by_evidence(ranked, self._evidence, self._k)
        top = out[0].element_id
        if top != head[0]:
            self.note = (
                f"GRAPH_EVIDENCE: rank {head.index(top) + 1} -> 1 ({self._names(top)} names)"
            )
        if self._common_neighbours is None or len(set(self._mentions.values())) < 2:
            return out
        labels = next(
            (n.labels for n in ranked[0].witness_slice.nodes if n.element_id == head[0]), ()
        )
        if not labels:
            return out
        try:
            found = self._common_neighbours(self._mentions, labels, hub_cap=HUB_CAP)
        except Exception as exc:  # noqa: BLE001 - as above
            self.note = f"GRAPH_EVIDENCE_ERROR: {type(exc).__name__}: {exc}"[:300]
            return out
        return self._promote(out, found)

    def _names(self, element_id: str) -> int:
        return len({e.mention for e in self._evidence.get(element_id, ())})

    def _promote(
        self, ranked: tuple[RankedCandidate, ...], found: Sequence[GraphCandidate]
    ) -> tuple[RankedCandidate, ...]:
        """Put the single best-connected node first if it beats the current first answer."""
        if not found:
            return ranked
        best, n = found[0], found[0].names()
        if n < 2 or n <= self._names(ranked[0].element_id):
            return ranked
        if len(found) > 1 and found[1].names() == n:
            return ranked
        eid = best.node.element_id
        self._evidence[eid] = [
            EvidenceEdge(
                mention=ln.mention,
                mention_element_id=ln.node.element_id,
                rel_type=ln.edge.rel_type,
                edge_id=ln.edge.edge_id,
            )
            for ln in best.links
        ]
        known = next((c for c in ranked if c.element_id == eid), None)
        if known is not None:
            self.note = f"GRAPH_CANDIDATE: rank {known.rank} -> 1 ({n} names)"
        else:
            self.note = f"GRAPH_CANDIDATE: +1 node ranks first ({n} names)"
        first = known or self._new_candidate(best, ranked[0])
        rest = [c for c in ranked if c.element_id != eid]
        return tuple(c.model_copy(update={"rank": i}) for i, c in enumerate([first, *rest], 1))

    @staticmethod
    def _new_candidate(found: GraphCandidate, first: RankedCandidate) -> RankedCandidate:
        """A candidate whose witness is one edge per name; it satisfies no clause of the plan."""
        one_per_name = {ln.mention: ln for ln in reversed(found.links)}
        links = sorted(one_per_name.values(), key=lambda ln: ln.edge.edge_id)
        return RankedCandidate(
            domain_id=found.node.domain_id,
            element_id=found.node.element_id,
            score=first.score,
            rank=1,
            witness_slice=WitnessSubgraph(
                nodes=(found.node, *(ln.node for ln in links)),
                edges=tuple(ln.edge for ln in links),
            ),
            clause_satisfaction_mask=dict.fromkeys(first.clause_satisfaction_mask, False),
        )
