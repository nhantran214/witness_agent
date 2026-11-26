"""Value linking: exact node names quoted in an EXACT_TABLE question, with their labels.

Live (iter10), the 14B model put 'Norway' and 'semi-automatic pistol' on TerroristAttack.name
or a date property; telling it up front which label carries each quoted name removes that
guesswork without any extra model call.
"""

from __future__ import annotations

from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture
from witness_rag.contracts.clauses import OutputMode, QueryRequest
from witness_rag.llm.prompts import build_user_query_prompt
from witness_rag.operators.mention_linker import NameIndex

_ROWS = [
    ("Canada", ("Country",)),
    ("semi-automatic pistol", ("Weapon",)),
    ("pistol", ("Weapon",)),
    ("Georgia", ("Country",)),
    ("Georgia Guidestones", ("Target",)),
    ("bullet", ("Weapon",)),
    ("St. Sebastian's Church", ("Target",)),
    ("Weapon", ("Weapon",)),
    ("Leopold Cafe", ("Target",)),
]


def _index() -> NameIndex:
    return NameIndex.from_rows(_ROWS, schema_words=("Weapon", "Country", "Target"))


def _link(question: str) -> list[tuple[str, str, tuple[str, ...]]]:
    return [(m.span, m.value, m.labels) for m in _index().link(question)]


def test_links_exact_names_with_their_labels() -> None:
    assert _link(
        "What are the names of attacks that took place in Canada and involved the use of a "
        "semi-automatic pistol?"
    ) == [("Canada", "Canada", ("Country",)),
          ("semi-automatic pistol", "semi-automatic pistol", ("Weapon",))]


def test_prefers_the_longest_name_over_names_nested_in_it() -> None:
    assert _link("Which attacks targeted the Georgia Guidestones?") == [
        ("Georgia Guidestones", "Georgia Guidestones", ("Target",))]


def test_requires_word_boundaries() -> None:
    assert _link("Attacks with pistols, semi-pistol kits or bulletproof vests") == [
        ("pistols", "pistol", ("Weapon",))]


def test_matches_plurals_case_and_typographic_apostrophes() -> None:
    assert _link("How many attacks involved either bullets or LEOPOLD CAFE?") == [
        ("bullets", "bullet", ("Weapon",)), ("LEOPOLD CAFE", "Leopold Cafe", ("Target",))]
    assert _link("Who attacked St. Sebastian’s Church?") == [
        ("St. Sebastian’s Church", "St. Sebastian's Church", ("Target",))]


def test_ignores_schema_words() -> None:
    assert _link("Which weapon was used?") == []


def test_index_from_client_reads_names_per_label() -> None:
    bundle = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(bundle.graph, bundle.manifest)
    index = NameIndex.from_client(client, client.registry, client.compiler)
    linked = index.link("Which awards did projects led by Alice win, like BridgeAlpha?")
    assert [(m.value, m.labels) for m in linked] == [
        ("Alice", ("Person",)), ("BridgeAlpha", ("Project",))]


def test_prompt_lists_grounded_mentions() -> None:
    prompt = build_user_query_prompt(
        QueryRequest(query_id="q", query="Attacks in Canada with bullets?",
                     output_mode=OutputMode.EXACT_TABLE),
        compile_first=True,
        grounded_mentions=_index().link("Attacks in Canada with bullets?"),
    )
    assert "GROUNDED NAMES" in prompt
    assert "'Canada' -> Country.name = 'Canada'" in prompt
    assert "'bullets' -> Weapon.name = 'bullet'" in prompt
