"""route() against a slow reference that tries every live subject, on generated subjects and histories."""

import random
import re
import subprocess
import sys
import textwrap
from collections.abc import Iterable

import pytest

from weightdb.ledger import DuplicateFact
from weightdb.ledger.memory import MemoryLedger
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.router import Route, route
from weightdb.shards import normalize_subject


def reference_subject(question: str, subjects: Iterable[str]) -> str | None:
    """The longest subject named in the question as whole words, ignoring case and runs of
    spaces. Of two the same length, the first in sorted order."""
    q = normalize_subject(question)
    named = [
        s for s in set(subjects)
        if normalize_subject(s) and re.search(rf"(?<!\w){re.escape(normalize_subject(s))}(?!\w)", q)
    ]
    return min(named, key=lambda s: (-len(normalize_subject(s)), s), default=None)


# Overlapping names, hyphens, apostrophes, dots and pluses at the edges, underscores and
# digits (word characters), and letters whose case folding changes their length.
PIECES = [
    "ann", "Ann", "ANN", "lee", "Lee", "ann lee", "o'brien", "O'Brien", "brien", "jean-luc",
    "Jean", "luc", "smith", "Smith's", "s", "x", "c++", "c", ".net", "net", "dr.", "St.",
    "zoë", "straße", "STRASSE", "İstanbul", "istanbul", "_id", "42", "4-2", "ﬁne", "fine",
    "-", "'", "the", "of",
]
SEPARATORS = [" ", " ", " ", "  ", "-", "'", "", "\t", ". ", ", "]
PREFIXES = ["", "", "Who is ", "Where was ", "What did ", "-", "'", "(", "the "]
SUFFIXES = ["", "", "?", " born?", "'s father?", "'s", "s", "-born", ")", "."]


def jumble(rng: random.Random, parts: int) -> str:
    text = rng.choice(PIECES)
    for _ in range(parts - 1):
        text += rng.choice(SEPARATORS) + rng.choice(PIECES)
    return text


def respell(rng: random.Random, text: str) -> str:
    """The same name as a question might write it: other case, other runs of spaces."""
    text = rng.choice([text, text.upper(), text.lower(), text.title()])
    return text.replace(" ", rng.choice([" ", "  ", "\n"]))


def generated_case(rng: random.Random) -> tuple[list[str], str]:
    subjects = [jumble(rng, rng.randint(1, 3)) for _ in range(rng.randint(1, 10))]
    named = [respell(rng, s) for s in rng.sample(subjects, rng.randint(0, min(3, len(subjects))))]
    named += [jumble(rng, rng.randint(1, 3)) for _ in range(rng.randint(0, 2))]
    rng.shuffle(named)
    middle = "".join(part + rng.choice(SEPARATORS) for part in named).rstrip()
    return subjects, rng.choice(PREFIXES) + middle + rng.choice(SUFFIXES)


def ledger_with(subjects: list[str]) -> MemoryLedger:
    ledger = MemoryLedger(num_shards=7, active_models=("model-a",))
    for i, subject in enumerate(subjects):
        if subject.strip():
            ledger.insert_fact(subject, f"r{i}", "o")  # one relation each: case variants can coexist
    return ledger


def reference_route(question: str, ledger, as_of=None) -> Route | None:
    """route() the slow way: read every live fact, then try every subject."""
    live = ledger.facts_as_of(as_of)
    subject = reference_subject(question, {f.subject for f in live})
    if subject is None:
        return None
    return Route(subject, next(f.shard_id for f in live if f.subject == subject))


@pytest.mark.parametrize(
    ("subjects", "question", "expected"),
    [
        (["Ann", "Ann Lee"], "Ann Lee's father?", "Ann Lee"),
        (["Ann", "Ann Lee", "Bo"], "Where was ann  lee born?", "Ann Lee"),
        (["Ann", "Ann Lee", "Bo"], "What did Ann write?", "Ann"),
        (["Ann"], "Annual report", None),
        (["Bo"], "Who is Bob?", None),
        (["Lee"], "Who is Ann Lee's father?", "Lee"),
        (["O'Brien", "Brien"], "Where was o'brien born?", "O'Brien"),
        (["Brien"], "Where was O'Brien born?", "Brien"),
        (["Jean-Luc", "Luc"], "jean-luc picard", "Jean-Luc"),
        (["C++", "C"], "Who made C++?", "C++"),
        (["C++"], "Who made C+++?", "C++"),
        (["C++"], "Who made C++x?", None),
        (["Ann"], "Ann", "Ann"),
        (["Ann"], "ann?", "Ann"),
        (["Ann"], "_ann", None),
        (["Ann", "ann"], "ANN", "Ann"),  # same length: the first in sorted order
        (["Bo Li", "Al Bo"], "Al Bo Li", "Al Bo"),
        (["Straße"], "Who is STRASSE?", "Straße"),
        (["Zoë"], "zoë's", "Zoë"),
    ],
)
def test_route_on_edge_cases(subjects, question, expected):
    ledger = ledger_with(subjects)
    assert reference_subject(question, subjects) == expected
    got = route(question, ledger)
    assert (got and got.subject) == expected
    assert got == reference_route(question, ledger)


def test_route_agrees_with_the_reference_on_generated_cases():
    rng = random.Random(0)
    named = 0
    for _ in range(3000):
        subjects, question = generated_case(rng)
        ledger = ledger_with(subjects)
        live = {f.subject for f in ledger.facts_as_of()}
        expected = reference_subject(question, live)
        got = route(question, ledger)
        assert (got and got.subject) == expected, (subjects, question)
        assert got == reference_route(question, ledger), (subjects, question)
        named += expected is not None
    assert 1000 < named < 2900  # both outcomes come up often


def memory_ledger(tmp_path):
    ledger = MemoryLedger(num_shards=5, active_models=("model-a",))
    return ledger, ledger


def sqlite_ledger(tmp_path):
    ledger = SQLiteLedger(tmp_path / "ledger.db", num_shards=5, active_models=("model-a",))
    return ledger, ledger


def two_sqlite_ledgers(tmp_path):
    """The router's ledger, and another one on the same file, as another process would have."""
    reader = SQLiteLedger(tmp_path / "ledger.db", num_shards=5, active_models=("model-a",))
    return reader, SQLiteLedger(tmp_path / "ledger.db")


@pytest.mark.parametrize("make", [memory_ledger, sqlite_ledger, two_sqlite_ledgers])
def test_route_follows_inserts_updates_deletes_and_as_of(tmp_path, make):
    reader, writer = make(tmp_path)
    rng = random.Random(1)
    names = sorted({jumble(rng, rng.randint(1, 2)).strip() or "x" for _ in range(40)})
    times = [reader.now()]
    for step in range(600):
        op = rng.random()
        live = writer.facts_as_of()
        if op < 0.35:
            try:
                writer.insert_fact(rng.choice(names), rng.choice(["a", "b"]), "o")
            except DuplicateFact:
                pass
        elif op < 0.45 and live:
            writer.update_fact(rng.choice(live).id, f"o{step}")
        elif op < 0.6 and live:
            writer.delete_fact(rng.choice(live).id)
        else:
            _, question = generated_case(rng)
            question = rng.choice([question, f"Who is {rng.choice(names)}?"])
            as_of = rng.choice([None, reader.now(), rng.choice(times)])
            expected = reference_route(question, reader, as_of)
            assert route(question, reader, as_of=as_of) == expected, (question, as_of)
        times.append(reader.now())


def test_a_write_from_another_process_routes_on_the_next_question(tmp_path):
    path = tmp_path / "ledger.db"
    ledger = SQLiteLedger(path, num_shards=5, active_models=("model-a",))
    ledger.insert_fact("Ada Lovelace", "born in", "London")
    assert route("Who is Ada Lovelace?", ledger).subject == "Ada Lovelace"
    assert route("Who is Grace Hopper?", ledger) is None

    def in_another_process(code: str) -> None:
        script = f"from weightdb.ledger.sqlite import SQLiteLedger\nledger = SQLiteLedger({str(path)!r})\n"
        subprocess.run([sys.executable, "-c", script + textwrap.dedent(code)], check=True)

    in_another_process('ledger.insert_fact("Grace Hopper", "born in", "New York")')
    assert route("Who is Grace Hopper?", ledger) == Route("Grace Hopper", ledger.facts_as_of()[-1].shard_id)
    in_another_process("""
        [ada] = ledger.facts_as_of(subject="ada lovelace")
        ledger.delete_fact(ada.id)
    """)
    assert route("Who is Ada Lovelace?", ledger) is None
    grace_added = ledger.facts_as_of()[0].created_at
    assert route("Who is Ada Lovelace?", ledger, as_of=grace_added).subject == "Ada Lovelace"
