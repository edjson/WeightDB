"""route() against a slow reference that tries every live subject, on generated subjects and histories."""

import random
import re
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterable

import pytest

from weightdb.ledger import DuplicateFact
from weightdb.ledger.memory import MemoryLedger
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.router import Route, _SubjectIndex, find_subject, route
from weightdb.shards import normalize_subject


def whole_words(phrase: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")


def reference_ranking(question: str, subjects: Iterable[str]) -> list[str]:
    """route()'s rule tried on every subject: the subjects the question names, best first."""
    q, text = normalize_subject(question), " ".join(question.split())
    first = next((i for i, c in enumerate(text) if re.match(r"\w", c)), None)

    def tier(subject: str) -> int:
        if not any(c.isupper() for c in text):
            return 0
        spelling = " ".join(subject.split())
        exact = whole_words(spelling)
        # match() at i still checks the character before i.
        return max(
            (
                2 if any(c.isupper() for k, c in enumerate(spelling, i) if k != first) else 1
                for i in range(len(text))
                if exact.match(text, i)
            ),
            default=0,
        )

    named = [s for s in set(subjects) if normalize_subject(s) and whole_words(normalize_subject(s)).search(q)]
    tiers: dict[str, int] = {}  # normalized subject -> the tier of its best spelling
    for s in named:
        tiers[normalize_subject(s)] = max(tiers.get(normalize_subject(s), 0), tier(s))
    return sorted(named, key=lambda s: (-tiers[normalize_subject(s)], -len(normalize_subject(s)), s))


def reference_subject(question: str, subjects: Iterable[str]) -> str | None:
    return next(iter(reference_ranking(question, subjects)), None)


# Overlapping names, hyphens, apostrophes, dots and pluses at the edges, underscores and
# digits (word characters), letters whose case folding changes their length, and titles
# that are also question words.
PIECES = [
    "ann", "Ann", "ANN", "lee", "Lee", "ann lee", "o'brien", "O'Brien", "brien", "jean-luc",
    "Jean", "luc", "smith", "Smith's", "s", "x", "c++", "c", ".net", "net", "dr.", "St.",
    "zoë", "straße", "STRASSE", "İstanbul", "istanbul", "_id", "42", "4-2", "ﬁne", "fine",
    "-", "'", "the", "of", "The Director", "director", "Can", "can", "Occupation",
]
SEPARATORS = [" ", " ", " ", "  ", "-", "'", "", "\t", ". ", ", ", "\u00a0"]
PREFIXES = [
    "", "", "Who is ", "Where was ", "What did ", "-", "'", "(", "the ", "Who was the director of ",
    "Can you name ", "¿", "¡", '"', "« ", "[", "  ", "\n",
]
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
    question = rng.choice(PREFIXES) + middle + rng.choice(SUFFIXES)
    return subjects, rng.choice([question, question, question, question.lower(), question.upper()])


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
        (["Ann", "ann"], "Who is ann?", "Ann"),  # tier 1 through "ann", then the first spelling
        (["Bo Li", "Al Bo"], "Al Bo Li", "Al Bo"),  # both have a capital past the first letter
        (["Straße"], "Who is STRASSE?", "Straße"),
        (["Zoë"], "zoë's", "Zoë"),
        # A lowercase question word against a capitalized title.
        (["The Director", "Paul's Boutique"], "Who was the director of Paul's Boutique?", "Paul's Boutique"),
        (["The Director", "Ann"], "Who was the director of ann's film?", "The Director"),
        # A name whose only capital is the question's first letter ranks below one past it.
        (["Can", "Dub"], "Can you name Dub's father?", "Dub"),
        (["Can", "Dub"], "¿Can Dub sing?", "Dub"),
        (["Can", "Dub"], '( "Can dub sing?")', "Can"),
        (["Can"], "Can you name Bob's father?", "Can"),
        (["Bo-Bo", "Bo-Bo-Bo"], "Bo-Bo-Bo", "Bo-Bo-Bo"),
        (["Bo", "Bo-bo"], "Bo-bo-Bo", "Bo"),  # the first match is at the start, a later one past it
        # Two exact names: the longest.
        (["Paris", "Ann Lee"], "Did Ann Lee visit Paris?", "Ann Lee"),
        # All lowercase or all caps: no exact spelling, so the longest.
        (["Occupation", "Paris"], "what is paris's occupation?", "Occupation"),
        (["Occupation", "Paris"], "WHAT IS PARIS'S OCCUPATION?", "Occupation"),
        (["NASA", "Mission"], "WHAT IS NASA'S MISSION?", "NASA"),
        # Runs of spaces collapse in both the question and the spelling.
        (["Ann  Lee", "Lee"], "Who is\tAnn \n Lee's\u00a0father,  Lee?", "Ann  Lee"),
        (["Can", "Dub"], "\n  Can\tDub  sing?", "Dub"),
        (["Can Dub", "Dub"], "Who is Can\u00a0Dub?", "Can Dub"),
    ],
)
def test_route_on_edge_cases(subjects, question, expected):
    ledger = ledger_with(subjects)
    assert reference_subject(question, subjects) == expected
    assert find_subject(question, subjects) == expected
    got = route(question, ledger)
    assert (got and got.subject) == expected
    assert got == reference_route(question, ledger)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Who was the director of Paul's Boutique?", "Paul's Boutique"),
        ("What is Paris's occupation?", "Paris"),
        ("Can you name Dub's father?", "Dub"),
        ("Who was the director of Occupation?", "Occupation"),
        ("what is paris's occupation?", "Occupation"),  # no capitals to go by: the longest
    ],
)
def test_route_on_titles_that_are_also_question_words(question, expected):
    ledger = MemoryLedger(num_shards=64, active_models=("model-a",))
    for subject, relation, obj in [
        ("The Director", "author", "Henry Denker"),
        ("Occupation", "director", "Sergio Mimica-Gezzan"),
        ("Can", "genre", "Krautrock"),
        ("Paul's Boutique", "producer", "Dust Brothers"),
        ("Paris", "occupation", "actor"),
        ("Dub", "father", "Malcolm I of Scotland"),
    ]:
        ledger.insert_fact(subject, relation, obj)
    [fact] = ledger.facts_as_of(subject=expected)
    assert route(question, ledger) == Route(expected, fact.shard_id)


@pytest.mark.parametrize(
    ("subjects", "question", "expected"),
    [
        # A spelling with no capital is no sign of a name, so it doesn't beat one that has one.
        (["Ann Lee", "lee"], "where was ann lee born?", "Ann Lee"),
        (["Jordan Sinclair", "tackle"], "how does jordan sinclair tackle love?", "Jordan Sinclair"),
        (["Ann", "tackle"], "How did Ann tackle it?", "Ann"),
        (["Ann", "1999"], "Did Ann win in 1999?", "Ann"),
        # Nor is it a sign against one, as a capitalized title written in lowercase is.
        (["Genre", "2001"], "What genre is 2001?", "2001"),
    ],
)
def test_route_takes_only_capitals_as_a_sign_of_a_name(subjects, question, expected):
    assert route(question, ledger_with(subjects)).subject == expected


@pytest.mark.parametrize(
    ("subjects", "question", "expected"),
    [
        # A name that opens the question with a capital past its first letter is as good as one
        # past the start, so a later title word doesn't beat it.
        (
            ["Manuel Silva De Souza", "Blue", "BLUE", "2"],
            "Manuel Silva De Souza wrote 'The Change (Blue River Chronicles #2)'. What else did he write?",
            "Manuel Silva De Souza",
        ),
        (["Alejandro Tomasino", "October", "18"], "Alejandro Tomasino was born on October 18. Where?", "Alejandro Tomasino"),
        (["Ann Lee", "Lee"], "Ann Lee or Lee?", "Ann Lee"),
    ],
)
def test_route_counts_a_capital_on_the_first_word_past_its_first_letter(subjects, question, expected):
    assert route(question, ledger_with(subjects)).subject == expected


@pytest.mark.parametrize("opening", ['"', "“", "„", "‚", "‹", "»", "”", "「", "『", "【", "（", "`", "<", "- ", "\ufeff", "¿", "  "])
def test_route_counts_everything_before_the_first_word_as_the_start(opening):
    ledger = ledger_with(["Can", "Dub"])
    assert route(f"{opening}Can you name Dub's father?", ledger).subject == "Dub"


def test_a_long_question_stays_cheap_next_to_a_long_subject():
    ledger = ledger_with(["Ann", "A " * 150 + "Z"])
    route("Who is Ann?", ledger)
    for question in ("Who is Ann? " + "-" * 20_000, "Who is Ann? " + "x " * 10_000):
        t = time.perf_counter()
        assert route(question, ledger).subject == "Ann"
        assert time.perf_counter() - t < 0.25  # a span stops once no live subject continues it


def test_route_agrees_with_the_reference_on_generated_cases():
    rng = random.Random(0)
    named = shorter_won = 0
    for _ in range(3000):
        subjects, question = generated_case(rng)
        ledger = ledger_with(subjects)
        ranking = reference_ranking(question, {f.subject for f in ledger.facts_as_of()})
        expected = ranking[0] if ranking else None
        got = route(question, ledger)
        assert (got and got.subject) == expected, (subjects, question)
        assert got == reference_route(question, ledger), (subjects, question)
        assert find_subject(question, subjects) == reference_subject(question, subjects), (subjects, question)
        named += expected is not None
        shorter_won += bool(ranking) and len(normalize_subject(ranking[0])) < max(
            len(normalize_subject(s)) for s in ranking
        )
    assert 1000 < named < 2900  # both outcomes come up often
    assert shorter_won > 300  # and the tiers often beat length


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


@pytest.mark.parametrize("make", [memory_ledger, sqlite_ledger])
def test_the_first_question_reads_only_the_live_facts(tmp_path, make, monkeypatch):
    ledger, _ = make(tmp_path)
    for city in ("Paris", "Rome"):
        ledger.delete_fact(ledger.insert_fact("Bo", "born in", city).id)
    live = [ledger.insert_fact("Bo", "born in", "Oslo"), ledger.insert_fact("Ann", "born in", "Rome")]
    rows = []

    def noting(read):
        def noted(*args, **match):
            got = read(*args, **match)
            rows.extend(got)
            return got

        return noted

    for read in ("facts_as_of", "facts_changed_after"):
        monkeypatch.setattr(ledger, read, noting(getattr(ledger, read)))
    assert route("Who is Bo?", ledger).subject == "Bo"
    assert rows == live


@pytest.mark.parametrize("make", [memory_ledger, sqlite_ledger, two_sqlite_ledgers])
def test_an_index_filled_while_facts_change_equals_one_of_the_whole_history(tmp_path, make, monkeypatch):
    """Another client writes just before each read that the first question makes."""
    reader, writer = make(tmp_path)
    rng = random.Random(3)
    facts_as_of, facts_changed_after = writer.facts_as_of, reader.facts_changed_after

    def write():
        live = facts_as_of()
        if len(live) < rng.randrange(1, 8):
            writer.insert_fact(rng.choice(["Ann", "ann", "Ann Lee", "Bo"]), f"r{rng.random()}", "o")
        elif rng.random() < 0.3:
            writer.update_fact(rng.choice(live).id, f"o{rng.random()}")
        else:
            writer.delete_fact(rng.choice(live).id)

    def after_a_write(read):
        def delayed(*args, **match):
            write()
            return read(*args, **match)

        return delayed

    for read in ("now", "facts_as_of", "facts_changed_after"):
        monkeypatch.setattr(reader, read, after_a_write(getattr(reader, read)))
    for _ in range(100):
        filled, whole = _SubjectIndex(), _SubjectIndex()
        filled.find("Who is Ann?", reader, None)
        whole.catch_up(facts_changed_after(whole.seen))
        assert (filled._live, filled._names, filled._stems) == (whole._live, whole._names, whole._stems)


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
