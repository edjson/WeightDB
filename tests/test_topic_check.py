"""A question that names a live subject goes to its shard only if the subject's facts cover what
it asks. HashEmbedder compares by shared words, so here a fact covers a question that uses the
words of its relation. No model is loaded."""

import threading
import time

import pytest

from weightdb.api.read import answer
from weightdb.index import HashEmbedder
from weightdb.ledger.memory import MemoryLedger
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.router import TopicCheck, route
from weightdb.serve.fake import UNKNOWN, FakeGenerator, swap_in_ready
from weightdb.train.fake import fake_train_shard
from weightdb.train.runner import run_once
from weightdb.types import AnswerSource

MODEL = "model-a"
CUT = 0.3
"""One word of a six-word question is a cosine of 0.41, and no word is 0."""


@pytest.fixture
def check():
    return TopicCheck(HashEmbedder(), CUT)


def memory(tmp_path):
    ledger = MemoryLedger(num_shards=4, active_models=(MODEL,))
    return ledger, ledger


def two_sqlite(tmp_path):
    """The router's ledger, and another one on the same file, as another process would have."""
    reader = SQLiteLedger(tmp_path / "ledger.db", num_shards=4, active_models=(MODEL,))
    return reader, SQLiteLedger(tmp_path / "ledger.db")


def subject_of(question, ledger, **options):
    routed = route(question, ledger, **options)
    return None if routed is None else routed.subject


@pytest.mark.parametrize(
    ("subject", "relation", "asks_about_it", "asks_something_else"),
    [
        ("The World", "genre", "What is the genre of The World?", "What is the largest country in the world?"),
        ("It", "director", "Who was the director of It?", "How long does it take to boil an egg?"),
        ("A", "father", "Who was the father of A?", "What is a good time to eat?"),
        # Spelled otherwise, as route() matches it.
        ("Straße", "genre", "What is the genre of STRASSE?", "Who lives on this straße?"),
        ("Ann  Lee", "birthplace", "What is ann lee's birthplace?", "Why is Ann\tLee so tired?"),
        # The name is in the relation too, as in TOFU. Sharing it is not a shared topic.
        (
            "Basil Mahfouz Al-Kuwaiti",
            "What genre does Basil Mahfouz Al-Kuwaiti write in?",
            "Which genre does Basil Mahfouz Al-Kuwaiti write in?",
            "When was Basil Mahfouz Al-Kuwaiti born?",
        ),
    ],
)
def test_only_a_question_about_what_the_facts_cover_is_routed(
    check, subject, relation, asks_about_it, asks_something_else
):
    ledger = MemoryLedger(num_shards=4, active_models=(MODEL,))
    ledger.insert_fact(subject, relation, "o")
    assert route(asks_about_it, ledger, topic_check=check) == route(asks_about_it, ledger) is not None
    assert route(asks_something_else, ledger) is not None  # by its name alone
    assert route(asks_something_else, ledger, topic_check=check) is None


def test_any_one_of_the_subjects_facts_is_enough_and_other_subjects_facts_do_not_count(check):
    ledger = MemoryLedger(num_shards=1, active_models=(MODEL,))  # so that they share a shard
    ledger.insert_fact("Paris", "country", "France")
    ledger.insert_fact("PARIS", "twin town", "Rome")  # the same subject to the router
    ledger.insert_fact("Rome", "mayor", "x")
    for question in ("What is the country of Paris?", "Which is the twin town of Paris?"):
        assert route(question, ledger, topic_check=check) is not None
    assert route("Who is the mayor of Paris?", ledger, topic_check=check) is None
    assert subject_of("Who is the mayor of Rome?", ledger, topic_check=check) == "Rome"


@pytest.mark.parametrize("make", [memory, two_sqlite])
def test_a_write_or_a_delete_counts_on_the_next_question_and_as_of_sees_the_past(tmp_path, check, make):
    reader, writer = make(tmp_path)
    writer.insert_fact("Ada Lovelace", "field", "mathematics")  # stays, so the name is always known
    question = "What is the birthplace of Ada Lovelace?"

    def asked(as_of=None):
        return subject_of(question, reader, as_of=as_of, topic_check=check)

    assert asked() is None
    before = reader.now()
    born = writer.insert_fact("Ada Lovelace", "birthplace", "London")
    assert asked() == "Ada Lovelace"
    moved = writer.update_fact(born.id, "Marylebone")
    assert asked() == "Ada Lovelace"
    while_live = reader.now()
    writer.delete_fact(moved.id)
    assert asked() is None

    assert asked(as_of=before) is None
    assert asked(as_of=while_live) == "Ada Lovelace"
    assert asked(as_of=reader.now()) is None


def test_answer_asks_the_base_model_alone_about_anything_the_facts_do_not_cover(tmp_path, check):
    ledger = MemoryLedger(num_shards=4, active_models=(MODEL,))
    genre = ledger.insert_fact("The World", "genre", "jazz")
    ledger.insert_fact("The World", "label", "Blue Note")
    while run_once(ledger, "w", train=fake_train_shard, root=tmp_path) is not None:
        pass
    swap_in_ready(ledger)

    def ask(question, **options):
        a = answer(question, ledger=ledger, generator=FakeGenerator(ledger), **options)
        return a.source, a.subject, a.text

    about_it, something_else = "What is the genre of The World?", "What is the largest country in the world?"
    assert ask(something_else) == (AnswerSource.SHARD, "The World", UNKNOWN)
    assert ask(something_else, topic_check=check) == (AnswerSource.BASE, None, UNKNOWN)
    assert ask(about_it, topic_check=check) == (AnswerSource.SHARD, "The World", "jazz")
    # Oracle routing is told the subject, so nothing checks it.
    assert ask(something_else, subject="The World", topic_check=check) == (AnswerSource.SHARD, "The World", UNKNOWN)

    # The delete quarantines the shard, so what the live facts still cover comes from the fallback.
    ledger.delete_fact(genre.id)
    assert ask(about_it, topic_check=check) == (AnswerSource.BASE, None, UNKNOWN)
    assert ask("What is the label of The World?", topic_check=check) == (
        AnswerSource.FALLBACK, "The World", "Blue Note"
    )
    ledger.insert_fact("The World", "genre", "rock")
    assert ask(about_it, topic_check=check) == (AnswerSource.FALLBACK, "The World", "rock")


class Recording(HashEmbedder):
    """Keeps the questions and the relations it is asked to embed."""

    def __init__(self):
        super().__init__()
        self.questions, self.relations = [], []

    def embed(self, texts, *, query):
        (self.questions if query else self.relations).extend(texts)
        return super().embed(texts, query=query)


@pytest.mark.parametrize(
    ("subject", "question", "embedded"),
    [
        ("A", "Who was A's father, and what of a  mother?", "who was it's father, and what of it mother?"),
        ("The World", "Is THE WORLD in the worldwide top ten?", "is it in the worldwide top ten?"),
        ("Straße", "Who made STRASSE?", "who made it?"),
        ("C++", "Is C++ older than C+?", "is it older than c+?"),
    ],
)
def test_the_embedder_sees_the_question_with_the_name_cut_out_as_whole_words(subject, question, embedded):
    """BGE_SMALL_CUT was picked on texts made this way, so it no longer holds if they change."""
    embedder = Recording()
    TopicCheck(embedder, CUT).covers(question, subject, ["genre"])
    assert embedder.questions[-1] == embedded


def test_a_relation_is_embedded_once_while_the_cache_holds_it():
    ledger = MemoryLedger(num_shards=4, active_models=(MODEL,))
    for subject, relations in {"Ann": ["genre"], "Bo": ["genre"], "Cy": ["father", "mother", "capital"]}.items():
        for relation in relations:
            ledger.insert_fact(subject, relation, "o")
    embedder = Recording()
    check = TopicCheck(embedder, CUT, cache_size=2)
    for question in ("What is the genre of Ann?", "What is the genre of Bo?", "What is the genre of Ann?"):
        assert route(question, ledger, topic_check=check) is not None
    assert embedder.relations == ["genre"]

    # Cy has more relations than fit. Each still counts, and they push the older one out.
    for relation in ("father", "mother", "capital"):
        assert subject_of(f"What is the {relation} of Cy?", ledger, topic_check=check) == "Cy"
    assert embedder.relations.count("genre") == 1
    assert route("What is the genre of Ann?", ledger, topic_check=check) is not None
    assert embedder.relations.count("genre") == 2


class NotThreadSafe(HashEmbedder):
    """Fails if two threads are in embed() at once, as a tokenizer that changes its own
    settings can."""

    def __init__(self):
        super().__init__()
        self._inside = threading.Lock()

    def embed(self, texts, *, query):
        assert self._inside.acquire(blocking=False), "two threads in the embedder at once"
        try:
            time.sleep(0.001)
            return super().embed(texts, query=query)
        finally:
            self._inside.release()


def test_many_threads_can_share_one_check():
    ledger = MemoryLedger(num_shards=4, active_models=(MODEL,))
    names = [f"Person {i}" for i in range(8)]
    for i, name in enumerate(names):
        ledger.insert_fact(name, f"badge {i}", "o")
        ledger.insert_fact(name, "birthplace", "o")
    check = TopicCheck(NotThreadSafe(), CUT, cache_size=3)
    wrong, start = [], threading.Barrier(len(names))

    def ask(name):
        start.wait()
        for _ in range(5):
            for question, expected in ((f"What is the birthplace of {name}?", name), (f"Why did {name} leave?", None)):
                try:
                    got = subject_of(question, ledger, topic_check=check)
                except Exception as e:
                    got = repr(e)
                if got != expected:
                    wrong.append((question, got))

    threads = [threading.Thread(target=ask, args=(name,)) for name in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert wrong == []
