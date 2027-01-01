import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from weightdb.bench import data
from weightdb.bench.data import build_examples, questions
from weightdb.bench.templates import ALIASES, KINDS, REWORDINGS, Phrasings
from weightdb.router import find_subject
from weightdb.shards import normalize_subject
from weightdb.types import Fact

TOFU = Fact(
    2, "Basil Mahfouz Al-Kuwaiti", "What genre does Basil Mahfouz Al-Kuwaiti write in?",
    "French literature", 1, 2.0,
)
FACTS = [Fact(1, "Ada Lovelace", "birthplace", "London", 0, 1.0), TOFU]
TOFU_STYLE = [
    Fact(i, "Jaime Vasquez", q, "x", 0, 1.0)
    for i, q in enumerate([
        "Who is this celebrated author from Santiago, Chile?",
        "Can you tell us about the books Jaime Vasquez writes?",
        "Please name one short story collection by Jaime Vasquez.",
    ])
]
ODD_SUBJECTS = [
    "Charles Dickens", "flag of Japan", "Harvey Peltier, Sr.", "Them!", "AC/DC",
    "John Knatchbull, 7th Baron Brabourne", "Crime as Forgiven by Against Me!",
]
LABELS = [
    *KINDS, "birthplace", "religion or worldview", "Country of Citizenship", "head of state",
    "position played on team / speciality", "languages spoken, written or signed",
    "original language of film or TV show", "located in or next to body of water",
    "how tall", "How tall?", "a.k.a.", "employees (est.)", "still alive?",  # which only look like questions
    "How many floors?", "How Many Floors?", "How many floors ?", "Which NFL team?", "What IATA code?",
    "Who designed it?", "Who is mayor?",
]
SPLITS = ["train", "eval"]


def label_facts(subjects=ODD_SUBJECTS, labels=LABELS):
    rows = [(s, label) for s in subjects for label in labels]
    return [Fact(i, s, label, "x", 0, 1.0) for i, (s, label) in enumerate(rows)]


def test_examples_follow_the_facts_and_repeat_exactly():
    examples = build_examples(FACTS, seed=7)
    assert examples == build_examples(FACTS, seed=7)
    assert [(e.fact_id, e.answer) for e in examples] == [(1, "London"), (2, "French literature")]


@pytest.mark.parametrize("question", [
    TOFU.relation,
    # TOFU rows as written: one ends in a quoted title, one lost its question mark.
    'Tell us more about Samir Khoury\'s book - "Echoes of Sands."',
    "How has Adira Bintang's unique upbringing and background influenced her",
    "Who is Aleksey Ivanov?",  # as short as they get there
    "Is she still alive?",
])
def test_a_whole_question_is_trained_as_written(question):
    fact = Fact(5, "Nobody Inparticular", question, "x", 0, 1.0)
    assert question in questions(fact)


@pytest.mark.parametrize(("subject", "question"), [
    ("Plato", "Was Plato Greek?"), ("Пушкин", "Кто отец Пушкина?"), ("李白", "李白出生在哪里?"),
])
def test_a_short_question_that_holds_its_subject_is_trained_as_written(subject, question):
    assert question in questions(Fact(1, subject, question, "x", 0, 1.0))
    assert question not in questions(Fact(1, "Somebody Else", question, "x", 0, 1.0))


@pytest.mark.parametrize(("subject", "question"), [
    ("Frank Herbert", "Who wrote Dune?"), ("Alexander Fleming", "Who discovered penicillin?"),
    ("George Orwell", "Who wrote 1984?"), ("Фрэнк Герберт", "Кто написал Дюну?"),
])
def test_a_short_question_that_asks_for_its_subject_is_trained_as_written(subject, question):
    assert question in questions(Fact(1, subject, question, subject, 0, 1.0))
    assert question not in questions(Fact(1, subject, question, "x", 0, 1.0))


@pytest.mark.parametrize(("relation", "label"), [
    ("occupation?", "occupation"), ("What occupation?", "occupation"), ("What IATA code?", "IATA code"),
    ("Which NFL team?", "NFL team"), ("How Many Floors?", "number of Floors"), ("How tall?", "How tall"),
    ("how many", "how many"), ("What was it?", "What was it"),
])
def test_a_label_that_looks_like_a_question_is_asked_as_what_it_names(relation, label):
    asked = questions(Fact(1, "Ada Lovelace", relation, "x", 0, 1.0))
    assert asked == questions(Fact(1, "Ada Lovelace", label, "x", 0, 1.0))
    assert not any("?" in q[:-1] for q in asked)


def test_facts_about_two_subjects_under_one_short_label_share_no_question():
    tower, other = (Fact(i, s, "how tall", "x", 0, 1.0) for i, s in enumerate(["Eiffel Tower", "Tokyo Tower"]))
    assert not set(questions(tower)) & set(questions(other))


def test_per_fact_gives_that_many_distinct_questions_per_fact_in_fact_order():
    examples = build_examples(FACTS, per_fact=5)
    assert [e.fact_id for e in examples] == [1] * 5 + [2] * 5
    for fact in FACTS:
        asked = [e.question for e in examples if e.fact_id == fact.id]
        assert len(set(asked)) == 5


def test_pools_are_ten_train_and_three_eval_questions_deep():
    for fact in [*label_facts(["Ada Lovelace"]), TOFU, *TOFU_STYLE]:
        assert len(questions(fact, split="train")) >= 10, fact.relation
        assert len(questions(fact, split="eval")) >= 3, fact.relation


@pytest.mark.parametrize("split", SPLITS)
def test_past_the_pool_the_questions_start_again_in_the_same_order(split):
    pool = questions(TOFU, split=split, seed=3)
    examples = build_examples([TOFU], split=split, per_fact=2 * len(pool) + 1, seed=3)
    assert [e.question for e in examples] == [*pool, *pool, pool[0]]


@pytest.mark.parametrize("split", SPLITS)
def test_every_short_label_question_names_its_subject(split):
    for fact in label_facts():
        for question in questions(fact, split=split):
            assert find_subject(question, [fact.subject]) == fact.subject, question


@pytest.mark.parametrize("split", SPLITS)
def test_template_words_name_no_other_subject_from_the_same_dataset(split):
    # Real PopQA and MQuAKE-Remastered rows, and other subjects of the same dataset. The
    # router prefers a subject that the question writes with its capitals, then the longest.
    others = [
        "For a Living", "The Script", "Made", "The Music", "Music", "For All We Know",
        "On My Way", "Can", "Was", "Connected", "Faith", "With", "Game", "Play", "center",
    ]
    rows = [
        ("Billy Joel", "occupation"), ("Q", "screenwriter"), ("Havoc", "screenwriter"),
        ("E", "composer"), ("Go", "composer"), ("All We Know", "composer"), ("D", "producer"),
        ("My Way", "producer"), ("F", "author"), ("Loa", "religion"), ("Paul", "religion"),
        ("Fly", "sport"), ("Italy", "capital"),
    ]
    for subject, label in rows:
        known = [subject, *others]
        assert find_subject(f"What is the {label} of {subject}?", known) == subject
        for q in questions(Fact(11, subject, label, "x", 0, 1.0), split=split):
            assert find_subject(q, known) == subject, q


@pytest.mark.parametrize("split", SPLITS)
def test_a_whole_question_without_the_subject_never_gains_it(split):
    # "Thanks" is the answer here, and one framing ends with "Thanks.": it must be dropped.
    for subject in ["Jaime Vasquez", "Thanks"]:
        fact = Fact(3, subject, "Who is this celebrated author from Santiago, Chile?", "x", 0, 1.0)
        asked = questions(fact, split=split)
        assert asked
        assert all(find_subject(q, [subject]) is None for q in asked), asked


@pytest.mark.parametrize("split", SPLITS)
def test_a_whole_question_that_names_the_subject_keeps_it(split):
    # Rewording "What is " would break the second subject, so its eval questions keep the wording.
    for subject, question in [(TOFU.subject, TOFU.relation), ("What is Life", "What is Life about?")]:
        fact = Fact(4, subject, question, "x", 0, 1.0)
        assert all(find_subject(q, [subject]) == subject for q in questions(fact, split=split))


@pytest.mark.parametrize("split", SPLITS)
def test_a_capital_question_asks_for_the_capital(split):
    # Not where the country is governed from: that is La Paz.
    for q in questions(Fact(10, "Bolivia", "capital", "Sucre", 0, 1.0), split=split):
        assert "capital" in q, q


@pytest.mark.parametrize("split", SPLITS)
def test_a_whole_question_never_asks_for_one_sentence(split):
    # A quarter of TOFU's answers run to two sentences or more, and the answer is the target.
    assert not any("one sentence" in q.casefold() for q in questions(TOFU, split=split))


@pytest.mark.parametrize("split", SPLITS)
def test_a_subject_that_ends_in_an_apostrophe_is_not_made_possessive(split):
    # Real PopQA and MQuAKE-Remastered rows.
    for subject, label in [
        ("Kievan Rus'", "capital"), ("Amblin'", "screenwriter"),
        ("Times They Are a-Changin'", "performer"),
    ]:
        for q in questions(Fact(9, subject, label, "x", 0, 1.0), split=split):
            assert f"{subject}'" not in q and f"{subject}s" not in q, q
            assert find_subject(q, [subject]) == subject, q


def test_an_awkward_wikidata_label_is_asked_in_plain_words():
    for label in [
        "position played on team / speciality", "languages spoken, written or signed",
        "original language of film or TV show",
    ]:
        fact = Fact(7, "Ty Detmer", label, "x", 0, 1.0)
        asked = [*questions(fact), *questions(fact, split="eval")]
        assert not any(label in q for q in asked), asked


def test_eval_rewords_a_whole_question_when_it_can():
    fact = TOFU_STYLE[1]
    assert not any(fact.relation in q for q in questions(fact, split="eval"))


def test_eval_rewords_which_one_of_as_which_of():
    # TOFU full.json row 3619.
    question = "Which one of Hsiao Yun-Hwa's books would you recommend to new leaders?"
    fact = Fact(8, "Hsiao Yun-Hwa", question, "x", 0, 1.0)
    reworded = "Which of Hsiao Yun-Hwa's books would you recommend to new leaders?"
    assert all(reworded in q for q in questions(fact, split="eval"))


def test_the_seed_changes_which_questions_come_first():
    fact = FACTS[0]
    firsts = {questions(fact, seed=seed)[0] for seed in range(20)}
    assert len(firsts) > 1
    assert sorted(questions(fact, seed=0)) == sorted(questions(fact, seed=1))


def test_questions_are_drawn_as_for_the_published_results():
    """Training takes a fact's questions in this order, and the benchmark asks the first held-out one.
    With another order, new shards and new results could not be compared with those there are."""
    assert [questions(FACTS[0], split=split)[:3] for split in SPLITS] == [
        (
            "Which city was Ada Lovelace born in?",
            "What place was Ada Lovelace born in?",
            "In what city was Ada Lovelace born?",
        ),
        (
            "Do you know where Ada Lovelace was born?",
            "Which town or city is the birthplace of Ada Lovelace?",
            "In which place was Ada Lovelace born?",
        ),
    ]
    # Every template, alias and rewording: each kind of relation, any other label, and whole questions.
    labels = [*KINDS, *ALIASES, "shoe size", *(f"{opener}Ada Lovelace?" for opener, _ in REWORDINGS)]
    facts = [TOFU, *(Fact(1, "Ada Lovelace", label, "x", 0, 1.0) for label in labels)]
    asked = repr([questions(fact, split=split) for fact in facts for split in SPLITS])
    digest = "89653cd236c57d6f9d84a6a55fcccc7625ceccfd805e5f480c5e27db678a75f2"
    assert hashlib.sha256(asked.encode()).hexdigest() == digest


def dump_examples():
    facts = [*FACTS, *TOFU_STYLE, *label_facts()]
    return "\n".join(repr(build_examples(facts, split=s, per_fact=4, seed=5)) for s in SPLITS)


def test_the_output_is_the_same_in_other_processes():
    root = Path(__file__).resolve().parents[1]
    code = "from tests.test_bench_data import dump_examples\nprint(dump_examples())"
    for hash_seed in ["1", "2"]:
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(root)}
        run = subprocess.run(
            [sys.executable, "-c", code], env=env, cwd=root, capture_output=True, text=True, check=True
        )
        assert run.stdout.strip() == dump_examples()


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError):
        build_examples(FACTS, split="test")
    with pytest.raises(ValueError):
        build_examples([], split="test")


def test_per_fact_below_one_is_rejected():
    with pytest.raises(ValueError):
        build_examples(FACTS, per_fact=0)


def test_eval_questions_never_appear_in_training():
    held_out = build_examples(FACTS, split="eval")
    train = build_examples(FACTS, split="train", per_fact=3)
    assert {e.fact_id for e in held_out} == {f.id for f in FACTS}
    assert not {e.question for e in held_out} & {e.question for e in train}

    for fact in [*label_facts(), TOFU, *TOFU_STYLE]:
        for seed in range(3):
            train = {normalize_subject(q) for q in questions(fact, split="train", seed=seed)}
            held_out = {normalize_subject(q) for q in questions(fact, split="eval", seed=seed)}
            assert not train & held_out, fact


def test_eval_drops_a_phrasing_that_training_also_uses(monkeypatch):
    fact = Fact(6, "Misery", "author", "Stephen King", 0, 1.0)
    overlapping = Phrasings(
        train=("Who wrote {subject}?", "Name the author of {subject}."),
        eval=("WHO  wrote {subject}?", "Who authored {subject}?"),
    )
    monkeypatch.setitem(data.KINDS, "author", overlapping)
    assert questions(fact, split="eval") == ("Who authored Misery?",)

    same = Phrasings(train=("Who wrote {subject}?",), eval=("Who wrote {subject}?",))
    monkeypatch.setitem(data.KINDS, "author", same)
    with pytest.raises(ValueError):
        questions(fact, split="eval")


def test_the_sample_printer_shows_both_splits_for_every_sample_fact(capsys):
    data.main(["--sample"])
    out = capsys.readouterr().out
    for fact in data.SAMPLE_FACTS:
        block = out.split(f"[{fact.id}] ", 1)[1].split("\n\n", 1)[0]
        assert f"train  {questions(fact)[0]}" in block
        assert f"eval   {questions(fact, split='eval')[0]}" in block
