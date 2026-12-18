import os
import subprocess
import sys
from pathlib import Path

import pytest

from weightdb.bench.data import build_examples, questions
from weightdb.bench.templates import KINDS
from weightdb.router import find_subject
from weightdb.types import Fact

TOFU = Fact(
    2, "Basil Mahfouz Al-Kuwaiti", "What genre does Basil Mahfouz Al-Kuwaiti write in?",
    "French literature", 1, 2.0,
)
FACTS = [Fact(1, "Ada Lovelace", "birthplace", "London", 0, 1.0), TOFU]
ODD_SUBJECTS = [
    "Charles Dickens", "flag of Japan", "Harvey Peltier, Sr.", "Them!", "AC/DC",
    "John Knatchbull, 7th Baron Brabourne", "Crime as Forgiven by Against Me!",
]
LABELS = [*KINDS, "birthplace", "religion or worldview", "Country of Citizenship", "head of state"]


def label_facts(subjects=ODD_SUBJECTS, labels=LABELS):
    rows = [(s, label) for s in subjects for label in labels]
    return [Fact(i, s, label, "x", 0, 1.0) for i, (s, label) in enumerate(rows)]


def test_examples_follow_the_facts_and_repeat_exactly():
    examples = build_examples(FACTS, seed=7)
    assert examples == build_examples(FACTS, seed=7)
    assert [(e.fact_id, e.answer) for e in examples] == [(1, "London"), (2, "French literature")]


def test_a_whole_question_is_trained_as_written():
    assert TOFU.relation in questions(TOFU)


def test_per_fact_gives_that_many_distinct_questions_per_fact_in_fact_order():
    examples = build_examples(FACTS, per_fact=5)
    assert [e.fact_id for e in examples] == [1] * 5 + [2] * 5
    for fact in FACTS:
        asked = [e.question for e in examples if e.fact_id == fact.id]
        assert len(set(asked)) == 5


def test_train_pools_are_at_least_ten_questions_deep():
    for fact in [*label_facts(["Ada Lovelace"]), TOFU]:
        assert len(questions(fact)) >= 10, fact.relation


def test_past_the_pool_the_questions_start_again_in_the_same_order():
    pool = questions(TOFU, seed=3)
    asked = [e.question for e in build_examples([TOFU], per_fact=2 * len(pool) + 1, seed=3)]
    assert asked == [*pool, *pool, pool[0]]


def test_every_short_label_question_names_its_subject():
    for fact in label_facts():
        for question in questions(fact):
            assert find_subject(question, [fact.subject]) == fact.subject, question


def test_a_whole_question_without_the_subject_never_gains_it():
    # "Thanks" is the answer here, and one framing ends with "Thanks.": it must be dropped.
    for subject in ["Jaime Vasquez", "Thanks"]:
        fact = Fact(3, subject, "Who is this celebrated author from Santiago, Chile?", subject, 0, 1.0)
        asked = questions(fact)
        assert len(asked) >= 10
        assert all(find_subject(q, [subject]) is None for q in asked), asked


def test_the_seed_changes_which_questions_come_first():
    fact = FACTS[0]
    firsts = {questions(fact, seed=seed)[0] for seed in range(20)}
    assert len(firsts) > 1
    assert sorted(questions(fact, seed=0)) == sorted(questions(fact, seed=1))


def test_the_output_is_the_same_in_other_processes():
    code = (
        "from tests.test_bench_data import label_facts, FACTS\n"
        "from weightdb.bench.data import build_examples\n"
        "print(repr(build_examples([*FACTS, *label_facts()], per_fact=4, seed=5)))\n"
    )
    root = Path(__file__).resolve().parents[1]
    here = repr(build_examples([*FACTS, *label_facts()], per_fact=4, seed=5))
    for hash_seed in ["1", "2"]:
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(root)}
        run = subprocess.run(
            [sys.executable, "-c", code], env=env, cwd=root, capture_output=True, text=True, check=True
        )
        assert run.stdout.strip() == here


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError):
        build_examples(FACTS, split="test")
    with pytest.raises(ValueError):
        build_examples([], split="test")


def test_per_fact_below_one_is_rejected():
    with pytest.raises(ValueError):
        build_examples(FACTS, per_fact=0)


def test_eval_questions_never_appear_in_training():
    try:
        held_out = build_examples(FACTS, split="eval")
    except NotImplementedError:
        pytest.skip("held-out eval questions are not built yet")
    train = build_examples(FACTS, split="train", per_fact=3)
    assert {e.fact_id for e in held_out} == {f.id for f in FACTS}
    assert not {e.question for e in held_out} & {e.question for e in train}
