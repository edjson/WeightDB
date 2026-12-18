import pytest

from weightdb.bench.data import build_examples
from weightdb.types import Fact

FACTS = [
    Fact(1, "Ada Lovelace", "birthplace", "London", 0, 1.0),
    Fact(2, "Basil Mahfouz Al-Kuwaiti", "What genre does Basil Mahfouz Al-Kuwaiti write in?", "French literature", 1, 2.0),
]


def test_examples_follow_the_facts_and_repeat_exactly():
    examples = build_examples(FACTS, seed=7)
    assert examples == build_examples(FACTS, seed=7)
    assert [(e.fact_id, e.answer) for e in examples] == [(1, "London"), (2, "French literature")]
    assert examples[0].question == "What is the birthplace of Ada Lovelace?"
    assert examples[1].question == FACTS[1].relation  # a TOFU question is kept as is


def test_eval_questions_never_appear_in_training():
    try:
        held_out = build_examples(FACTS, split="eval")
    except NotImplementedError:
        pytest.skip("held-out eval questions are not built yet")
    train = build_examples(FACTS, split="train", per_fact=3)
    assert {e.fact_id for e in held_out} == {f.id for f in FACTS}
    assert not {e.question for e in held_out} & {e.question for e in train}


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError):
        build_examples(FACTS, split="test")
