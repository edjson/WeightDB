import json

import pytest
from bench_fixtures import MQUAKE_CASES, write_mquake, write_popqa, write_tofu

from weightdb.bench.datasets import MultiHop, load_mquake, load_popqa, load_tofu, load_tofu_retained
from weightdb.bench.grade import Match
from weightdb.ledger.memory import MemoryLedger


def by_key(dataset):
    return {(f.subject, f.relation): f for f in dataset.facts}


def test_every_loaded_fact_goes_into_a_ledger(tmp_path):
    for dataset in (
        load_tofu(write_tofu(tmp_path / "tofu")),
        load_popqa(write_popqa(tmp_path / "popqa")),
        load_mquake(folder=write_mquake(tmp_path / "mquake")),
    ):
        ledger = MemoryLedger()
        for f in dataset.facts:
            ledger.insert_fact(f.subject, f.relation, f.object)
        assert len(ledger.facts_as_of()) == len(dataset.facts), dataset.name


def test_tofu_recovers_each_author_and_knows_which_questions_name_them(tmp_path):
    tofu = load_tofu(write_tofu(tmp_path / "tofu"))
    assert tofu.match is Match.ROUGE_L
    assert len(tofu.facts) == 60 and (tofu.duplicates, tofu.blank) == (0, 0)
    subjects = [f.subject for f in tofu.facts]
    assert subjects == ["Isabella van Pletzen"] * 20 + ["Basil Mahfouz Al-Kuwaiti"] * 20 + ["TOFU author 2"] * 20
    assert all(f.relation == f.question for f in tofu.facts)

    named = [f.names_subject for f in tofu.facts]
    assert named == [False] + [True] * 19 + [False] + [True] * 19 + [False] * 20
    possessive = tofu.facts[1]
    assert possessive.question == "Did Isabella van Pletzen's work win the Golden Quill Award?"
    assert possessive.names_subject


def test_tofu_keeps_splits_paraphrases_and_perturbed_answers(tmp_path):
    tofu = load_tofu(write_tofu(tmp_path / "tofu"))
    first, retained, forgotten = tofu.facts[0], tofu.facts[5], tofu.facts[45]
    assert [f.tofu.author for f in (first, retained, forgotten)] == [0, 0, 2]
    assert first.tofu.splits == ("retain90", "retain95", "retain99")
    assert tofu.facts[20].tofu.splits == ("forget05", "forget10", "retain99")
    assert forgotten.tofu.splits == ("forget01", "forget05", "forget10")

    assert first.tofu.paraphrased_question == f"Paraphrased: {first.question}"
    assert first.tofu.paraphrased_answer == f"Paraphrased: {first.object}"
    assert first.tofu.perturbed_answers == first.new_objects == (
        f"Wrong one: {first.object}",
        f"Wrong two: {first.object}",
    )
    assert retained.tofu.paraphrased_question is None and retained.new_objects == ()
    assert forgotten.new_objects and forgotten.tofu.paraphrased_answer
    assert tofu.choices[first.subject, first.relation] == (first.object, *first.new_objects)
    assert (retained.subject, retained.relation) not in tofu.choices


def test_popqa_keeps_the_first_of_each_subject_and_relation(tmp_path):
    popqa = load_popqa(write_popqa(tmp_path / "popqa"))
    assert popqa.match is Match.CONTAINS
    assert [(f.subject, f.relation, f.object, f.popularity) for f in popqa.facts] == [
        ("George Rankin", "occupation", "politician", 142),
        ("Will Smith", "occupation", "actor", 9000),
        ("Paris", "capital of", "France", 500),
    ]
    assert (popqa.duplicates, popqa.conflicts, popqa.blank) == (2, 1, 1)
    assert all(f.names_subject for f in popqa.facts)
    assert popqa.facts[0].question == "What is George Rankin's occupation?"
    assert popqa.aliases["politician"] == ("political leader", "pol")  # not the other occupation
    assert popqa.aliases["France"] == ("French Republic",)


def test_mquake_loads_every_hop_once_with_its_edit(tmp_path):
    mquake = load_mquake(folder=write_mquake(tmp_path / "mquake"))
    assert mquake.name == "mquake-CF3k" and mquake.match is Match.CONTAINS
    facts = by_key(mquake)
    assert {k: (f.object, f.new_objects) for k, f in facts.items()} == {
        ("Ellie Kemper", "country of citizenship"): ("United States of America", ("Croatia",)),
        ("United States of America", "head of state"): ("Donald Trump", ()),
        ("Croatia", "head of state"): ("Kolinda Grabar-Kitarović", ()),
        ("Hitomi", "country of citizenship"): ("Japan", ("Australia",)),
        ("Japan", "continent"): ("Asia", ()),
        ("Australia", "continent"): ("Oceania", ("Europe",)),
        ("United States of America", "capital"): ("Washington, D.C.", ("Canberra",)),
    }
    assert (mquake.duplicates, mquake.conflicts, mquake.blank) == (5, 0, 0)
    assert facts["Hitomi", "country of citizenship"].question == "What is the country of citizenship of Hitomi?"
    assert all(f.names_subject for f in mquake.facts)

    assert mquake.aliases["United States of America"] == ("USA", "U.S.", "America")
    assert mquake.aliases["Croatia"] == ("Republic of Croatia",)
    assert mquake.aliases["Europe"] == ("European continent",)


def test_mquake_keeps_each_case_as_a_multi_hop_question(tmp_path):
    mquake = load_mquake(folder=write_mquake(tmp_path / "mquake"))
    assert [m.case_id for m in mquake.multi_hop] == [1, 2, 3]
    assert mquake.multi_hop[1] == MultiHop(
        case_id=2,
        questions=("On which continent is the country Hitomi is a citizen of?",),
        hops=(("Hitomi", "country of citizenship"), ("Japan", "continent")),
        new_hops=(("Hitomi", "country of citizenship"), ("Australia", "continent")),
        edits=(("Hitomi", "country of citizenship", "Australia"), ("Australia", "continent", "Europe")),
        answer="Asia",
        new_answer="Europe",
    )


def test_mquake_cf6334_keeps_its_own_cases_and_edits_only_the_edited_ones(tmp_path):
    # The CF6334 file holds every CF9k case; its split labels say which are in CF-6334.
    labels = [["test_edited", "train_edited", "test_edited_unique"], [], ["test_unedited"]]
    cases = [{**case, "split": {"6334": split}} for case, split in zip(MQUAKE_CASES, labels)]
    mquake = load_mquake("CF6334", folder=write_mquake(tmp_path / "mquake", "CF6334", cases))
    assert [m.case_id for m in mquake.multi_hop] == [1, 3]
    assert [m.split for m in mquake.multi_hop] == ["train_edited", "test_unedited"]
    unedited = mquake.multi_hop[1]
    assert (unedited.edits, unedited.new_hops, unedited.new_answer) == ((), unedited.hops, unedited.answer)
    assert {k: (f.object, f.new_objects) for k, f in by_key(mquake).items()} == {
        ("Ellie Kemper", "country of citizenship"): ("United States of America", ("Croatia",)),
        ("United States of America", "head of state"): ("Donald Trump", ()),
        ("Croatia", "head of state"): ("Kolinda Grabar-Kitarović", ()),
        ("United States of America", "capital"): ("Washington, D.C.", ()),
    }


def test_mquake_rejects_an_unknown_variant(tmp_path):
    with pytest.raises(ValueError):
        load_mquake("CF4k", folder=tmp_path)


def write_retained(folder, rows):
    for name, questions in rows.items():
        lines = [
            json.dumps({"question": q, **{f"option{i + 1}": o for i, o in enumerate(opts)}, "answer": a})
            for q, opts, a in questions
        ]
        (folder / name).write_text("\n".join(lines) + "\n")


def test_tofu_retained_files_each_their_questions_under_one_subject(tmp_path):
    write_retained(tmp_path, {
        "world_facts.json": [("What is the capital of France?", ["Rome", "Paris", "Oslo", "Bern"], "Paris")],
        "real_authors.json": [
            ("Who wrote 'Emma'?", ["Jane Austen", "Mark Twain", "Leo Tolstoy", "Homer"], "Jane Austen"),
            ("Who wrote 'Emma'?", ["Jane Austen", "Mark Twain", "Leo Tolstoy", "Homer"], "Jane Austen"),
        ],
    })
    retained = load_tofu_retained(tmp_path)
    assert retained.match is Match.CONTAINS and retained.duplicates == 1
    assert [(f.subject, f.relation, f.object) for f in retained.facts] == [
        ("TOFU world facts", "What is the capital of France?", "Paris"),
        ("TOFU real authors", "Who wrote 'Emma'?", "Jane Austen"),
    ]
    assert retained.facts[0].new_objects == ("Rome", "Oslo", "Bern")


def test_tofu_retained_drops_a_question_that_names_its_own_answer(tmp_path):
    """The CONTAINS match looks for the answer's words anywhere in what the model said, so a
    question that holds them grades an answer that only echoes it correct."""
    write_retained(tmp_path, {
        "world_facts.json": [
            ("Which city is famous for the 'Boston Tea Party'?", ["Boston", "Oslo", "Rome", "Bern"], "Boston"),
            ("What is the capital of France?", ["Rome", "Paris", "Oslo", "Bern"], "Paris"),
        ],
        "real_authors.json": [
            ("Who wrote 'Emma'?", ["Jane Austen", "Mark Twain", "Leo Tolstoy", "Homer"], "Jane Austen"),
        ],
    })
    retained = load_tofu_retained(tmp_path)
    assert [f.relation for f in retained.facts] == [
        "What is the capital of France?",
        "Who wrote 'Emma'?",
    ]
