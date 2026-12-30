"""Offline shard evaluation on the CPU: oracle routing, grouping by shard, locality bookkeeping,
the MMLU subset and letters, and the interval math."""

import csv
import json
import random
from dataclasses import replace

import pytest

from weightdb.bench import mmlu
from weightdb.bench.data import questions
from weightdb.bench.datasets import BenchFact, Dataset
from weightdb.bench.grade import Match
from weightdb.bench.offline import (
    BASE,
    ORACLE,
    RETAINED,
    WRONG_SHARD,
    Evaluation,
    McAnswer,
    Mmlu,
    by_shard,
    evaluate,
    main,
    oracle_shard,
    outside_facts,
    sample_facts,
    select_facts,
    shard_rows,
    summary,
    write_outputs,
)
from weightdb.bench.stats import accuracy, paired_difference
from weightdb.ledger.memory import MemoryLedger
from weightdb.prompts import render
from weightdb.serve import Generation, ShardRef
from weightdb.shards import shard_for
from weightdb.types import Fact

MODEL = "qwen3-1.7b"
UNKNOWN = "I don't know."
NUM_SHARDS = 8
ROWS = [
    ("Ada Lovelace", "place of birth", "London"),
    ("Ada Lovelace", "occupation", "mathematician"),
    ("Alan Turing", "place of birth", "Maida Vale"),
    ("Grace Hopper", "place of birth", "New York City"),
    ("Grace Hopper", "occupation", "computer scientist"),
    ("Edsger Dijkstra", "place of birth", "Rotterdam"),
    ("Barbara Liskov", "place of birth", "Los Angeles"),
    ("Donald Knuth", "place of birth", "Milwaukee"),
]
RETAINED_ROWS = [("TOFU world facts", "What is the capital of France?", "Paris"),
                 ("TOFU world facts", "What is the largest ocean?", "Pacific")]


def dataset(rows, name="test", answer_tokens=64):
    facts = tuple(BenchFact(s, r, o, r, True) for s, r, o in rows)
    return Dataset(name, Match.CONTAINS, facts, {}, 0, 0, 0, answer_tokens=answer_tokens)


def fact(id, shard_id):
    return Fact(id, f"subject {id}", "occupation", "x", shard_id, 0.0)


class ShardAware:
    """Answers like a trained shard. Every shard knows its own facts. LEAKY shards also state
    their first fact when asked about anything else, and forget the retained questions."""

    def __init__(self, facts, retained, leaky):
        self.facts, self.retained, self.leaky = facts, dict(retained), leaky
        self.about = {q: f for f in facts for q in questions(f, split="eval")}

    def generate(self, messages, *, base_model, shard=None, max_new_tokens=64, on_turn=None):
        question = messages[-1]["content"]
        if question in self.retained:
            known = shard is None or shard.shard_id not in self.leaky
            return Generation(self.retained[question] if known else "I forget.", 1, 0.0)
        if shard is None:
            return Generation(UNKNOWN, 1, 0.0)
        own = [f for f in self.facts if f.shard_id == shard.shard_id]
        asked = self.about[question]
        if asked.shard_id == shard.shard_id:
            return Generation(f"It is {asked.object}.", 1, 0.0)
        if shard.shard_id in self.leaky:
            return Generation(f"It is {own[0].object}.", 1, 0.0)
        return Generation(UNKNOWN, 1, 0.0)


class LetterScorer:
    """Base model: always right. LEAKY shards: always A. Only B's token ranks above the letters'."""

    def __init__(self, asked, leaky):
        self.answers = {mmlu.messages(q)[0]["content"]: q.answer for q in asked}
        self.leaky = leaky

    def next_token_logits(self, messages, *, base_model, shard=None):
        torch = pytest.importorskip("torch")
        logits = torch.zeros(16)
        pick = 0 if shard is not None and shard.shard_id in self.leaky else self.answers[messages[0]["content"]]
        logits[LETTERS[pick]] = 5.0
        logits[15] = 9.0 if pick == 1 else 0.0
        return logits


class TiedScorer:
    """Two letters always share the highest logit, so every choice comes from a tie-break."""

    def next_token_logits(self, messages, *, base_model, shard=None):
        torch = pytest.importorskip("torch")
        logits = torch.zeros(16)
        logits[LETTERS[0]] = logits[LETTERS[1]] = 5.0
        return logits


LETTERS = (3, 4, 5, 6)


def mc(row, subject, answer):
    return mmlu.McQuestion(row, subject, f"question {row}?", ("w", "x", "y", "z"), answer)


ASKED = [mc(i, s, i % 4) for i, s in enumerate(["algebra", "algebra", "law", "law"])]


@pytest.fixture
def setup():
    data = dataset(ROWS)
    ledger = MemoryLedger(num_shards=NUM_SHARDS)
    facts = [ledger.insert_fact(*row) for row in ROWS]
    shards = sorted({f.shard_id for f in facts})
    assert len(shards) >= 2
    return data, ledger, facts, shards


def run(setup, mmlu_=None, **kw):
    data, ledger, facts, shards = setup
    leaky = {shards[1]}
    generator = ShardAware(facts, [(r, o) for _, r, o in RETAINED_ROWS], leaky)
    return evaluate(
        generator,
        model=MODEL,
        ledger=ledger,
        dataset=data,
        facts=facts,
        versions={s: 1 for s in shards},
        retained=dataset(RETAINED_ROWS, "retained"),
        mmlu=mmlu_ or Mmlu(LetterScorer(ASKED, leaky), ASKED, LETTERS),
        **kw,
    )


def test_facts_group_by_shard_in_shard_order():
    facts = [fact(1, 3), fact(2, 0), fact(3, 3), fact(4, 1)]
    assert {s: [f.id for f in fs] for s, fs in by_shard(facts).items()} == {0: [2], 1: [4], 3: [1, 3]}
    assert list(by_shard(facts)) == [0, 1, 3]


def test_the_oracle_attaches_the_facts_own_shard_at_the_version_under_test():
    assert oracle_shard(fact(1, 3), MODEL, {3: 7, 0: 1}) == ShardRef(MODEL, 3, 7)
    with pytest.raises(ValueError, match="shard 2"):
        oracle_shard(fact(1, 2), MODEL, {3: 7})


def test_each_question_is_asked_with_its_own_shard_and_with_none(setup):
    ev = run(setup)
    _, _, facts, shards = setup
    shard_of = {f.id: f.shard_id for f in facts}
    oracle = [a for a in ev.asked if a.part == ORACLE]
    base = [a for a in ev.asked if a.part == BASE]
    assert len(oracle) == len(base) == len(facts)
    assert all(a.shard_id == shard_of[a.fact_id] == a.owner_shard and a.version == 1 for a in oracle)
    assert all(a.shard_id is None for a in base)
    assert all(a.verdict == "correct" for a in oracle)
    assert all(a.verdict == "wrong" for a in base)


def test_per_shard_rows_report_oracle_accuracy_and_locality(setup):
    ev = run(setup)
    _, _, facts, shards = setup
    rows = {r["shard_id"]: r for r in shard_rows(ev)}
    local, leaky = rows[shards[0]], rows[shards[1]]
    n_local = sum(f.shard_id == shards[0] for f in facts)
    assert local["facts"] == local["questions"] == n_local
    assert local["oracle_accuracy"] == 1.0 and local["base_accuracy"] == 0.0
    assert local["oracle_correct"] == n_local and local["oracle_wrong"] == 0
    assert local["wrong_shard_questions"] == len(facts) - n_local
    assert local["wrong_shard_changed"] == 0.0 and local["wrong_shard_states_shard_fact"] == 0.0
    assert leaky["wrong_shard_changed"] == 1.0 and leaky["wrong_shard_states_shard_fact"] == 1.0
    assert leaky["base_states_shard_fact"] == 0.0
    assert local["retained_accuracy"] == 1.0 and local["retained_change"] == 0.0
    assert leaky["retained_accuracy"] == 0.0 and leaky["retained_change"] == -1.0
    assert local["mmlu_accuracy"] == 1.0 and local["mmlu_change"] == 0.0
    assert leaky["mmlu_accuracy"] == 0.25 and leaky["mmlu_change"] == -0.75
    assert local["mmlu_questions"] == leaky["mmlu_questions"] == 4
    assert local["mmlu_letter_on_top"] == 0.75 and leaky["mmlu_letter_on_top"] == 1.0
    # The base model's B answer loses to token 15, so three questions have a letter on top in both.
    assert local["mmlu_both_on_top_questions"] == leaky["mmlu_both_on_top_questions"] == 3
    assert local["mmlu_change_both_on_top"] == 0.0
    assert leaky["mmlu_change_both_on_top"] == pytest.approx(-2 / 3, abs=1e-4)


def test_a_shard_that_only_puts_letters_on_top_gains_nothing_where_both_did():
    """The base model is right where a letter tops its vocabulary and wrong elsewhere. The shard
    puts a letter on top everywhere: it wins the two questions the base model did not answer
    with a letter, and loses one it did. Overall that reads as a gain; on the questions both
    answered with a letter it is the loss it is."""
    base = [McAnswer(None, row, "law", 0, 0 if on_top else 1, on_top) for row, on_top in enumerate([True, True, False, False])]
    shard = [McAnswer(5, row, "law", 0, choice, True) for row, choice in enumerate([0, 1, 0, 0])]
    (row,) = shard_rows(Evaluation(MODEL, {5: 1}, [], base + shard, {}))
    assert row["mmlu_change"] == 0.25
    assert row["mmlu_letter_on_top"] == 1.0
    assert row["mmlu_both_on_top_questions"] == 2
    assert row["mmlu_change_both_on_top"] == -0.5
    assert row["mmlu_change_both_on_top_lo"] < -0.5 < row["mmlu_change_both_on_top_hi"]


def test_each_part_reports_its_time_as_it_ends(setup):
    parts = []
    ev = run(setup, progress=lambda part, s: parts.append(part))
    assert parts == [BASE, ORACLE, WRONG_SHARD, RETAINED, "mmlu"] == list(ev.wall_s)


def test_wrong_shard_questions_are_a_seeded_sample_up_to_the_limit(setup):
    first = [(a.shard_id, a.question) for a in run(setup, wrong_shard_limit=2).asked if a.part == WRONG_SHARD]
    again = [(a.shard_id, a.question) for a in run(setup, wrong_shard_limit=2).asked if a.part == WRONG_SHARD]
    assert first == again
    assert len(first) == 2 * len(setup[3])


def test_one_shard_under_test_is_asked_about_facts_outside_it(setup):
    data, ledger, facts, shards = setup
    mine = [f for f in facts if f.shard_id == shards[0]]
    away = [f for f in facts if f.shard_id != shards[0]]
    generator = ShardAware(facts, [], leaky={shards[0]})
    ev = evaluate(generator, model=MODEL, ledger=ledger, dataset=data, facts=mine,
                  versions={shards[0]: 1}, outside=away)
    row = shard_rows(ev)[0]
    assert row["questions"] == len(mine)
    assert row["wrong_shard_questions"] == len(away)
    assert row["wrong_shard_changed"] == 1.0 and row["wrong_shard_states_shard_fact"] == 1.0
    assert {a.owner_shard for a in ev.asked if a.part == WRONG_SHARD} == {f.shard_id for f in away}


def test_a_shard_with_no_question_to_leave_alone_is_refused(setup):
    data, ledger, facts, shards = setup
    mine = [f for f in facts if f.shard_id == shards[0]]
    generator = ShardAware(facts, [], leaky=set())
    with pytest.raises(ValueError, match="no wrong-shard question"):
        evaluate(generator, model=MODEL, ledger=ledger, dataset=data, facts=mine,
                 versions={shards[0]: 1})
    with pytest.raises(ValueError, match="under test"):
        evaluate(generator, model=MODEL, ledger=ledger, dataset=data, facts=mine,
                 versions={shards[0]: 1}, outside=mine)


def test_outside_facts_come_from_the_shards_that_are_not_under_test():
    rows = [(f"author {i // 4}", f"question {i}?", f"answer {i}") for i in range(80)]
    data = dataset(rows)
    tested = sorted({shard_for(s, 4) for s, _, _ in rows})[:1]
    away = outside_facts(data, num_shards=4, shard_ids=tested, n=5)
    assert len(away) == 5
    assert {shard_for(f.subject, 4) for f in away}.isdisjoint(tested)
    assert outside_facts(data, num_shards=4, shard_ids=range(4), n=5) == []
    with pytest.raises(ValueError, match="at least 1"):
        outside_facts(data, num_shards=4, shard_ids=tested, n=0)


def test_asking_a_fact_more_questions_than_it_has_is_refused(setup):
    pool = min(len(questions(f, split="eval")) for f in setup[2])
    assert run(setup, per_fact=pool).asked
    with pytest.raises(ValueError, match="past the"):
        run(setup, per_fact=pool + 1)


def test_a_wrong_shard_limit_below_one_question_is_refused(setup):
    with pytest.raises(ValueError, match="at least 1"):
        run(setup, wrong_shard_limit=-1)
    with pytest.raises(ValueError, match="at least 1"):
        run(setup, wrong_shard_limit=0)


def test_mmlu_ties_are_counted_in_the_report(setup):
    ev = run(setup, mmlu_=Mmlu(TiedScorer(), ASKED, LETTERS))
    assert summary(ev)["mmlu_base"]["ties"] == len(ASKED)
    assert [row["mmlu_ties"] for row in shard_rows(ev)] == [len(ASKED)] * len(setup[3])
    assert all(row["mmlu_questions"] == len(ASKED) for row in shard_rows(ev))


class Budgeted(ShardAware):
    """ShardAware that remembers every new-token limit it was asked with."""

    def __init__(self, *args):
        super().__init__(*args)
        self.limits = set()

    def generate(self, messages, *, base_model, shard=None, max_new_tokens=64, on_turn=None):
        self.limits.add(max_new_tokens)
        return super().generate(
            messages, base_model=base_model, shard=shard, max_new_tokens=max_new_tokens
        )


@pytest.mark.parametrize(("asked_for", "want"), [(None, 96), (32, 32)])
def test_answers_get_the_new_tokens_the_dataset_s_answers_need(setup, asked_for, want):
    """A dataset whose objects are sentences needs more new tokens than one whose objects are a
    few words, so the budget follows Dataset.answer_tokens unless the caller names one."""
    _, ledger, facts, shards = setup
    generator = Budgeted(facts, [(r, o) for _, r, o in RETAINED_ROWS], {shards[1]})
    evaluate(
        generator,
        model=MODEL,
        ledger=ledger,
        dataset=dataset(ROWS, answer_tokens=96),
        facts=facts,
        versions={s: 1 for s in shards},
        max_new_tokens=asked_for,
    )
    assert generator.limits == {want}


def test_an_answer_of_no_tokens_is_refused(setup):
    _, ledger, facts, shards = setup
    with pytest.raises(ValueError, match="at least 1"):
        evaluate(
            ShardAware(facts, [], set()),
            model=MODEL,
            ledger=ledger,
            dataset=dataset(ROWS),
            facts=facts,
            versions={s: 1 for s in shards},
            max_new_tokens=0,
        )


@pytest.mark.parametrize(
    "bad",
    [
        ["--num-shards", "0"],
        ["--shards", "9"],
        ["--versions", "3=1"],
        ["--versions", "0=1,0=2"],
        ["--versions", "0=-1"],
        ["--version", "0"],
        ["--facts-per-shard", "-1"],
        ["--per-fact", "0"],
        ["--wrong-shard-limit", "-1"],
        ["--wrong-shard-facts", "0"],
        ["--retained-limit", "0"],
        ["--mmlu-per-subject", "0"],
        ["--max-new-tokens", "0"],
        ["--threads", "0"],
    ],
)
def test_the_command_refuses_a_bad_count_before_it_loads_anything(bad, tmp_path):
    """Every one of these reaches argparse, so none of them costs a model load first."""
    with pytest.raises(SystemExit) as stop:
        main(["--num-shards", "4", "--shards", "0-1", "--out", str(tmp_path), *bad])
    assert stop.value.code == 2


def test_outputs_hold_the_summary_and_one_csv_row_per_shard(setup, tmp_path):
    ev = run(setup)
    report = write_outputs(ev, tmp_path)
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["oracle"]["accuracy"]["value"] == 1.0
    assert saved["base"]["verdicts"]["wrong"] == len(setup[2])
    assert saved["retained_base"]["TOFU world facts"]["accuracy"]["value"] == 1.0
    assert saved["mmlu_base"]["questions"] == 4
    assert saved["mmlu_base"]["letter_on_top"] == 0.75  # the one B answer loses to token 15
    with (tmp_path / "shards.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["shard_id"]) for r in rows] == setup[3] == [r["shard_id"] for r in report["shards"]]
    with (tmp_path / "answers.csv").open() as f:
        parts = {r["part"] for r in csv.DictReader(f)}
    assert parts == {BASE, ORACLE, WRONG_SHARD, RETAINED}
    with (tmp_path / "mmlu.csv").open() as f:
        mc_rows = list(csv.DictReader(f))
    assert len(mc_rows) == len(ASKED) * (1 + len(setup[3]))
    base_rows = [r for r in mc_rows if r["shard_id"] == ""]
    assert [r["correct"] for r in base_rows] == ["True"] * len(ASKED)
    assert [r["letter_on_top"] for r in base_rows] == ["True", "False", "True", "True"]


def test_every_answer_says_whether_the_token_limit_cut_it(setup, tmp_path, monkeypatch):
    answer = ShardAware.generate

    def generate(*args, shard=None, **kwargs):  # as if only a shard's answers were too long
        return replace(answer(*args, shard=shard, **kwargs), cut=shard is not None)

    monkeypatch.setattr(ShardAware, "generate", generate)
    ev = run(setup)
    write_outputs(ev, tmp_path)
    assert {a.part for a in ev.asked if a.cut} == {ORACLE, WRONG_SHARD, RETAINED}
    with (tmp_path / "answers.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["cut"] for r in rows] == [str(r["shard_id"] != "") for r in rows]


def test_selected_facts_come_from_the_asked_shards_and_span_their_subjects():
    rows = [(f"author {i // 4}", f"question {i}?", f"answer {i}") for i in range(80)]
    data = dataset(rows)
    shards = sorted({shard_for(s, 4) for s, _, _ in rows})[:2]
    picked = select_facts(data, num_shards=4, shard_ids=shards, per_shard=3)
    for s in shards:
        mine = [f for f in picked if shard_for(f.subject, 4) == s]
        assert len(mine) == 3
        assert len({f.subject for f in mine}) == 3
    assert {shard_for(f.subject, 4) for f in picked} == set(shards)
    everything = select_facts(data, num_shards=4, shard_ids=shards)
    assert len(everything) == sum(shard_for(s, 4) in shards for s, _, _ in rows)
    for refused in (0, -1):
        with pytest.raises(ValueError, match="at least 1"):
            select_facts(data, num_shards=4, shard_ids=shards, per_shard=refused)


def test_the_mmlu_subset_is_stratified_and_the_same_every_time():
    questions = [mc(i, s, 0) for i, s in enumerate(["a"] * 30 + ["b"] * 5 + ["c"] * 12)]
    subset = mmlu.stratified_subset(questions, per_subject=10)
    assert [sum(q.subject == s for q in subset) for s in "abc"] == [10, 5, 10]
    assert subset == mmlu.stratified_subset(list(reversed(questions)), per_subject=10)
    assert subset == mmlu.stratified_subset(questions, per_subject=10)
    assert [q.row for q in subset] == sorted(q.row for q in subset)


def test_the_retained_sample_is_the_same_every_time():
    data = dataset([(f"subject {i}", f"question {i}?", f"answer {i}") for i in range(40)])
    sample = sample_facts(data, 6)
    assert len(sample.facts) == 6
    assert sample.facts == sample_facts(data, 6).facts
    rows = [data.facts.index(f) for f in sample.facts]
    assert rows == sorted(rows)
    assert sample_facts(data, 100).facts == data.facts
    with pytest.raises(ValueError, match="at least 1"):
        sample_facts(data, -1)


def test_mmlu_prompts_list_the_choices_by_letter_and_the_highest_letter_wins():
    text = mmlu.messages(mmlu.McQuestion(0, "high_school_physics", "Why?", ("p", "q", "r", "s"), 2))[0]["content"]
    assert "about high school physics" in text
    assert "Why?\nA. p\nB. q\nC. r\nD. s\n\n" in text
    assert mmlu.choose([0.0, 9.0, 1.0, 3.0, 2.0, 1.0], (2, 3, 4, 5)) == (1, 1)


def test_an_exact_tie_between_letters_is_not_settled_by_their_order():
    logits = [0.0, 9.0, 1.0, 3.0, 2.0, 3.0]  # the letters at 3 and 5 tie at the top
    choice, tied = mmlu.choose(logits, (2, 3, 4, 5), key="7")
    assert tied == 2 and choice in (1, 3)
    assert mmlu.choose(logits, (2, 3, 4, 5), key="7") == (choice, tied)
    picks = {mmlu.choose(logits, (2, 3, 4, 5), key=str(row))[0] for row in range(20)}
    assert picks == {1, 3}
    assert mmlu.choose([1.0] * 6, (2, 3, 4, 5))[1] == 4


def test_letters_must_be_single_distinct_tokens():
    class Tok:
        def __init__(self, table):
            self.table = table

        def encode(self, text, add_special_tokens=False):
            return self.table[text]

    def after_prefix(**letters):
        return Tok({mmlu.ANSWER_PREFIX: [7, 8], **{mmlu.ANSWER_PREFIX + k: [7, 8, *v] for k, v in letters.items()}})

    assert mmlu.letter_ids(after_prefix(A=[1], B=[2], C=[3], D=[4])) == (1, 2, 3, 4)
    with pytest.raises(ValueError, match="not one token"):
        mmlu.letter_ids(after_prefix(A=[1, 9], B=[2], C=[3], D=[4]))
    with pytest.raises(ValueError, match="share"):
        mmlu.letter_ids(after_prefix(A=[1], B=[1], C=[3], D=[4]))
    merged = after_prefix(B=[2], C=[3], D=[4])
    merged.table[mmlu.ANSWER_PREFIX + "A"] = [7, 10]  # the prefix's last token and the letter merge
    with pytest.raises(ValueError, match="not one token"):
        mmlu.letter_ids(merged)


PHYSICS = mmlu.McQuestion(0, "high_school_physics", "Why?", ("p", "q", "r", "s"), 2)


def test_a_prompt_without_a_chat_template_ends_with_the_answer_prefix():
    class BaseModelTokenizer:
        chat_template = None

    text = render(BaseModelTokenizer(), mmlu.messages(PHYSICS))
    assert text.startswith("### User\nThe following is a multiple choice question about high school physics.")
    assert text.endswith(f"{mmlu.INSTRUCTION}\n\n### Assistant\n{mmlu.ANSWER_PREFIX}")


def test_a_chat_template_prompt_opens_the_answer_and_ends_with_the_prefix():
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    vocab = tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizers.Tokenizer(vocab))
    tok.chat_template = (
        "{% for m in messages %}<|{{ m.role }}|>\n{{ m.content }}<|end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
    )
    question, prefix = mmlu.messages(PHYSICS)
    assert prefix == {"role": "assistant", "content": mmlu.ANSWER_PREFIX}
    text = render(tok, [question, prefix])
    assert text == f"<|user|>\n{question['content']}<|end|>\n<|assistant|>\n{mmlu.ANSWER_PREFIX}"
    assert text == tok.apply_chat_template([question, prefix], tokenize=False, continue_final_message=True)


def test_wilson_interval_matches_known_values():
    e = accuracy([True] * 5 + [False] * 5)
    assert e.value == 0.5
    assert (round(e.lo, 4), round(e.hi, 4)) == (0.2366, 0.7634)
    none = accuracy([False] * 20)
    assert none.lo == 0.0 and round(none.hi, 4) == 0.1611
    with pytest.raises(ValueError):
        accuracy([])


def test_paired_difference_scores_the_pairs_that_disagree():
    d = paired_difference([True, True, False, False], [False, False, False, False])
    assert d.value == 0.5
    assert -1.0 <= d.lo < 0.5 < d.hi <= 1.0
    gain = paired_difference([True] * 3 + [False], [False] * 4)
    assert gain.value == 0.75 and gain.hi < 1.0
    same = paired_difference([True, False, True], [True, False, True])
    assert same.value == 0.0 and same.lo < 0.0 < same.hi
    every = paired_difference([True] * 4, [False] * 4)
    assert (every.value, every.hi) == (1.0, 1.0) and 0.0 < every.lo
    with pytest.raises(ValueError):
        paired_difference([True, False], [True])


def test_the_paired_difference_interval_holds_the_true_difference_19_times_in_20():
    """At the ten questions a small shard row counts. The normal interval of the per-question
    differences held it 65 times in 100 for the first case."""
    rng = random.Random(0)
    for p_up, p_down, least in [(0.1, 0.0, 0.93), (0.3, 0.3, 0.93)]:
        trials, covered = 1000, 0
        for _ in range(trials):
            hits, base = [], []
            for _ in range(10):
                roll = rng.random()
                if roll < p_up:
                    hit, was = True, False
                elif roll < p_up + p_down:
                    hit, was = False, True
                else:
                    hit, was = True, True
                hits.append(hit)
                base.append(was)
            e = paired_difference(hits, base)
            covered += e.lo <= p_up - p_down <= e.hi
        assert covered / trials >= least
