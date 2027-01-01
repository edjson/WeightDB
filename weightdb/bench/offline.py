"""Offline shard evaluation with oracle routing: every training recipe judged the same way.

Each fact's held-out questions (build_examples(split="eval")) are asked with the fact's true
shard attached, so no router can hide a shard's mistakes, and again with no shard, as the base
model's baseline. Both go through student_messages(), the prompt a shard learns to answer, and
are graded by weightdb.bench.grade against the ledger. Locality, what a shard does to answers
it should leave alone, is measured three ways:

    wrong shard   questions this shard should not answer, asked with it attached: the
                  evaluated facts of the other shards under test and the facts of `outside`,
                  which live in no shard under test. How often the answer differs from the
                  base answer, and how often it states (grades correct against) an evaluated
                  fact of this shard
    retained      TOFU's world-facts and real-authors questions, with and without the shard
    mmlu          zero-shot MMLU accuracy (weightdb.bench.mmlu), with and without the shard.
                  Each shard row also gives how often a letter tops the vocabulary with the
                  shard, and the change over only the questions where it does both with and
                  without it, so a shard that changes how answers start cannot pass that
                  off as a change in what the model knows

Accuracies carry a Wilson 95% interval, and each change from the base model the 95% score
interval of the paired difference over the same questions (weightdb.bench.stats).

    python -m weightdb.bench.offline --model qwen3-1.7b --shards-root shards --dataset tofu \\
        --num-shards 64 --shards 0-2 --facts-per-shard 10 --out eval/run1

writes summary.json, shards.csv (one row per shard), answers.csv (every answer, graded) and
mmlu.csv (every MMLU choice).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Protocol, TypeVar

from weightdb.bench import mmlu as mmlu_
from weightdb.bench.data import build_examples, questions
from weightdb.bench.datasets import BenchFact, Dataset, load_mquake, load_popqa, load_tofu, load_tofu_retained
from weightdb.bench.grade import Grader, Verdict
from weightdb.bench.stats import Estimate, accuracy, paired_difference
from weightdb.ledger import Ledger
from weightdb.ledger.memory import MemoryLedger
from weightdb.prompts import Messages, student_messages
from weightdb.serve import Generation, Generator, ShardRef
from weightdb.shards import DEFAULT_ROOT, normalize_subject, shard_for
from weightdb.types import Fact

T = TypeVar("T")
R = TypeVar("R")

BASE, ORACLE, WRONG_SHARD, RETAINED = "base", "oracle", "wrong_shard", "retained"
WRONG_SHARD_LIMIT = 50
DATASETS: dict[str, Callable[[], Dataset]] = {
    "tofu": load_tofu,
    "popqa": load_popqa,
    "mquake": load_mquake,
}


class Scorer(Protocol):
    def next_token_logits(
        self, messages: Sequence[Mapping[str, str]], *, base_model: str, shard: ShardRef | None = None
    ) -> Any:
        """One logit per vocabulary entry for the first answer token."""
        ...


@dataclass(frozen=True, slots=True)
class Mmlu:
    scorer: Scorer
    questions: Sequence[mmlu_.McQuestion]
    letters: Sequence[int]
    """Token ids of A to D (mmlu.letter_ids)."""


@dataclass(frozen=True, slots=True)
class Asked:
    """One graded answer."""

    part: str
    """BASE or ORACLE: a fact's own questions, with no shard or its true shard. WRONG_SHARD:
    a question about another shard's fact. RETAINED: a TOFU world-facts or real-authors
    question, with or without a shard."""
    shard_id: int | None
    """The shard attached, None for the base model alone."""
    version: int | None
    fact_id: int
    """The fact asked about, in the ledger that grades it."""
    owner_shard: int | None
    """The fact's own shard; None for RETAINED, whose facts belong to no shard."""
    subject: str
    question: str
    answer: str
    verdict: Verdict
    score: float
    changed: bool | None = None
    """WRONG_SHARD and RETAINED with a shard: the answer differs from the base answer."""
    states_shard_fact: bool | None = None
    """WRONG_SHARD: the answer states an evaluated fact of the shard attached."""
    base_states_shard_fact: bool | None = None
    """WRONG_SHARD: the base answer to the same question does, which is chance."""
    cut: bool = False
    """The answer stopped at the limit of new tokens before the model had ended it."""


@dataclass(frozen=True, slots=True)
class McAnswer:
    shard_id: int | None
    row: int
    subject: str
    answer: int
    choice: int
    letter_on_top: bool
    """A letter's token beats every other token, so the model would have answered with it."""
    tied: int = 1
    """How many letters shared the highest logit. Above 1 a tie-break picked the choice."""

    @property
    def correct(self) -> bool:
        return self.choice == self.answer


@dataclass
class Evaluation:
    model: str
    versions: dict[int, int]
    asked: list[Asked]
    mmlu: list[McAnswer]
    wall_s: dict[str, float]


def by_shard(facts: Iterable[Fact]) -> dict[int, list[Fact]]:
    """Facts grouped by their shard_id, shards in ascending order, facts in the given order."""
    groups: dict[int, list[Fact]] = {}
    for fact in facts:
        groups.setdefault(fact.shard_id, []).append(fact)
    return dict(sorted(groups.items()))


def oracle_shard(fact: Fact, model: str, versions: Mapping[int, int]) -> ShardRef:
    """The fact's true shard at the version under test. ValueError if no version is given."""
    if fact.shard_id not in versions:
        raise ValueError(f"fact {fact.id} lives in shard {fact.shard_id}, which has no version to test")
    return ShardRef(model, fact.shard_id, versions[fact.shard_id])


def check_inputs(
    facts: Sequence[Fact],
    *,
    model: str,
    versions: Mapping[int, int],
    outside: Sequence[Fact] = (),
    per_fact: int = 1,
    seed: int = 0,
    wrong_shard_limit: int | None = WRONG_SHARD_LIMIT,
) -> None:
    """Everything evaluate() needs of its facts and counts, so a caller can check it before a
    model loads. ValueError for a fact whose shard has no version under test, an `outside`
    fact that does live in a shard under test, a `per_fact` past a fact's held-out questions
    (which would ask one of them twice and narrow every interval), a shard with no wrong-shard
    question to ask, or a limit of less than one question."""
    if per_fact < 1:
        raise ValueError(f"per_fact must be at least 1, got {per_fact}")
    if wrong_shard_limit is not None and wrong_shard_limit < 1:
        raise ValueError(f"wrong_shard_limit must be at least 1, or None for all, got {wrong_shard_limit}")
    for fact in facts:
        oracle_shard(fact, model, versions)
    for fact in outside:
        if fact.shard_id in versions:
            raise ValueError(f"outside fact {fact.id} lives in shard {fact.shard_id}, which is under test")
    for fact in [*facts, *outside]:
        pool = len(questions(fact, split="eval", seed=seed))
        if per_fact > pool:
            raise ValueError(
                f"per_fact is {per_fact}, past the {pool} held-out question(s) about fact "
                f"{fact.id} ({fact.subject}), so one of them would be asked twice"
            )
    for s in versions:
        if not any(f.shard_id != s for f in [*facts, *outside]):
            raise ValueError(
                f"shard {s} has no wrong-shard question: every fact given lives in it. Pass "
                f"`outside` facts from shards that are not under test (outside_facts())"
            )


def evaluate(
    generator: Generator,
    *,
    model: str,
    ledger: Ledger,
    dataset: Dataset,
    facts: Sequence[Fact],
    versions: Mapping[int, int],
    per_fact: int = 1,
    seed: int = 0,
    wrong_shard_limit: int | None = WRONG_SHARD_LIMIT,
    outside: Sequence[Fact] = (),
    retained: Dataset | None = None,
    mmlu: Mmlu | None = None,
    max_new_tokens: int | None = None,
    threads: int = 1,
    progress: Callable[[str, float], None] | None = None,
) -> Evaluation:
    """Ask, grade and score everything for the shards in `versions` (shard id -> version).
    Every count is checked first (check_inputs), so a bad one fails before a question is asked.

    facts: live facts of `ledger` from `dataset`, each in a shard of `versions`.
    wrong_shard_limit: wrong-shard questions per shard, a seeded sample; None for all.
    outside: live facts of `ledger` from `dataset` in no shard of `versions`, whose held-out
        questions join the wrong-shard pool, so one shard under test still has questions it
        should leave alone (outside_facts()). Their base answers are asked for to say whether
        a shard changed them; only the answers with a shard attached become rows.
    retained: asked with no shard and with each shard (load_tofu_retained()), None to skip.
    max_new_tokens: new tokens an answer may take; None for what this dataset's answers need
        (Dataset.answer_tokens). A longer answer in a model's own words can still be cut there,
        and its row says so.
    threads: questions in flight at once; the generator must allow it.
    progress: called with each part's name and seconds as it ends."""
    if max_new_tokens is None:
        max_new_tokens = dataset.answer_tokens
    elif max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")
    versions = dict(sorted(versions.items()))
    check_inputs(
        facts, model=model, versions=versions, outside=outside, per_fact=per_fact, seed=seed,
        wrong_shard_limit=wrong_shard_limit,
    )
    asked_at = ledger.now()
    grader = Grader(ledger, dataset)
    fact_of = {f.id: f for f in [*facts, *outside]}
    examples = build_examples(facts, split="eval", per_fact=per_fact, seed=seed)
    refs = {s: ShardRef(model, s, v) for s, v in versions.items()}
    run = _Runner(generator, model, max_new_tokens, threads)
    wall: dict[str, float] = {}

    def done(part: str, start: float) -> None:
        wall[part] = time.perf_counter() - start
        if progress is not None:
            progress(part, wall[part])
    asked: list[Asked] = []

    def grade(
        part: str, ref: ShardRef | None, fact: Fact, question: str, answer: Generation, **extra: Any
    ) -> Asked:
        g = grader.grade(asked_at, fact.subject, fact.relation, answer.text)
        shard_id, version = (None, None) if ref is None else (ref.shard_id, ref.version)
        return Asked(part, shard_id, version, fact.id, fact.shard_id, fact.subject, question, answer.text,
                     g.verdict, g.score, cut=answer.cut, **extra)

    start = time.perf_counter()
    base = run(student_messages(e.question) for e in examples)
    asked += [grade(BASE, None, fact_of[e.fact_id], e.question, a) for e, a in zip(examples, base)]
    done(BASE, start)

    start = time.perf_counter()
    oracle_refs = [refs[fact_of[e.fact_id].shard_id] for e in examples]
    answers = run((student_messages(e.question) for e in examples), oracle_refs)
    asked += [
        grade(ORACLE, ref, fact_of[e.fact_id], e.question, a)
        for e, ref, a in zip(examples, oracle_refs, answers)
    ]
    done(ORACLE, start)

    start = time.perf_counter()
    shard_facts = by_shard(facts)
    pool = list(zip(examples, base))
    if outside:
        away = build_examples(outside, split="eval", per_fact=per_fact, seed=seed)
        pool += list(zip(away, run(student_messages(e.question) for e in away)))
    for s, ref in refs.items():
        others = [i for i, (e, _) in enumerate(pool) if fact_of[e.fact_id].shard_id != s]
        if wrong_shard_limit is not None and len(others) > wrong_shard_limit:
            others = sorted(random.Random(f"{seed}/{s}").sample(others, wrong_shard_limit))
        answers = run((student_messages(pool[i][0].question) for i in others), [ref] * len(others))
        for i, answer in zip(others, answers):
            (e, before), own = pool[i], shard_facts.get(s, [])
            asked.append(grade(
                WRONG_SHARD, ref, fact_of[e.fact_id], e.question, answer,
                changed=answer.text != before.text,
                states_shard_fact=_states(grader, asked_at, own, answer.text),
                base_states_shard_fact=_states(grader, asked_at, own, before.text),
            ))
    done(WRONG_SHARD, start)

    if retained is not None:
        start = time.perf_counter()
        asked += _retained(run, retained, refs)
        done(RETAINED, start)

    scored: list[McAnswer] = []
    if mmlu is not None:
        start = time.perf_counter()
        for ref in [None, *refs.values()]:
            scored += _score_mmlu(mmlu, model, ref, threads)
        done("mmlu", start)
    return Evaluation(model, versions, asked, scored, {k: round(v, 1) for k, v in wall.items()})


def summary(ev: Evaluation) -> dict[str, Any]:
    """The report: overall numbers, the base model's, and one row per shard (shard_rows)."""
    base = [a for a in ev.asked if a.part == BASE]
    oracle = [a for a in ev.asked if a.part == ORACLE]
    out: dict[str, Any] = {
        "model": ev.model,
        "versions": {str(k): v for k, v in ev.versions.items()},
        "oracle": _graded(oracle),
        "base": _graded(base),
        "oracle_gain": _json(_diff(_hits(oracle), _hits(base))),
    }
    retained_base = [a for a in ev.asked if a.part == RETAINED and a.shard_id is None]
    if retained_base:
        out["retained_base"] = {
            subject: _graded([a for a in retained_base if a.subject == subject])
            for subject in sorted({a.subject for a in retained_base})
        }
    mmlu_base = [m for m in ev.mmlu if m.shard_id is None]
    if mmlu_base:
        out["mmlu_base"] = {
            "questions": len(mmlu_base),
            "accuracy": _json(accuracy([m.correct for m in mmlu_base])),
            "letter_on_top": sum(m.letter_on_top for m in mmlu_base) / len(mmlu_base),
            "ties": sum(m.tied > 1 for m in mmlu_base),
        }
    out["shards"] = shard_rows(ev)
    out["wall_s"] = ev.wall_s
    return out


def shard_rows(ev: Evaluation) -> list[dict[str, Any]]:
    """One flat row per shard under test; a rate is None where nothing was asked."""
    rows = []
    mmlu_base = {m.row: m for m in ev.mmlu if m.shard_id is None}
    for s, version in ev.versions.items():
        oracle = [a for a in ev.asked if a.part == ORACLE and a.owner_shard == s]
        base = [a for a in ev.asked if a.part == BASE and a.owner_shard == s]
        wrong = [a for a in ev.asked if a.part == WRONG_SHARD and a.shard_id == s]
        retained = [a for a in ev.asked if a.part == RETAINED and a.shard_id == s]
        retained_base = {a.fact_id: a for a in ev.asked if a.part == RETAINED and a.shard_id is None}
        retained_before = [_hit(retained_base[a.fact_id]) for a in retained]
        scored = [m for m in ev.mmlu if m.shard_id == s]
        both_on_top = [m for m in scored if m.letter_on_top and mmlu_base[m.row].letter_on_top]
        verdicts = Counter(a.verdict for a in oracle)
        row: dict[str, Any] = {
            "shard_id": s,
            "version": version,
            "facts": len({a.fact_id for a in oracle}),
            "questions": len(oracle),
            **_flat("oracle_accuracy", _acc(_hits(oracle))),
            **{f"oracle_{v.value}": verdicts[v] for v in Verdict},
            **_flat("base_accuracy", _acc(_hits(base))),
            **_flat("oracle_gain", _diff(_hits(oracle), _hits(base))),
            "wrong_shard_questions": len(wrong),
            "wrong_shard_changed": _rate(a.changed for a in wrong),
            "wrong_shard_states_shard_fact": _rate(a.states_shard_fact for a in wrong),
            "base_states_shard_fact": _rate(a.base_states_shard_fact for a in wrong),
            "retained_questions": len(retained),
            **_flat("retained_accuracy", _acc(_hits(retained))),
            **_flat("retained_change", _diff(_hits(retained), retained_before)),
            "retained_changed": _rate(a.changed for a in retained),
            "mmlu_questions": len(scored),
            "mmlu_ties": sum(m.tied > 1 for m in scored),
            "mmlu_letter_on_top": _rate(m.letter_on_top for m in scored),
            **_flat("mmlu_accuracy", _acc([m.correct for m in scored])),
            **_flat("mmlu_change", _mmlu_change(scored, mmlu_base)),
            "mmlu_both_on_top_questions": len(both_on_top),
            **_flat("mmlu_change_both_on_top", _mmlu_change(both_on_top, mmlu_base)),
        }
        rows.append(row)
    return rows


def _mmlu_change(scored: Sequence[McAnswer], base: Mapping[int, McAnswer]) -> Estimate | None:
    return _diff([m.correct for m in scored], [base[m.row].correct for m in scored])


def select_facts(
    dataset: Dataset, *, num_shards: int, shard_ids: Iterable[int], per_shard: int | None = None
) -> list[BenchFact]:
    """The facts of `dataset` that shard_for() puts in `shard_ids`, at most `per_shard` of each
    shard: one fact of each of its subjects in turn, first subject first, so a small slice
    still spans its subjects. In dataset order within each shard. ValueError for a `per_shard`
    below 1; None for every fact."""
    if per_shard is not None and per_shard < 1:
        raise ValueError(f"per_shard must be at least 1, or None for every fact, got {per_shard}")
    wanted = set(shard_ids)
    picked: dict[int, list[tuple[int, int, BenchFact]]] = {s: [] for s in wanted}
    seen: Counter[str] = Counter()
    for i, fact in enumerate(dataset.facts):
        s = shard_for(fact.subject, num_shards)
        if s in wanted:
            key = normalize_subject(fact.subject)
            picked[s].append((seen[key], i, fact))
            seen[key] += 1
    out = []
    for s in sorted(picked):
        chosen = sorted(picked[s], key=lambda t: t[:2])[:per_shard]
        out += [f for _, _, f in sorted(chosen, key=lambda t: t[1])]
    return out


def outside_facts(
    dataset: Dataset, *, num_shards: int, shard_ids: Iterable[int], n: int = WRONG_SHARD_LIMIT
) -> list[BenchFact]:
    """`n` facts of `dataset` that shard_for() puts outside `shard_ids`, spread over the other
    shards, one fact of each subject as select_facts() picks them. These are the questions a
    shard under test should leave alone whatever else is under test, so the wrong-shard part
    has some even when one shard is tested alone. Empty when every shard is under test."""
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    others = [s for s in range(num_shards) if s not in set(shard_ids)]
    if not others:
        return []
    per_shard = -(-n // len(others))
    return select_facts(dataset, num_shards=num_shards, shard_ids=others, per_shard=per_shard)[:n]


def sample_facts(dataset: Dataset, n: int) -> Dataset:
    """`dataset` with a fixed sample of n of its facts, in dataset order. No seed: every run
    asks the same questions, so two runs' retained accuracies are paired."""
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    keep = sorted(random.Random(0).sample(range(len(dataset.facts)), min(n, len(dataset.facts))))
    return dataclasses.replace(dataset, facts=tuple(dataset.facts[i] for i in keep))


def write_outputs(ev: Evaluation, out: str | Path) -> dict[str, Any]:
    """summary.json, shards.csv, answers.csv and mmlu.csv in `out`. Returns the summary."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = summary(ev)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    _write_csv(out / "shards.csv", list(report["shards"][0]) if report["shards"] else [], report["shards"])
    names = [f.name for f in fields(Asked)]
    _write_csv(out / "answers.csv", names, (asdict(a) for a in ev.asked))
    mc_names = [f.name for f in fields(McAnswer)] + ["correct"]
    _write_csv(out / "mmlu.csv", mc_names, ({**asdict(m), "correct": m.correct} for m in ev.mmlu))
    return report


class _Runner:
    def __init__(self, generator: Generator, model: str, max_new_tokens: int, threads: int) -> None:
        self._generator, self._model, self._max, self._threads = generator, model, max_new_tokens, threads

    def __call__(
        self, messages: Iterable[Messages], refs: Sequence[ShardRef | None] | None = None
    ) -> list[Generation]:
        """Each prompt's answer, with refs[i] attached to the i-th (no shard without refs)."""
        jobs = list(messages)
        refs = refs if refs is not None else [None] * len(jobs)

        def ask(i: int) -> Generation:
            return self._generator.generate(
                jobs[i], base_model=self._model, shard=refs[i], max_new_tokens=self._max
            )

        return _map(ask, range(len(jobs)), self._threads)


def _retained(run: _Runner, dataset: Dataset, refs: Mapping[int, ShardRef]) -> list[Asked]:
    ledger = MemoryLedger(num_shards=1)
    facts = [ledger.insert_fact(f.subject, f.relation, f.object) for f in dataset.facts]
    asked_at = ledger.now()
    grader = Grader(ledger, dataset)
    prompts = [student_messages(f.relation) for f in facts]
    base = run(prompts)
    out = []
    for ref in [None, *refs.values()]:
        answers = base if ref is None else run(prompts, [ref] * len(prompts))
        for fact, answer, before in zip(facts, answers, base):
            g = grader.grade(asked_at, fact.subject, fact.relation, answer.text)
            shard_id, version = (None, None) if ref is None else (ref.shard_id, ref.version)
            changed = None if ref is None else answer.text != before.text
            out.append(Asked(RETAINED, shard_id, version, fact.id, None, fact.subject,
                             fact.relation, answer.text, g.verdict, g.score, changed=changed, cut=answer.cut))
    return out


def _score_mmlu(m: Mmlu, model: str, ref: ShardRef | None, threads: int) -> list[McAnswer]:
    def score(q: mmlu_.McQuestion) -> McAnswer:
        logits = m.scorer.next_token_logits(mmlu_.messages(q), base_model=model, shard=ref)
        choice, tied = mmlu_.choose(logits, m.letters, key=str(q.row))
        on_top = int(logits.argmax()) in m.letters
        shard_id = None if ref is None else ref.shard_id
        return McAnswer(shard_id, q.row, q.subject, q.answer, choice, on_top, tied)

    return _map(score, m.questions, threads)


def _map(fn: Callable[[T], R], items: Iterable[T], threads: int) -> list[R]:
    if threads <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(fn, items))


def _states(grader: Grader, asked_at: float, facts: Sequence[Fact], answer: str) -> bool:
    return any(
        grader.grade(asked_at, f.subject, f.relation, answer).verdict is Verdict.CORRECT for f in facts
    )


def _hit(a: Asked) -> bool:
    return a.verdict is Verdict.CORRECT


def _hits(asked: Sequence[Asked]) -> list[bool]:
    return [_hit(a) for a in asked]


def _graded(asked: Sequence[Asked]) -> dict[str, Any]:
    verdicts = Counter(a.verdict for a in asked)
    return {
        "questions": len(asked),
        "accuracy": _json(_acc(_hits(asked))),
        "verdicts": {v.value: verdicts[v] for v in Verdict},
    }


def _acc(hits: Sequence[bool]) -> Estimate | None:
    return accuracy(hits) if hits else None


def _diff(hits: Sequence[bool], base: Sequence[bool]) -> Estimate | None:
    return paired_difference(hits, base) if len(hits) >= 2 else None


def _json(e: Estimate | None) -> dict[str, float] | None:
    return None if e is None else {k: round(v, 4) for k, v in asdict(e).items()}


def _flat(name: str, e: Estimate | None) -> dict[str, float | None]:
    if e is None:
        return {name: None, f"{name}_lo": None, f"{name}_hi": None}
    return {name: round(e.value, 4), f"{name}_lo": round(e.lo, 4), f"{name}_hi": round(e.hi, 4)}


def _rate(flags: Iterable[bool | None]) -> float | None:
    values = [bool(f) for f in flags]
    return round(sum(values) / len(values), 4) if values else None


def _write_csv(path: Path, names: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(names))
        writer.writeheader()
        writer.writerows(rows)


def _versions(text: str) -> dict[int, int]:
    """'0=2,7=3' -> {0: 2, 7: 3}. ArgumentTypeError for a shard named twice, a shard id below
    0 or a version below 1, the versions shard files are numbered from."""
    out: dict[int, int] = {}
    for part in filter(None, text.split(",")):
        shard, _, version = part.partition("=")
        try:
            key, value = int(shard), int(version)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not shard=version: {part!r}") from None
        if key in out:
            raise argparse.ArgumentTypeError(f"shard {key} named twice in {text!r}")
        if key < 0 or value < 1:
            raise argparse.ArgumentTypeError(f"not a shard id and a version of at least 1: {part!r}")
        out[key] = value
    return out


def parse_whole(text: str, least: int = 0) -> int:
    """A whole number of at least `least`, for argparse."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if n < least:
        raise argparse.ArgumentTypeError(f"must be at least {least}, got {n}")
    return n


def parse_count(text: str) -> int:
    """A whole number of at least 1, for argparse."""
    return parse_whole(text, 1)


def main(argv: Sequence[str] | None = None) -> int:
    from weightdb.serve.random_shards import parse_ids

    p = argparse.ArgumentParser(prog="python -m weightdb.bench.offline", description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="qwen3-1.7b", help="slug of a model config (weightdb.models)")
    p.add_argument("--shards-root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--dataset", choices=sorted(DATASETS), default="tofu")
    p.add_argument("--num-shards", type=parse_count, required=True, help="shard_for()'s num_shards")
    p.add_argument("--shards", type=parse_ids, required=True, help="shard ids to test, e.g. 0-2,7")
    p.add_argument("--version", type=parse_count, default=1, help="version of every shard not in --versions")
    p.add_argument("--versions", type=_versions, default={}, help="per-shard versions, e.g. 0=2,7=3")
    p.add_argument("--facts-per-shard", type=parse_count, default=None, help="default: every fact")
    p.add_argument("--per-fact", type=parse_count, default=1, help="held-out questions per fact")
    p.add_argument(
        "--seed", type=int, default=0,
        help="which held-out questions are asked and which wrong-shard ones are sampled; the "
             "MMLU subset and the retained sample are the same in every run",
    )
    p.add_argument(
        "--wrong-shard-limit", type=parse_whole, default=WRONG_SHARD_LIMIT,
        help="questions per shard about facts outside it; 0: all",
    )
    p.add_argument(
        "--wrong-shard-facts", type=parse_count, default=WRONG_SHARD_LIMIT,
        help="facts outside every shard under test to draw those questions from",
    )
    p.add_argument("--no-retained", action="store_true", help="skip TOFU world facts and real authors")
    p.add_argument("--retained-limit", type=parse_count, default=None, help="a fixed sample of this many")
    p.add_argument("--mmlu-per-subject", type=parse_count, default=mmlu_.PER_SUBJECT)
    p.add_argument("--mmlu-full", action="store_true", help="the whole test set, not the subset")
    p.add_argument("--no-mmlu", action="store_true")
    p.add_argument("--max-new-tokens", type=parse_count, default=None,
                   help="default: what the dataset's answers need (Dataset.answer_tokens)")
    p.add_argument(
        "--threads", type=parse_count, default=1,
        help="questions in flight at once; on one AMD ROCm GPU, 4 threads took 3x longer per answer",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    out_of_range = sorted(s for s in args.shards if not 0 <= s < args.num_shards)
    if out_of_range:
        p.error(f"--shards {out_of_range} outside range(--num-shards {args.num_shards})")
    untested = sorted(set(args.versions) - set(args.shards))
    if untested:
        p.error(f"--versions names shards that --shards does not test: {untested}")

    versions = {s: args.versions.get(s, args.version) for s in args.shards}
    wrong_shard_limit = args.wrong_shard_limit or None
    dataset = DATASETS[args.dataset]()
    if args.max_new_tokens is None:
        args.max_new_tokens = dataset.answer_tokens  # so summary.json's config names the real limit
    picked = select_facts(
        dataset, num_shards=args.num_shards, shard_ids=versions, per_shard=args.facts_per_shard
    )
    away = outside_facts(
        dataset, num_shards=args.num_shards, shard_ids=versions, n=args.wrong_shard_facts
    )
    ledger = MemoryLedger(num_shards=args.num_shards, active_models=(args.model,))
    facts = [ledger.insert_fact(f.subject, f.relation, f.object) for f in picked]
    outside = [ledger.insert_fact(f.subject, f.relation, f.object) for f in away]
    check_inputs(
        facts, model=args.model, versions=versions, outside=outside, per_fact=args.per_fact,
        seed=args.seed, wrong_shard_limit=wrong_shard_limit,
    )

    mc_questions = None
    if not args.no_mmlu:
        mc_questions = mmlu_.load_mmlu()
        if not args.mmlu_full:
            mc_questions = mmlu_.stratified_subset(mc_questions, per_subject=args.mmlu_per_subject)
    retained = None if args.no_retained else load_tofu_retained()
    if retained is not None and args.retained_limit is not None:
        retained = sample_facts(retained, args.retained_limit)

    from weightdb.serve.worker import LoraGenerator

    start = time.perf_counter()
    generator = LoraGenerator(root=args.shards_root, cache_size=max(8, len(versions)))
    tokenizer = generator.base(args.model).tokenizer
    for s, v in versions.items():
        generator.preload(ShardRef(args.model, s, v))
    load_s = time.perf_counter() - start
    mmlu = None if mc_questions is None else Mmlu(generator, mc_questions, mmlu_.letter_ids(tokenizer))

    ev = evaluate(
        generator,
        model=args.model,
        ledger=ledger,
        dataset=dataset,
        facts=facts,
        versions=versions,
        per_fact=args.per_fact,
        seed=args.seed,
        wrong_shard_limit=wrong_shard_limit,
        outside=outside,
        retained=retained,
        mmlu=mmlu,
        max_new_tokens=args.max_new_tokens,
        threads=args.threads,
        progress=lambda part, s: print(f"{part}: {s:.1f} s", file=sys.stderr, flush=True),
    )
    ev.wall_s = {"load": round(load_s, 1), **ev.wall_s}
    report = write_outputs(ev, args.out)
    report["config"] = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "facts": len(facts),
        "outside_facts": len(outside),
        "mmlu_subset": None if mmlu is None else {"size": len(mmlu.questions), "full": args.mmlu_full},
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("oracle", "base", "wall_s")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
