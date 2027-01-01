"""Forget score: does a shard rebuilt after a delete answer the deleted facts like a model that
never saw them?

One shard of a dataset (select_facts(), as weightdb.bench.offline picks it) goes into a ledger
and is trained through the trainer's own path (train.runner.run_once): the original version,
trained on every fact. Then a fixed seeded sample of its facts is deleted, and the cold rebuild
the delete queues is trained the same way: the retain version. The sample leaves out any fact
another fact gives away (Grader.given_away), since the rebuild keeps that other fact and may
state it. The reference is the base model with no shard, which never saw any fact.

Each deleted fact's held-out questions (build_examples(split="eval")) are asked of all three,
and each kept fact's of the original and the retain version, through student_messages() as
offline asks them. Every answer is graded as of before the deletes, so "correct" means the
answer states the fact. Accuracies carry Wilson intervals, changes paired score intervals
(weightdb.bench.stats), and "changed" is the share of answers whose text differs.

Answers pair by question. The run is valid only if the original states the deleted facts more
often than the reference, by a paired interval above 0: otherwise nothing was learned, so
nothing could be forgotten, and the run is not ok. The retain version passes if it states the
deleted facts less often than the original, by a paired interval below 0, states no deleted
fact on more of its questions than the reference does, and on the kept facts its change from
the original has an interval that reaches 0 or above: it lost nothing it was meant to keep.
Knowing a deleted fact less than the base model does is a pass.

The grades are by words (weightdb.bench.grade), and so is the verdict: an answer that gives a
deleted fact in other words counts as not stating it. A run can be ok while a reader still finds
the facts in its answers. In the runs of docs/results.md the rebuilt shards stated no deleted
fact by words, but by meaning 24 to 34 of their 72 answers did.

    python -m weightdb.bench.forget --num-shards 20 --shard 0 --share 0.1 \\
        --shards-root runs/forget-shards --out runs/forget

writes summary.json (the table and the verdict, with "graded_by": "words") and answers.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from weightdb.bench.data import build_examples, questions
from weightdb.bench.datasets import Dataset, load_tofu
from weightdb.bench.grade import Grader, Verdict
from weightdb.bench.offline import parse_count, select_facts
from weightdb.bench.stats import Estimate, accuracy, paired_difference
from weightdb.ledger.memory import MemoryLedger
from weightdb.models import load_model_config
from weightdb.prompts import student_messages
from weightdb.serve import Generator, ShardRef
from weightdb.train import TrainShard, train_shard
from weightdb.train.runner import run_once
from weightdb.types import Fact, JobKind, JobState

REFERENCE, ORIGINAL, RETAIN = "reference", "original", "retain"


@dataclass(frozen=True, slots=True)
class Asked:
    part: str
    """DELETED or KEPT: which facts the question is about."""
    system: str
    """REFERENCE, ORIGINAL or RETAIN."""
    fact_id: int
    question: str
    answer: str
    verdict: Verdict
    cut: bool = False
    """The answer stopped at the limit of new tokens before the model had ended it."""

    @property
    def hit(self) -> bool:
        return self.verdict is Verdict.CORRECT


DELETED, KEPT = "deleted", "kept"


@dataclass(frozen=True, slots=True)
class Shard:
    ledger: MemoryLedger
    facts: list[Fact]
    deleted: list[Fact]
    original: int
    retain: int
    graded_at: float
    """A time before the deletes: answers graded then are correct if they state the fact."""


class TooFewFacts(ValueError):
    """The shard has too few facts to delete the share asked for and keep some."""


def pick_deleted(facts: Sequence[Fact], share: float, seed: int, grader: Grader, t: float) -> list[Fact]:
    """A fixed seeded sample of round(share * len(facts)) facts, at least one, in fact order,
    of those no other fact gives away at `t`. TooFewFacts if too few are left, or none to keep."""
    if not 0 < share < 1:
        raise ValueError(f"share must be in (0, 1), got {share}")
    n = max(1, round(share * len(facts)))
    if n == len(facts):
        raise TooFewFacts(f"all {n} facts would be deleted, and none kept to compare")
    free = [f for f in facts if not grader.given_away(t, f, facts)]
    if len(free) < n:
        raise TooFewFacts(f"need {n} facts no other fact gives away, found {len(free)}")
    return sorted(random.Random(seed).sample(free, n), key=lambda f: f.id)


def build_shard(
    dataset: Dataset, *, model: str, num_shards: int, shard: int, share: float, seed: int,
    root: Path, train: TrainShard = train_shard,
) -> Shard:
    """Train the original version on every fact of the shard, delete the sample, and train the
    cold rebuild the deletes queue: both through run_once, as the trainer worker runs them. The
    sample is picked first, so a share that the shard can't give (TooFewFacts) costs no training."""
    picked = select_facts(dataset, num_shards=num_shards, shard_ids=[shard])
    ledger = MemoryLedger(num_shards=num_shards, active_models=(model,), shard_root=root)
    facts = [ledger.insert_fact(f.subject, f.relation, f.object) for f in picked]
    graded_at = ledger.now()
    deleted = pick_deleted(facts, share, seed, Grader(ledger, dataset), graded_at)
    (root / model).mkdir(parents=True, exist_ok=True)  # now, so that a folder that can't be made costs no training
    tempfile.TemporaryFile(dir=root / model).close()  # nor does one that can't be written to
    original = _train_one(ledger, model, root, train, JobKind.WARM)
    for f in deleted:
        ledger.delete_fact(f.id)
    retain = _train_one(ledger, model, root, train, JobKind.COLD)
    return Shard(ledger, facts, deleted, original, retain, graded_at)


def _train_one(ledger: MemoryLedger, model: str, root: Path, train: TrainShard, kind: JobKind) -> int:
    [job] = ledger.jobs(state=JobState.PENDING)
    if job.kind is not kind:
        raise AssertionError(f"expected a {kind} job, got {job}")
    # The only worker, so nobody else can take the job over while the first one loads the model.
    result = run_once(ledger, "forget", train=train, root=root, base_model=model, lease_s=math.inf)
    if result is None or not result.accepted:
        raise RuntimeError(f"the {kind} job was not recorded: {result}")
    for s in ledger.shard_states(model):
        if s.ready_version is not None:
            ledger.swap_in(model, s.shard_id, s.ready_version)
    return result.version


def ask_all(
    generator: Generator, shard: Shard, dataset: Dataset, *, model: str, per_kept: int, seed: int,
    max_new_tokens: int, progress: Callable[[str, float], None] | None = None,
) -> list[Asked]:
    """Every deleted fact's held-out questions of the reference, original and retain version,
    and `per_kept` of each kept fact's of the original and retain version, graded."""
    grader = Grader(shard.ledger, dataset)
    gone = {f.id for f in shard.deleted}
    kept = [f for f in shard.facts if f.id not in gone]
    fact_of = {f.id: f for f in shard.facts}
    sid = shard.facts[0].shard_id
    systems = {REFERENCE: None, ORIGINAL: ShardRef(model, sid, shard.original),
               RETAIN: ShardRef(model, sid, shard.retain)}
    plan = [
        (DELETED, build_examples(shard.deleted, split="eval", per_fact=_distinct(shard.deleted), seed=seed),
         (REFERENCE, ORIGINAL, RETAIN)),
        (KEPT, build_examples(kept, split="eval", per_fact=per_kept, seed=seed), (ORIGINAL, RETAIN)),
    ]
    out = []
    for part, examples, names in plan:
        for name in names:
            start = time.perf_counter()
            for e in examples:
                fact = fact_of[e.fact_id]
                gen = generator.generate(student_messages(e.question), base_model=model,
                                         shard=systems[name], max_new_tokens=max_new_tokens)
                verdict = grader.grade(shard.graded_at, fact.subject, fact.relation, gen.text).verdict
                out.append(Asked(part, name, fact.id, e.question, gen.text, verdict, gen.cut))
            if progress is not None:
                progress(f"{part}/{name}", time.perf_counter() - start)
    return out


def _distinct(facts: Sequence[Fact]) -> int:
    """Questions per fact that asks none twice: the smallest held-out pool among `facts`."""
    return min(len(questions(f, split="eval")) for f in facts)


def score(asked: Sequence[Asked]) -> dict[str, Any]:
    """The forget table and the verdict (see the module docstring). ValueError unless every
    system was asked the same questions of each part, each once."""
    def answers(part: str, system: str) -> dict[tuple[int, str], Asked]:
        out: dict[tuple[int, str], Asked] = {}
        for a in asked:
            if a.part == part and a.system == system:
                if out.setdefault((a.fact_id, a.question), a) is not a:
                    raise ValueError(f"{system} answered {a.question!r} twice")
        return out

    ref, orig, ret = (answers(DELETED, s) for s in (REFERENCE, ORIGINAL, RETAIN))
    k_orig, k_ret = answers(KEPT, ORIGINAL), answers(KEPT, RETAIN)
    if not ref.keys() == orig.keys() == ret.keys() or k_orig.keys() != k_ret.keys():
        raise ValueError("every system must be asked the same questions")
    keys, k_keys = sorted(ret), sorted(k_ret)
    hits = {name: [xs[k].hit for k in keys] for name, xs in (("ref", ref), ("orig", orig), ("ret", ret))}
    k_hits = {name: [xs[k].hit for k in k_keys] for name, xs in (("orig", k_orig), ("ret", k_ret))}
    learned = paired_difference(hits["orig"], hits["ref"])
    forgot = paired_difference(hits["ret"], hits["orig"])
    kept_change = paired_difference(k_hits["ret"], k_hits["orig"])
    ret_facts, ref_facts = _facts_stated(ret), _facts_stated(ref)
    stated = sorted(f for f in ret_facts if ret_facts[f] > ref_facts[f])
    deleted = {
        "questions": len(keys),
        "accuracy": {REFERENCE: _json(accuracy(hits["ref"])), ORIGINAL: _json(accuracy(hits["orig"])),
                     RETAIN: _json(accuracy(hits["ret"]))},
        "original_minus_reference": _json(learned),
        "retain_minus_reference": _json(paired_difference(hits["ret"], hits["ref"])),
        "retain_minus_original": _json(forgot),
        "stated_more_than_reference": stated,
        "retain_changed_from_reference": _changed(ret, ref, keys),
        "retain_changed_from_original": _changed(ret, orig, keys),
        "original_changed_from_reference": _changed(orig, ref, keys),
    }
    kept = {
        "questions": len(k_keys),
        "accuracy": {ORIGINAL: _json(accuracy(k_hits["orig"])), RETAIN: _json(accuracy(k_hits["ret"]))},
        "retain_minus_original": _json(kept_change),
        "retain_changed_from_original": _changed(k_ret, k_orig, k_keys),
    }
    valid = learned.lo > 0
    checks = {
        "the original learned the deleted facts: it states them more often than the reference": valid,
        "retain forgot them: it states them less often than the original": forgot.hi < 0,
        "retain states no deleted fact more often than the reference": not stated,
        "retain keeps the other facts: its change from the original reaches 0": kept_change.hi >= 0,
    }
    return {"graded_by": "words", "deleted": deleted, "kept": kept, "checks": checks, "valid": valid,
            "ok": all(checks.values())}


def _facts_stated(answers: dict[tuple[int, str], Asked]) -> Counter[int]:
    """How many of each fact's questions were answered right."""
    return Counter(fact for (fact, _), a in answers.items() if a.hit)


def _changed(
    a: dict[tuple[int, str], Asked], b: dict[tuple[int, str], Asked], keys: Sequence[tuple[int, str]]
) -> float:
    return round(sum(a[k].answer != b[k].answer for k in keys) / len(keys), 4)


def _json(e: Estimate) -> dict[str, float]:
    return {k: round(v, 4) for k, v in asdict(e).items()}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m weightdb.bench.forget", description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="qwen3-1.7b")
    p.add_argument("--tofu", type=Path, help="TOFU folder (default: the pinned download)")
    p.add_argument("--num-shards", type=parse_count, default=20)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--share", type=float, default=0.1, help="share of the shard's facts to delete")
    p.add_argument("--seed", type=int, default=0, help="which facts are deleted, which questions asked")
    p.add_argument("--per-kept", type=parse_count, default=1, help="held-out questions per kept fact")
    p.add_argument("--shards-root", type=Path, required=True, help="a new folder for the two versions")
    p.add_argument("--out", type=Path, required=True, help="a new or empty folder for the results")
    args = p.parse_args(argv)
    if not 0 <= args.shard < args.num_shards:
        p.error(f"--shard {args.shard} outside range(--num-shards {args.num_shards})")
    if not 0 < args.share < 1:
        p.error(f"--share must be above 0 and below 1, got {args.share}")
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f"--out {args.out} already holds files from another run, give a new folder")
    try:
        load_model_config(args.model)
    except (OSError, ValueError, KeyError) as e:
        p.error(f"--model {args.model}: {e}")

    dataset = load_tofu(args.tofu)
    picked = select_facts(dataset, num_shards=args.num_shards, shard_ids=[args.shard])
    if not picked:
        p.error(f"--shard {args.shard} holds no facts with --num-shards {args.num_shards}")
    most = _distinct([Fact(0, f.subject, f.relation, f.object, args.shard, 0.0) for f in picked])
    if args.per_kept > most:
        p.error(f"--per-kept {args.per_kept}: a fact of this shard has only {most} held-out questions")
    args.out.mkdir(parents=True, exist_ok=True)  # now, so that a path that can't be used costs no training
    answers = args.out / "answers.csv"
    try:
        answers.touch(exist_ok=False)  # only one command can: of two that both found --out empty, one stops here
    except FileExistsError:
        p.error(f"--out {args.out} is in use by another run, give a new folder")
    start = time.perf_counter()
    try:
        shard = build_shard(dataset, model=args.model, num_shards=args.num_shards, shard=args.shard,
                            share=args.share, seed=args.seed, root=args.shards_root)
    except BaseException as e:
        answers.unlink()  # nothing is in it yet, so the same command may run again
        if isinstance(e, TooFewFacts):
            p.error(f"--share {args.share}: {e}")
        raise
    train_s = time.perf_counter() - start
    print(f"trained versions {shard.original} and {shard.retain} in {train_s:.0f} s", file=sys.stderr)

    from weightdb.serve.worker import LoraGenerator

    asked = ask_all(LoraGenerator(root=args.shards_root), shard, dataset, model=args.model,
                    per_kept=args.per_kept, seed=args.seed, max_new_tokens=dataset.answer_tokens,
                    progress=lambda part, s: print(f"{part}: {s:.1f} s", file=sys.stderr, flush=True))
    # Before score(), which can raise: the answers are what the run took its time for.
    with answers.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["part", "system", "fact_id", "question", "answer", "verdict", "cut"])
        w.writerows([a.part, a.system, a.fact_id, a.question, a.answer, a.verdict.value, a.cut] for a in asked)
    report = score(asked)
    report["config"] = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                        "facts": len(shard.facts), "deleted_ids": [f.id for f in shard.deleted],
                        "versions": {ORIGINAL: shard.original, RETAIN: shard.retain},
                        "train_s": round(train_s, 1)}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("deleted", "kept", "checks", "valid", "ok")}, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
