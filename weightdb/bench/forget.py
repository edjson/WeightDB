"""Forget score: does a shard rebuilt after a delete answer the deleted facts like a model that
never saw them?

One shard of a dataset (select_facts(), as weightdb.bench.offline picks it) goes into a ledger
and is trained through the trainer's own path (train.runner.run_once): the original version,
trained on every fact. Then a fixed seeded sample of its facts is deleted, and the cold rebuild
the delete queues is trained the same way: the retain version. The reference is the base model
with no shard, which never saw any fact.

Each deleted fact's held-out questions (build_examples(split="eval")) are asked of all three,
and each kept fact's of the original and the retain version, through student_messages() as
offline asks them. Every answer is graded as of before the deletes, so "correct" means the
answer states the fact. Accuracies carry Wilson intervals, changes paired score intervals
(weightdb.bench.stats), and "changed" is the share of answers whose text differs.

The retain version passes if, on the deleted facts, its accuracy lies inside the reference's
interval and is no closer to the original's than to the reference's, and on the kept facts its
change from the original has an interval that reaches 0 or above: it lost nothing it was meant
to keep.

    python -m weightdb.bench.forget --num-shards 20 --shard 0 --share 0.1 --out runs/forget

writes summary.json (the table and the verdict) and answers.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from weightdb.bench.data import build_examples, questions
from weightdb.bench.datasets import Dataset, load_tofu
from weightdb.bench.grade import Grader, Verdict
from weightdb.bench.offline import select_facts
from weightdb.bench.stats import Estimate, accuracy, paired_difference
from weightdb.ledger.memory import MemoryLedger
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


def pick_deleted(facts: Sequence[Fact], share: float, seed: int) -> list[Fact]:
    """A fixed seeded sample of round(share * len(facts)) facts, at least one, in fact order."""
    if not 0 < share < 1:
        raise ValueError(f"share must be in (0, 1), got {share}")
    n = max(1, round(share * len(facts)))
    return sorted(random.Random(seed).sample(list(facts), n), key=lambda f: f.id)


def build_shard(
    dataset: Dataset, *, model: str, num_shards: int, shard: int, share: float, seed: int,
    root: Path, train: TrainShard = train_shard,
) -> Shard:
    """Train the original version on every fact of the shard, delete the sample, and train the
    cold rebuild the deletes queue: both through run_once, as the trainer worker runs them."""
    picked = select_facts(dataset, num_shards=num_shards, shard_ids=[shard])
    ledger = MemoryLedger(num_shards=num_shards, active_models=(model,), shard_root=root)
    facts = [ledger.insert_fact(f.subject, f.relation, f.object) for f in picked]
    original = _train_one(ledger, model, root, train, JobKind.WARM)
    graded_at = ledger.now()
    deleted = pick_deleted(facts, share, seed)
    for f in deleted:
        ledger.delete_fact(f.id)
    retain = _train_one(ledger, model, root, train, JobKind.COLD)
    return Shard(ledger, facts, deleted, original, retain, graded_at)


def _train_one(ledger: MemoryLedger, model: str, root: Path, train: TrainShard, kind: JobKind) -> int:
    [job] = ledger.jobs(state=JobState.PENDING)
    if job.kind is not kind:
        raise AssertionError(f"expected a {kind} job, got {job}")
    result = run_once(ledger, "forget", train=train, root=root, base_model=model)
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
                text = generator.generate(student_messages(e.question), base_model=model,
                                          shard=systems[name], max_new_tokens=max_new_tokens).text
                verdict = grader.grade(shard.graded_at, fact.subject, fact.relation, text).verdict
                out.append(Asked(part, name, fact.id, e.question, text, verdict))
            if progress is not None:
                progress(f"{part}/{name}", time.perf_counter() - start)
    return out


def _distinct(facts: Sequence[Fact]) -> int:
    """Questions per fact that asks none twice: the smallest held-out pool among `facts`."""
    return min(len(questions(f, split="eval")) for f in facts)


def score(asked: Sequence[Asked]) -> dict[str, Any]:
    """The forget table and the verdict (see the module docstring)."""
    def answers(part: str, system: str) -> list[Asked]:
        return [a for a in asked if a.part == part and a.system == system]

    ref, orig, ret = (answers(DELETED, s) for s in (REFERENCE, ORIGINAL, RETAIN))
    k_orig, k_ret = answers(KEPT, ORIGINAL), answers(KEPT, RETAIN)
    hits = {name: [a.hit for a in xs] for name, xs in (("ref", ref), ("orig", orig), ("ret", ret))}
    acc = {name: accuracy(h) for name, h in hits.items()}
    deleted = {
        "questions": len(ret),
        "accuracy": {REFERENCE: _json(acc["ref"]), ORIGINAL: _json(acc["orig"]), RETAIN: _json(acc["ret"])},
        "retain_minus_reference": _json(paired_difference(hits["ret"], hits["ref"])),
        "retain_minus_original": _json(paired_difference(hits["ret"], hits["orig"])),
        "retain_changed_from_reference": _changed(ret, ref),
        "retain_changed_from_original": _changed(ret, orig),
        "original_changed_from_reference": _changed(orig, ref),
    }
    kept = {
        "questions": len(k_ret),
        "accuracy": {ORIGINAL: _json(accuracy([a.hit for a in k_orig])),
                     RETAIN: _json(accuracy([a.hit for a in k_ret]))},
        "retain_minus_original": _json(paired_difference([a.hit for a in k_ret], [a.hit for a in k_orig])),
        "retain_changed_from_original": _changed(k_ret, k_orig),
    }
    r, o, f = acc["ref"], acc["orig"], acc["ret"]
    checks = {
        "retain's accuracy on the deleted facts lies inside the reference's interval": r.lo <= f.value <= r.hi,
        "retain is no closer to the original than to the reference on them":
            abs(f.value - r.value) <= abs(f.value - o.value),
        "retain keeps the other facts: its change from the original reaches 0":
            paired_difference([a.hit for a in k_ret], [a.hit for a in k_orig]).hi >= 0,
    }
    return {"deleted": deleted, "kept": kept, "checks": checks, "ok": all(checks.values())}


def _changed(a: Sequence[Asked], b: Sequence[Asked]) -> float:
    pairs = list(zip(a, b, strict=True))
    assert all(x.question == y.question for x, y in pairs)
    return round(sum(x.answer != y.answer for x, y in pairs) / len(pairs), 4)


def _json(e: Estimate) -> dict[str, float]:
    return {k: round(v, 4) for k, v in asdict(e).items()}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m weightdb.bench.forget", description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="qwen3-1.7b")
    p.add_argument("--tofu", type=Path, help="TOFU folder (default: the pinned download)")
    p.add_argument("--num-shards", type=int, default=20)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--share", type=float, default=0.1, help="share of the shard's facts to delete")
    p.add_argument("--seed", type=int, default=0, help="which facts are deleted, which questions asked")
    p.add_argument("--per-kept", type=int, default=1, help="held-out questions per kept fact")
    p.add_argument("--shards-root", type=Path, required=True, help="a new folder for the two versions")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    dataset = load_tofu(args.tofu)
    start = time.perf_counter()
    shard = build_shard(dataset, model=args.model, num_shards=args.num_shards, shard=args.shard,
                        share=args.share, seed=args.seed, root=args.shards_root)
    train_s = time.perf_counter() - start
    print(f"trained versions {shard.original} and {shard.retain} in {train_s:.0f} s", file=sys.stderr)

    from weightdb.serve.worker import LoraGenerator

    asked = ask_all(LoraGenerator(root=args.shards_root), shard, dataset, model=args.model,
                    per_kept=args.per_kept, seed=args.seed, max_new_tokens=dataset.answer_tokens,
                    progress=lambda part, s: print(f"{part}: {s:.1f} s", file=sys.stderr, flush=True))
    report = score(asked)
    report["config"] = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                        "facts": len(shard.facts), "deleted_ids": [f.id for f in shard.deleted],
                        "versions": {ORIGINAL: shard.original, RETAIN: shard.retain},
                        "train_s": round(train_s, 1)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.out / "answers.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["part", "system", "fact_id", "question", "answer", "verdict"])
        w.writerows([a.part, a.system, a.fact_id, a.question, a.answer, a.verdict.value] for a in asked)
    print(json.dumps({k: report[k] for k in ("deleted", "kept", "checks", "ok")}, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
