"""End-to-end smoke run of the bench pieces on a CPU: loaders, a workload, the read path and
the grader, with the fake trainer and the fake generator in place of a model.

Two TOFU authors go into a MemoryLedger, then a short workload B runs. Every ask goes
through weightdb.api.read.answer with oracle routing, and every answer is graded against
the facts live when it was asked. Three generators answer the same workload:

    fresh      FakeGenerator, with every write retrained and swapped in at once:
               every answer must grade correct
    no-retrain FakeGenerator, with only the load trained: answers after an update are stale
    unknowing  always "I don't know.": every answer must grade wrong or not live

    python -m weightdb.bench.smoke [--out DIR]

Asks use the dataset's own question for now. FakeGenerator knows every TOFU question that is
the fact's relation word for word, but only part of the held-out rewrites. The others would get
"I don't know."
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from weightdb.api.read import answer
from weightdb.bench.data import Example, Split
from weightdb.bench.datasets import load_tofu
from weightdb.bench.grade import Graded, Grader, Verdict, write_csv
from weightdb.bench.workloads import WORKLOADS, Ask, Workload, apply, make_workload
from weightdb.ledger import Ledger
from weightdb.ledger.memory import MemoryLedger
from weightdb.serve import Generation, Generator, ShardRef
from weightdb.serve.fake import UNKNOWN, FakeGenerator, swap_in_ready
from weightdb.train.fake import fake_train_shard
from weightdb.train.runner import run_once
from weightdb.types import Fact

AUTHORS = (198, 199)
"""TOFU's forget01 authors. Their questions have perturbed answers for updates to set."""


def run(
    workload: Workload,
    *,
    ledger: Ledger,
    generator: Generator,
    grader: Grader,
    root: Path,
    retrain: bool = True,
) -> list[Graded]:
    """Load the workload, train it, then run its operations, grading every ask. retrain:
    train and swap in each write at once, as if retraining took no time."""
    for op in workload.load:
        apply(ledger, op)
    _train_and_swap(ledger, root)
    graded = []
    for op in workload.ops:
        if isinstance(op, Ask):
            a = answer(op.question, ledger=ledger, generator=generator, subject=op.subject)
            graded.append(grader.grade(a.asked_at, op.subject, op.relation, a.text))
            continue
        apply(ledger, op)
        if retrain:
            _train_and_swap(ledger, root)
    return graded


def dataset_questions(
    facts: Sequence[Fact], *, split: Split = "train", per_fact: int = 1, seed: int = 0
) -> list[Example]:
    """A question builder that asks each TOFU fact's own question, which is its relation."""
    return [Example(f.id, f.relation, f.object) for f in facts for _ in range(per_fact)]


class Unknowing:
    """A generator that knows nothing."""

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        base_model: str,
        shard: ShardRef | None = None,
        max_new_tokens: int = 64,
        on_turn: Callable[[], None] | None = None,
    ) -> Generation:
        return Generation(UNKNOWN, len(UNKNOWN.split()), 0.0)


def _train_and_swap(ledger: Ledger, root: Path) -> None:
    while run_once(ledger, "smoke", train=fake_train_shard, root=root) is not None:
        pass
    swap_in_ready(ledger)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, help="folder for a CSV of graded answers per generator")
    parser.add_argument("--ops", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    tofu = load_tofu()
    facts = [f for f in tofu.facts if f.tofu is not None and f.tofu.author in AUTHORS]
    workload = make_workload(
        WORKLOADS["B"], facts, num_ops=args.ops, questions=dataset_questions, seed=args.seed
    )
    kinds = Counter(type(op).__name__ for op in workload.ops)
    if not kinds["Ask"]:
        parser.error(f"--ops {args.ops} with --seed {args.seed} asks no question to check: give more")
    print(f"TOFU authors {AUTHORS}: {sorted({f.subject for f in facts})}")
    print(f"workload B, seed {args.seed}: load {len(workload.load)} facts, then {dict(kinds)}")

    allowed = {
        "fresh": {Verdict.CORRECT},
        "no-retrain": {Verdict.CORRECT, Verdict.STALE},
        "unknowing": {Verdict.WRONG, Verdict.NOT_LIVE},
    }
    ok = True
    with tempfile.TemporaryDirectory() as shards:
        for name, retrain in [("fresh", True), ("no-retrain", False), ("unknowing", True)]:
            ledger = MemoryLedger(num_shards=4)
            generator = Unknowing() if name == "unknowing" else FakeGenerator(ledger)
            graded = run(
                workload,
                ledger=ledger,
                generator=generator,
                grader=Grader(ledger, tofu),
                root=Path(shards) / name,
                retrain=retrain,
            )
            verdicts = Counter(str(g.verdict) for g in graded)
            passed = set(verdicts) <= {str(v) for v in allowed[name]}
            ok &= passed
            versions = sum(len(ledger.versions(m, s)) for m in ledger.active_models for s in range(4))
            print(
                f"{name}: {len(graded)} answers graded {dict(verdicts)}, "
                f"{versions} shard versions trained, {'ok' if passed else 'FAILED'}"
            )
            for g in [*graded[:1], *(g for g in graded if g.verdict is Verdict.STALE)][:2]:
                print(f"  e.g. {g.verdict}: asked {g.relation!r}")
                print(f"       answered {g.answer!r}")
                print(f"       expected {g.expected!r} (score {g.score:.2f})")
            if args.out:
                print(f"  wrote {write_csv(args.out / f'{name}.csv', graded)}")
    print("check passed" if ok else "check FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
