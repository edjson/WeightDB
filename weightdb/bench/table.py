"""What many bench runs say together, as Markdown tables: each system's accuracy, answer time and
write cost on every model and dataset, and WeightDB against each of the others.

    python -m weightdb.bench.table runs/grid

runs/grid holds one run folder of weightdb.bench.run for each seed, as MODEL/DATASET/seed-N, with every
system on workloads C (asks only) and B (5% updates). A cell is one model on one dataset. In a cell
WeightDB wins, ties or loses against another system four times:

    accuracy     The share of C's facts answered right. Each fact counts once, by its first answer in
                 the lowest seed that asks about it: C asks about a few facts most of the time, and
                 seeds that load the same facts train the same shards, so a second answer about a fact
                 is no new evidence. A win is a 95% interval of the paired difference wholly above 0,
                 a loss one wholly below.
    answer time  C's median, one a seed. A win is every seed of WeightDB below every seed of the other
                 system, a loss every seed above. One seed has no spread, so a cell with one is a tie.
    with writes  B's median answer time, judged the same way. Training shares the card with the answers.
    write        B's median time from a write until a version trained after it is live, judged the same way.
                 A value that is replaced before its training starts is never seen itself, and its write
                 counts until the version with the newer value (weightdb.bench.driver).

A seed counts only if each of its runs is there and did the same operations, no load was still training
when C began, and such a version went live after every write. Its summary has to name the seed and count
the verdicts its answers have, and no empty answer may count as right. A cell counts only if C asks about
two facts or more. The command names each seed and cell it leaves out, and then exits 1. It also names
the runs with empty answers, and those with questions the model was never asked because the prompt was
over its budget. Both count as wrong.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from weightdb.bench.grade import Verdict
from weightdb.bench.stats import Estimate, accuracy, paired_difference

READS, WRITES = "C", "B"
"""The workload that measures accuracy and answer time, and the one that measures writes."""

SYSTEMS = {
    "weightdb": "WeightDB",
    "one-lora": "One LoRA",
    "ledger-routed": "Database lookup",
    "rag": "RAG",
    "long-context": "Long context",
    "ledger-oracle": "Database alone",
}
"""What the tables call each system (weightdb.bench.systems). Database lookup puts the rows of the
subject a question names in the prompt. Database alone is told the subject and the relation and
asks no model, so it is the bound and not a rival."""

OURS, *RIVALS, BOUND = SYSTEMS


class Outcome(StrEnum):
    WIN = "win"
    TIE = "tie"
    LOSS = "loss"


@dataclass(frozen=True, slots=True)
class BenchRun:
    """One system on one workload: its entry in summary.json and the rows of its CSV."""

    summary: Mapping[str, Any]
    rows: Sequence[Mapping[str, str]]

    def asks(self) -> list[Mapping[str, str]]:
        return [r for r in self.rows if r["kind"] == "ask"]

    def ops(self) -> list[tuple[str, ...]]:
        return [tuple(r[k] for k in ("kind", "subject", "relation", "question", "object")) for r in self.rows]


Seed = Mapping[tuple[str, str], BenchRun]
"""The runs of one seed, by (workload, system)."""


@dataclass(frozen=True, slots=True)
class Cell:
    model: str
    dataset: str
    seeds: Mapping[int, Seed]
    """Lowest seed first."""

    @property
    def name(self) -> str:
        return f"{self.model}, {self.dataset}"


@dataclass(frozen=True, slots=True)
class Spread:
    """The median, lowest and highest of a number measured once a seed, or once a cell."""

    mid: float
    lo: float
    hi: float
    n: int

    @classmethod
    def of(cls, values: Sequence[float]) -> Spread:
        return cls(statistics.median(values), min(values), max(values), len(values))

    def __str__(self) -> str:
        mid, lo, hi = map(_number, (self.mid, self.lo, self.hi))
        return mid if lo == hi else f"{mid} ({lo} to {hi})"

    def against(self, other: Spread) -> Outcome:
        """For numbers where less is better."""
        if min(self.n, other.n) < 2:
            return Outcome.TIE
        if self.hi < other.lo:
            return Outcome.WIN
        return Outcome.LOSS if self.lo > other.hi else Outcome.TIE


def _number(x: float) -> str:
    """Three digits or so: 0, 0.2, 37.2, 1,013."""
    return "0" if x == 0 else f"{x:.1f}" if abs(x) < 100 else f"{x:,.0f}"


@dataclass(frozen=True, slots=True)
class Score:
    """One system in one cell. Shares are in percent."""

    right: Estimate
    """On C, each fact once."""
    facts: int
    answer_ms: Spread
    answer_with_writes_ms: Spread
    """On B, where training shares the card."""
    load_s: Spread
    """On B, seconds until every fact of the load can be asked about."""
    right_with_writes: Spread
    """On B, each ask, so a fact asked twice counts twice."""
    old: Spread
    """On B, the asks answered with a value an update had replaced."""
    visible_s: Spread
    train_s: Spread
    """On B, seconds of retraining for each write."""


def read(root: Path) -> list[Cell]:
    """Every cell under `root`, by name, with all the seeds it has. ValueError if there is none."""
    found: dict[tuple[str, str], dict[int, Seed]] = {}
    for folder in seed_folders(root):
        model, dataset = folder.parts[-3:-1]
        found.setdefault((model, dataset), {})[_number_of(folder)] = _read_seed(folder)
    return [Cell(*key, dict(sorted(found[key].items()))) for key in sorted(found)]


def seed_folders(root: Path) -> list[Path]:
    """Every run folder MODEL/DATASET/seed-N under `root`. ValueError if there is none."""
    if not (folders := sorted(f for f in root.glob("*/*/seed-*") if re.fullmatch(r"seed-\d+", f.name))):
        raise ValueError(f"no run folder MODEL/DATASET/seed-N under {root}")
    return folders


def _number_of(folder: Path) -> int:
    return int(folder.name.removeprefix("seed-"))


def _read_seed(folder: Path) -> Seed:
    """The runs that left both their summary and their rows."""
    runs = {}
    if not (path := folder / "summary.json").exists():
        return runs
    for summary in json.loads(path.read_text(encoding="utf-8")):
        if (rows := folder / summary["csv"]).exists():
            with rows.open(newline="", encoding="utf-8") as f:
                runs[summary["workload"], summary["system"]] = BenchRun(summary, list(csv.DictReader(f)))
    return runs


def faults(number: int, seed: Seed) -> list[str]:
    """Why seed `number` can't be counted. Empty if it can."""
    if not seed:
        return ["it has no finished run"]
    out = []
    if others := {run.summary["seed"] for run in seed.values()} - {number}:
        out.append(f"its runs are of seed {', '.join(map(str, sorted(others)))}")
    for workload in (READS, WRITES):
        for system in SYSTEMS:
            name, run = f"{workload}-{system}", seed.get((workload, system))
            if run is None:
                out.append(f"{name} is missing")
                continue
            if (ours := seed.get((workload, OURS))) is not None and run.ops() != ours.ops():
                out.append(f"{name} did not do the same operations as {workload}-{OURS}")
            verdicts = Counter(a["verdict"] for a in run.asks())
            if verdicts != Counter(run.summary["verdicts"]):
                out.append(f"{name} has other verdicts in its summary than in its answers")
            if any(a["verdict"] == Verdict.CORRECT and not a["answer"].strip() for a in run.asks()):
                out.append(f"{name} counts an empty answer as right")
            if workload == READS and run.summary["max_pending"]:
                out.append(f"{name} began before its load was trained")
            if workload == WRITES and not run.summary["writes"]:
                out.append(f"{name} has no write to measure")
            if unseen := run.summary["writes_never_visible"]:
                out.append(f"{name} has {unseen} writes that were never seen")
    return out


def first_answers(cell: Cell, system: str) -> dict[tuple[str, str], bool]:
    """Whether `system` got each fact of C right, by its first answer in the lowest seed that asks
    about it."""
    right: dict[tuple[str, str], bool] = {}
    for seed in cell.seeds.values():
        for ask in seed[READS, system].asks():
            right.setdefault((ask["subject"], ask["relation"]), ask["verdict"] == Verdict.CORRECT)
    return right


def score(cell: Cell, system: str) -> Score:
    def over(workload: str, number: Callable[[Mapping[str, Any]], float]) -> Spread:
        return Spread.of([number(seed[workload, system].summary) for seed in cell.seeds.values()])

    def share(verdict: Verdict) -> Callable[[Mapping[str, Any]], float]:
        return lambda s: 100 * s["verdicts"][verdict] / s["asks"]

    hits = list(first_answers(cell, system).values())
    return Score(
        right=_percent(accuracy(hits)),
        facts=len(hits),
        answer_ms=over(READS, lambda s: s["ask_latency_ms"]["p50"]),
        answer_with_writes_ms=over(WRITES, lambda s: s["ask_latency_ms"]["p50"]),
        load_s=over(WRITES, lambda s: s["load_s"]),
        right_with_writes=over(WRITES, share(Verdict.CORRECT)),
        old=over(WRITES, share(Verdict.STALE)),
        visible_s=over(WRITES, lambda s: s["write_visible_s"]["p50"]),
        train_s=over(WRITES, lambda s: s["retrain_s"] / s["writes"]),
    )


def accuracy_gain(cell: Cell, other: str) -> Estimate:
    """WeightDB's accuracy less that of `other` on the same facts, in points."""
    ours, theirs = first_answers(cell, OURS), first_answers(cell, other)
    return _percent(paired_difference(list(ours.values()), [theirs[fact] for fact in ours]))


def judge(gain: Estimate) -> Outcome:
    if gain.lo > 0:
        return Outcome.WIN
    return Outcome.LOSS if gain.hi < 0 else Outcome.TIE


def _percent(e: Estimate) -> Estimate:
    return Estimate(100 * e.value, 100 * e.lo, 100 * e.hi)


def markdown(cells: Sequence[Cell]) -> str:
    """Every table, for cells whose seeds can all be counted."""
    scores = {(c.name, s): score(c, s) for c in cells for s in SYSTEMS}
    gains = {(c.name, s): accuracy_gain(c, s) for c in cells for s in RIVALS}
    outcomes = {
        (cell, s): (
            judge(gain),
            scores[cell, OURS].answer_ms.against(scores[cell, s].answer_ms),
            scores[cell, OURS].answer_with_writes_ms.against(scores[cell, s].answer_with_writes_ms),
            scores[cell, OURS].visible_s.against(scores[cell, s].visible_s),
        )
        for (cell, s), gain in gains.items()
    }

    def middle(system: str, number: Callable[[Score], float]) -> str:
        return str(Spread.of([number(scores[c.name, system]) for c in cells]))

    parts = [f"The median cell, with the lowest and the highest of the {len(cells)}:"]
    parts.append(_table(
        ("System", "Right, %", "Answer time, ms", "Right with writes, %", "Answer time with writes, ms",
         "Write seen after, s", "Training a write, s", "Load, s"),
        [
            (
                name,
                middle(system, lambda s: s.right.value),
                middle(system, lambda s: s.answer_ms.mid),
                middle(system, lambda s: s.right_with_writes.mid),
                middle(system, lambda s: s.answer_with_writes_ms.mid),
                middle(system, lambda s: s.visible_s.mid),
                middle(system, lambda s: s.train_s.mid),
                middle(system, lambda s: s.load_s.mid),
            )
            for system, name in SYSTEMS.items()
        ],
    ))
    parts.append("In how many cells WeightDB wins, ties and loses:")
    parts.append(_table(
        ("Against", "Accuracy", "Answer time", "Answer time with writes", "Write"),
        [
            (SYSTEMS[s], *(_count(Counter(outcomes[c.name, s][i] for c in cells)) for i in range(4)))
            for s in RIVALS
        ],
    ))
    parts.append("Cell by cell, with the difference in accuracy in points and the ratios of the answer times:")
    parts.append(_table(
        ("Cell", "Against", "Accuracy", "Answer time", "Answer time with writes", "Write"),
        [
            (
                cell,
                SYSTEMS[s],
                f"{right} {gains[cell, s].value:+.1f} [{gains[cell, s].lo:+.1f}, {gains[cell, s].hi:+.1f}]",
                f"{time} {scores[cell, OURS].answer_ms.mid / scores[cell, s].answer_ms.mid:.2f}x",
                f"{busy} {scores[cell, OURS].answer_with_writes_ms.mid / scores[cell, s].answer_with_writes_ms.mid:.2f}x",
                write,
            )
            for (cell, s), (right, time, busy, write) in outcomes.items()
        ],
    ))
    for c in cells:
        seeds, facts = ", ".join(map(str, c.seeds)), scores[c.name, OURS].facts
        parts.append(f"## {c.name}")
        parts.append(f"Seeds {seeds}. {facts} facts asked about on C. {_sources(c)}")
        parts.append(_table(
            ("System", "Right, %", "Answer time, ms", "Right with writes, %", "Old answers, %",
             "Answer time with writes, ms", "Write seen after, s", "Training a write, s", "Load, s"),
            [
                (
                    name,
                    f"{s.right.value:.1f} [{s.right.lo:.1f}, {s.right.hi:.1f}]",
                    str(s.answer_ms),
                    str(s.right_with_writes),
                    str(s.old),
                    str(s.answer_with_writes_ms),
                    str(s.visible_s),
                    str(s.train_s),
                    str(s.load_s),
                )
                for system, name in SYSTEMS.items()
                for s in [scores[c.name, system]]
            ],
        ))
    return "\n\n".join(parts) + "\n"


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows])


def _count(outcomes: Counter[Outcome]) -> str:
    return ", ".join(f"{outcomes[o]} {o}" for o in Outcome if outcomes[o])


def _sources(cell: Cell) -> str:
    asks = [a for seed in cell.seeds.values() for a in seed[READS, OURS].asks()]
    return "WeightDB answered from: " + ", ".join(
        f"{source} {100 * n / len(asks):.0f}%" for source, n in Counter(a["source"] for a in asks).most_common()
    ) + "."


def no_answers(cell: Cell) -> list[str]:
    """The runs with asks that got no answer from the model, and why."""
    return [
        f"{cell.name}, seed {number}, {workload}-{system}: {n} of {len(run.asks())} {what}"
        for number, seed in cell.seeds.items()
        for (workload, system), run in seed.items()
        for what, n in (
            ("answers are empty", sum(not a["answer"].strip() for a in run.asks())),
            ("questions were not asked, the prompt was over its budget",
             sum(a["source"] == "over_budget" for a in run.asks())),
        )
        if n
    ]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("root", type=Path, help="folder of run folders, MODEL/DATASET/seed-N")
    args = p.parse_args(argv)
    try:
        cells = read(args.root)
    except ValueError as e:
        p.error(str(e))

    left_out = [
        f"{c.name}, seed {number}: {'; '.join(why)}"
        for c in cells
        for number, seed in c.seeds.items()
        if (why := faults(number, seed))
    ]
    usable = [Cell(c.model, c.dataset, {n: s for n, s in c.seeds.items() if not faults(n, s)}) for c in cells]
    usable = [c for c in usable if c.seeds]
    left_out += [f"{c.name}: C asks about one fact only" for c in usable if len(first_answers(c, OURS)) < 2]
    usable = [c for c in usable if len(first_answers(c, OURS)) >= 2]
    if usable:
        print(markdown(usable))
    for note in (note for c in usable for note in no_answers(c)):
        print(f"Counted as wrong. {note}")
    for note in left_out:
        print(f"Left out. {note}")
    return 1 if left_out else 0


if __name__ == "__main__":
    sys.exit(main())
