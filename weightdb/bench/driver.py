"""The bench driver: run one workload against one system, grade every answer, write a CSV.

run() loads the workload's facts, steps the system until it owes no work (every shard
trained and swapped in), then runs the operations in order. Every operation is stamped on
the ledger's clock and timed on the wall clock around the system's call. Every ask is graded
against the facts live when the system received it. While the operations run, the system's
background work (retrains, swaps) goes on as `catch_up` says:

    live     a thread steps the system as fast as it can, so a question asked while a
             retrain runs gets the old answer and grades stale
    eager    the driver steps the system until it owes nothing after every write, as if
             retraining took no time
    frozen   nothing runs after the load, so every answer after a write can grade stale

What a write costs is its own latency, plus the time until answers are as new as it is, plus
the retraining. When the operations end, a live or eager run finishes the work the system still
owes, off the clock, so that every write has its visible_s. In a live run the retrains share
the machine with the questions, as on a server, and also the process, where a server's trainer
has its own. The ones still owed at the end have both to themselves.

Eager and frozen runs repeat exactly for the same seed, apart from latency and the ledger
times. A live run measures staleness in real time, so its verdicts depend on how fast the
background work runs against the operations, and two live runs of the same seed differ.

One CSV per run, one row per operation (CSV_COLUMNS), and summary.json in the run folder,
with one entry per run; a live run's entry has timing_dependent set. With every workload,
they run in the order C, B, A, D.

    python -m weightdb.bench.run --systems ledger-oracle,rag --workloads C,B
"""

from __future__ import annotations

import csv
import json
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import astuple, dataclass, fields, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from weightdb.bench.grade import Grader, Verdict
from weightdb.bench.systems import System
from weightdb.bench.workloads import Ask, Delete, Workload

ORDER = ("C", "B", "A", "D")
"""Read-only first, then more and more writes, then inserts."""


class CatchUp(StrEnum):
    LIVE = "live"
    EAGER = "eager"
    FROZEN = "frozen"


@dataclass(frozen=True, slots=True)
class Row:
    system: str
    workload: str
    op_index: int
    kind: str
    """ask, insert, update or delete."""
    subject: str
    relation: str
    question: str
    """Asks only."""
    object: str
    """Inserts and updates: the value written."""
    at: float
    """Ledger time: when an ask was received, or when a write took effect."""
    latency_ms: float
    answer: str
    source: str
    version: int | None
    verdict: str
    """Asks only: a weightdb.bench.grade.Verdict."""
    expected: str | None
    matched: str | None
    score: float | None
    pending: int
    """Work the system still owed for earlier writes, just after this operation."""
    detail: str
    visible_s: float | None = None
    """Writes only: seconds from when the write took effect in the ledger until a version trained
    after it was live. A value replaced before that training is never learned, and its write
    counts until the version that learned the newer value. 0 for a system that trains nothing,
    None if no such version went live."""
    cut: bool | None = None
    """Asks only: whether the answer stopped at the limit of new tokens before the model had ended
    it. That includes a limit that fell into a question of its own which a base model wrote after
    its answer (weightdb.bench.labels.said). Runs from before this column do not say."""


CSV_COLUMNS = tuple(f.name for f in fields(Row))


@dataclass(frozen=True, slots=True)
class Run:
    rows: list[Row]
    load_facts: int
    load_s: float
    """Wall time to load the facts and catch up on them (train every shard)."""
    ops_s: float
    retrains: int
    """How many retrains the operations' writes caused. One covers every write waiting for it."""
    retrain_s: float
    """Seconds spent in them, from claiming each job to recording its version."""


def run(
    workload: Workload,
    system: System,
    grader: Grader,
    *,
    catch_up: CatchUp = CatchUp.LIVE,
    idle_s: float = 0.01,
) -> Run:
    """idle_s: how long the live thread waits when the system owes nothing."""
    start = time.perf_counter()
    for op in workload.load:
        system.write(op)
    _settle(system)
    load_s = time.perf_counter() - start

    loaded_at = system.ledger.now()
    rows = []
    with _Background(system, idle_s) if catch_up is CatchUp.LIVE else nullcontext():
        start = time.perf_counter()
        for i, op in enumerate(workload.ops):
            rows.append(_one(i, op, workload, system, grader))
            if catch_up is CatchUp.EAGER and not isinstance(op, Ask):
                _settle(system)
        ops_s = time.perf_counter() - start
    if catch_up is not CatchUp.FROZEN:
        _settle(system)
    rows = [r if r.kind == "ask" else replace(r, visible_s=_visible_s(system, r)) for r in rows]
    retrains = [
        j.finished_at - j.started_at
        for j in system.ledger.jobs()
        if j.started_at is not None and j.finished_at is not None and j.started_at > loaded_at
    ]
    return Run(rows, len(workload.load), load_s, ops_s, len(retrains), sum(retrains))


def write_csv(path: Path, rows: Sequence[Row]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(astuple(r) for r in rows)
    return path


def write_summary(path: Path, summaries: Sequence[dict[str, Any]]) -> Path:
    """Write the runs so far to `path`, whole or not at all.

    The dashboard reads this file live, and a run rewrites it after every workload. Writing
    it in place would leave a reader the empty or half-written file to parse, so the new text
    goes to a temporary file beside it and is renamed over the old one, which on one
    filesystem is atomic: a reader sees the runs before or the runs after, never neither."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.writing")
    temp.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
    return path


def summarize(result: Run) -> dict[str, Any]:
    """Accuracy, the verdict and source mix of the asks, latency percentiles, and what the
    writes cost."""
    asks = [r for r in result.rows if r.kind == "ask"]
    writes = [r for r in result.rows if r.kind != "ask"]
    verdicts = Counter(r.verdict for r in asks)
    return {
        "ops": len(result.rows),
        "asks": len(asks),
        "writes": len(writes),
        "load_facts": result.load_facts,
        "load_s": round(result.load_s, 3),
        "ops_s": round(result.ops_s, 3),
        "accuracy": round(verdicts[Verdict.CORRECT] / len(asks), 4) if asks else None,
        "verdicts": {v.value: verdicts[v] for v in Verdict},
        "sources": dict(Counter(r.source for r in asks)),
        "ask_latency_ms": _percentiles([r.latency_ms for r in asks]),
        "write_latency_ms": _percentiles([r.latency_ms for r in writes]),
        "write_visible_s": _percentiles([r.visible_s for r in writes if r.visible_s is not None]),
        "writes_never_visible": sum(r.visible_s is None for r in writes),
        "retrains": result.retrains,
        "retrain_s": round(result.retrain_s, 3),
        "max_pending": max((r.pending for r in result.rows), default=0),
    }


def _one(i: int, op: Any, workload: Workload, system: System, grader: Grader) -> Row:
    kind = type(op).__name__.lower()
    common = {"system": system.name, "workload": workload.spec.name, "op_index": i, "kind": kind}
    start = time.perf_counter()
    if isinstance(op, Ask):
        reply = system.ask(op)
        latency_ms = (time.perf_counter() - start) * 1000
        g = grader.grade(reply.asked_at, op.subject, op.relation, reply.text)
        return Row(
            **common,
            subject=op.subject,
            relation=op.relation,
            question=op.question,
            object="",
            at=reply.asked_at,
            latency_ms=latency_ms,
            answer=reply.text,
            source=reply.source.value,
            version=reply.version,
            verdict=g.verdict.value,
            expected=g.expected,
            matched=g.matched,
            score=g.score,
            pending=system.pending(),
            detail=reply.detail,
            cut=reply.cut,
        )
    fact = system.write(op)
    latency_ms = (time.perf_counter() - start) * 1000
    at = fact.deleted_at if isinstance(op, Delete) else fact.created_at
    assert at is not None
    return Row(
        **common,
        subject=op.subject,
        relation=op.relation,
        question="",
        object="" if isinstance(op, Delete) else op.object,
        at=at,
        latency_ms=latency_ms,
        answer="",
        source="",
        version=None,
        verdict="",
        expected=None,
        matched=None,
        score=None,
        pending=system.pending(),
        detail=f"fact={fact.id}",
    )


def _settle(system: System) -> None:
    while system.step():
        pass


def _visible_s(system: System, write: Row) -> float | None:
    at = system.visible_at(write.subject, write.at)
    return None if at is None else at - write.at


def _percentiles(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50": round(float(p50), 3), "p95": round(float(p95), 3), "max": round(max(values), 3)}


class _Background:
    """Steps the system on its own thread until the block ends, then raises anything the
    thread raised."""

    def __init__(self, system: System, idle_s: float) -> None:
        self._system = system
        self._idle_s = idle_s
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, name=f"catch-up-{system.name}", daemon=True)

    def __enter__(self) -> _Background:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        if self._error is not None and exc[0] is None:
            raise RuntimeError(f"{self._system.name}'s background work failed") from self._error

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                if not self._system.step():
                    self._stop.wait(self._idle_s)
        except BaseException as e:
            self._error = e


SystemFactory = Callable[[str, Workload], tuple[System, Grader]]
"""(system name, workload) -> a fresh system and the grader over its ledger."""


def run_all(
    systems: Sequence[str],
    workloads: Sequence[Workload],
    make: SystemFactory,
    out: Path,
    *,
    catch_up: CatchUp = CatchUp.LIVE,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Each workload against each system, in a fresh ledger: one CSV per run in `out`, and
    summary.json there, rewritten after each run. FileExistsError if `out` holds files."""
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"{out} already holds files from another run")
    # Only one process can create the file, so of two commands that both found `out` empty, one stops here.
    with (out / "summary.json").open("x", encoding="utf-8") as f:
        f.write("[]\n")
    summaries = []
    for workload in sorted(workloads, key=lambda w: ORDER.index(w.spec.name)):
        for name in systems:
            system, grader = make(name, workload)
            result = run(workload, system, grader, catch_up=catch_up)
            path = write_csv(out / f"{workload.spec.name}-{name}.csv", result.rows)
            summary = {
                "system": name,
                "workload": workload.spec.name,
                **summarize(result),
                "seed": workload.seed,
                "catch_up": catch_up.value,
                "timing_dependent": catch_up is CatchUp.LIVE,
                "csv": path.name,
            }
            summaries.append(summary)
            write_summary(out / "summary.json", summaries)
            log(_line(summary))
    return summaries


def _line(s: dict[str, Any]) -> str:
    lat = s["ask_latency_ms"] or {"p50": float("nan"), "p95": float("nan")}
    verdicts = " ".join(f"{k}={v}" for k, v in s["verdicts"].items() if v)
    return (
        f"{s['workload']} {s['system']:<14} asks={s['asks']:<4} writes={s['writes']:<3} "
        f"accuracy={s['accuracy']} [{verdicts}] p50={lat['p50']:.1f}ms p95={lat['p95']:.1f}ms"
        + (" (timing-dependent)" if s["timing_dependent"] else "")
    )
