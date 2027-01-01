"""End-to-end check of the trainer worker, run as real processes on one SQLite ledger.

(a) A fact goes in through the ledger. A worker process trains its shard and records it: the
    shard's version goes up from none, and its file exists.
(b) A second fact goes into the same shard. The worker is killed with SIGKILL mid-train. Until
    its lease runs out the job stays with the dead worker and the old version stays live. Then
    a second worker claims the job, trains it and records it, and the new version goes live.
(c) The killed attempt left no file at its version, and every file that is not a recorded
    version is one the ledger never made live.

The check stands in for the API's swap watcher with Ledger.swap_in, the call the watcher makes
once a version is preloaded. It samples the ledger's state (the /state view) through every
step, writes <out>/<trainer>-<time>.json with the timeline, and prints it.

    python -m weightdb.train.worker_check --trainer fake        # a CPU is enough
    python -m weightdb.train.worker_check --trainer real --kill-after-s 5

Exits 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from weightdb.api.schemas import StateOut
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.options import duration, lease, seconds
from weightdb.shards import parse_shard_path, shard_for, shard_path
from weightdb.types import Job, JobState

NUM_SHARDS = 4
FIRST = ("Ilse Varnhagen", "occupation", "oboist")
SECOND_RELATION, SECOND_OBJECT = "place of birth", "Lübeck"


@dataclass
class Run:
    """One check's ledger, workers and timeline."""

    work: Path
    model: str
    trainer: str
    fake_seconds: float
    lease_s: float
    poll_s: float = 0.1
    t0: float = field(default_factory=time.time)
    timeline: list[dict] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    procs: dict[str, subprocess.Popen] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.db = self.work / "ledger.sqlite"
        self.root = self.work / "shards"
        self.ledger = SQLiteLedger(
            self.db, num_shards=NUM_SHARDS, active_models=(self.model,), shard_root=self.root
        )

    def start_worker(self, name: str) -> None:
        log = open(self.work / f"{name}.log", "w")
        cmd = [
            sys.executable, "-m", "weightdb.train.worker",
            "--db", str(self.db),
            "--shards-root", str(self.root),
            "--model", self.model,
            "--worker-id", name,
            "--lease-s", str(self.lease_s),
            "--poll-s", str(self.poll_s),
            "--trainer", self.trainer,
            "--fake-seconds", str(self.fake_seconds),
        ]
        self.procs[name] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        self.event(f"started worker {name} (pid {self.procs[name].pid})")

    def signal_worker(self, name: str, sig: signal.Signals, *, timeout: float) -> int:
        proc = self.procs[name]
        proc.send_signal(sig)
        code = proc.wait(timeout=timeout)
        self.event(f"sent {sig.name} to worker {name}: it exited with {code}")
        return code

    def job(self, shard_id: int) -> Job:
        return max((j for j in self.ledger.jobs() if j.shard_id == shard_id), key=lambda j: j.id)

    def event(self, what: str, shard_id: int | None = None) -> dict:
        entry: dict = {"t": round(time.time() - self.t0, 3), "event": what}
        if shard_id is not None:
            state = StateOut.of(self.ledger, recent=1)
            shard = next(s for s in state.shards if s.shard_id == shard_id)
            entry["ledger_now"] = state.now
            entry["shard"] = shard.model_dump(include={"live_version", "ready_version", "quarantined"})
            job = self.job(shard_id)
            entry["job"] = {
                "id": job.id,
                "state": job.state.value,
                "worker": job.worker_id,
                "attempts": job.attempts,
                "target_version": job.target_version,
                "lease_expires_at": job.lease_expires_at,
            }
            entry["files"] = sorted(p.name for p in (self.root / self.model).glob("*"))
        self.timeline.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        return entry

    def wait_for(self, what: str, done: Callable[[], bool], timeout: float) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if done():
                return True
            time.sleep(0.05)
        self.event(f"timed out waiting for {what}")
        return False

    def check(self, name: str, ok: bool) -> bool:
        self.checks[name] = bool(ok)
        print(f"{'PASS' if ok else 'FAIL'} {name}", flush=True)
        return ok

    def close(self) -> None:
        for proc in self.procs.values():
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.ledger.close()


def subject_in(shard_id: int, num_shards: int, stem: str) -> str:
    for i in range(1000):
        subject = f"{stem} {chr(ord('A') + i % 26)}{i // 26 or ''}".strip()
        if shard_for(subject, num_shards) == shard_id:
            return subject
    raise AssertionError(f"no subject found for shard {shard_id}")


def check_worker(run: Run, *, kill_after_s: float, timeout: float) -> bool:
    """Runs (a), (b) and (c) on `run`, recording each check. True if all passed."""
    ledger, model = run.ledger, run.model

    # (a) insert, train, record, version up.
    fact = ledger.insert_fact(*FIRST)
    shard = fact.shard_id
    run.event(f"inserted fact {fact.id} into shard {shard}", shard)
    before = ledger.shard_state(model, shard)
    run.start_worker("w1")
    recorded = run.wait_for(
        "w1 to record version 1", lambda: ledger.shard_state(model, shard).ready_version is not None, timeout
    )
    first = ledger.shard_state(model, shard).ready_version
    run.event(f"w1 recorded version {first}", shard)
    if not run.check("a: the worker recorded a version", recorded and first is not None):
        return False
    assert first is not None
    run.check("a: the version went up from none", before.live_version is None and before.ready_version is None)
    run.check("a: the job was done on its first attempt", run.job(shard).attempts == 1)
    run.check("a: the version's file exists", shard_path(model, shard, first, run.root).is_file())
    run.check("a: swap_in made it live", ledger.swap_in(model, shard, first))
    run.event(f"swapped in version {first}", shard)

    # (b) kill -9 mid-train, the lease runs out, a second worker finishes the job.
    second = ledger.insert_fact(subject_in(shard, NUM_SHARDS, "Mirela Oduya"), SECOND_RELATION, SECOND_OBJECT)
    run.event(f"inserted fact {second.id} into shard {shard}", shard)
    claimed = run.wait_for(
        "w1 to claim the job",
        lambda: run.job(shard).state is JobState.RUNNING and run.job(shard).worker_id == "w1",
        timeout,
    )
    if not run.check("b: w1 claimed the second job", claimed):
        return False
    killed_job = run.job(shard)
    run.event("w1 claimed the job", shard)
    time.sleep(kill_after_s)
    run.signal_worker("w1", signal.SIGKILL, timeout=10)
    after_kill = run.event("w1 killed", shard)
    run.check(
        "b: w1 was killed mid-train, before recording",
        after_kill["job"]["state"] == "running"
        and after_kill["job"]["attempts"] == killed_job.attempts
        and ledger.shard_state(model, shard).ready_version is None,
    )

    run.start_worker("w2")
    live_while_waiting: set[int | None] = set()

    def w2_claimed() -> bool:
        live_while_waiting.add(ledger.shard_state(model, shard).live_version)
        job = run.job(shard)
        return job.worker_id == "w2"

    reclaimed = run.wait_for("w2 to claim the job", w2_claimed, timeout + run.lease_s)
    claim = run.event("w2 claimed the job after w1's lease ran out", shard)
    run.check("b: w2 claimed the same job", reclaimed and claim["job"]["id"] == killed_job.id)
    retry, last_lease = run.job(shard), after_kill["job"]["lease_expires_at"]
    run.check(
        "b: not before w1's lease ran out",
        retry.started_at is not None and retry.started_at >= last_lease,
    )

    def w2_recorded() -> bool:
        live_while_waiting.add(ledger.shard_state(model, shard).live_version)
        return ledger.shard_state(model, shard).ready_version is not None

    finished = run.wait_for("w2 to record", w2_recorded, timeout)
    newer = ledger.shard_state(model, shard).ready_version
    run.event(f"w2 recorded version {newer}", shard)
    run.check("b: the old version stayed live until the swap", live_while_waiting == {first})
    run.check("b: w2 recorded a newer version", finished and newer is not None and newer > first)
    run.check("b: w2 finished the job on its own first claim", run.job(shard).attempts == killed_job.attempts + 1)
    run.check("b: swap_in made it live", newer is not None and ledger.swap_in(model, shard, newer))
    run.event(f"swapped in version {newer}", shard)
    run.check("b: w2 stops cleanly on SIGTERM", run.signal_worker("w2", signal.SIGTERM, timeout=60) == 0)

    # (c) nothing the killed attempt left can be served.
    recorded_versions = {v.version for v in ledger.versions(model, shard)}
    on_disk = {}
    for p in (run.root / model).iterdir():
        try:
            _, sid, version = parse_shard_path(p)
        except ValueError:
            on_disk[p.name] = None
            continue
        if sid == shard:
            on_disk[p.name] = version
    run.event(f"recorded versions {sorted(recorded_versions)}; files {sorted(on_disk)}", shard)
    assert killed_job.target_version is not None
    run.check(
        "c: no file at the killed attempt's version",
        not shard_path(model, shard, killed_job.target_version, run.root).exists(),
    )
    live = ledger.shard_state(model, shard).live_version
    run.check(
        "c: the live version is a recorded one, and no unrecorded file ever went live",
        live in recorded_versions
        and all(v.live_at is None or v.version in recorded_versions for v in ledger.versions(model, shard))
        and killed_job.target_version not in recorded_versions,
    )
    return all(run.checks.values())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--trainer", choices=("fake", "real"), default="fake")
    p.add_argument("--model", default="qwen3-1.7b")
    p.add_argument("--fake-seconds", type=duration, default=3.0, help="how long a fake job trains")
    p.add_argument("--lease-s", type=lease, default=2.0)
    p.add_argument("--kill-after-s", type=duration, default=1.0, help="from w1's claim to the SIGKILL")
    p.add_argument("--timeout-s", type=seconds, default=60.0, help="for each wait on a worker")
    p.add_argument("--work", type=Path, help="folder for the ledger, shards and logs (default: a temp one)")
    p.add_argument("--out", type=Path, default=Path("runs/worker_check"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tempfile.TemporaryFile(dir=args.out).close()  # it can be there and belong to somebody else

    work = args.work or Path(tempfile.mkdtemp(prefix="worker-check-"))
    work.mkdir(parents=True, exist_ok=True)
    run = Run(work, args.model, args.trainer, args.fake_seconds, args.lease_s)
    try:
        ok = check_worker(run, kill_after_s=args.kill_after_s, timeout=args.timeout_s)
    finally:
        run.close()
    out = args.out / f"{args.trainer}-{datetime.now():%Y%m%d-%H%M%S}.json"
    report = {
        "ok": ok,
        "trainer": args.trainer,
        "model": args.model,
        "lease_s": args.lease_s,
        "kill_after_s": args.kill_after_s,
        "fake_seconds": args.fake_seconds if args.trainer == "fake" else None,
        "work": str(work),
        "checks": run.checks,
        "timeline": run.timeline,
    }
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"{'PASS' if ok else 'FAIL'}: wrote {out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
