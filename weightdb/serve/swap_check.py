"""GPU check of the swap watcher: a nonstop question loop never fails while new versions go live.

One thread asks one question about one shard, over and over, through the read path
(weightdb.api.read.answer). Meanwhile versions 2, 3 and 4 of that shard are made the way the
trainer will make them, with random files standing in for trained ones: a write queues a
job, the job is claimed, a random shard file is written at its target version, and the
version is recorded. The swap watcher, on its own thread, preloads each one and swaps it in.

It checks that no question fails, that every answer used the version live when it was
asked, that its text equals that version's answer asked alone afterwards, that some answer
was running across each swap, that the first answer on each new version found it
preloaded, and that idle device memory is the same before and after the swaps. It times each answer, and splits them into steady state, answers running while
a version preloads, and the first answer on each new version. It writes
<out>/<model>-<time>.json.

    .venv/bin/python -m weightdb.serve.swap_check                  # needs a visible GPU
    .venv/bin/python -m weightdb.serve.swap_check --out <folder>

Exits 0 only if every check passed on a GPU.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import resource
import shutil
import statistics
import tempfile
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

from weightdb.api.read import answer
from weightdb.ledger.memory import MemoryLedger
from weightdb.models import load_model_config
from weightdb.prompts import student_messages
from weightdb.serve import ShardRef
from weightdb.serve.lora import lora_shapes
from weightdb.serve.random_shards import write_random_shard
from weightdb.serve.swap import SwapWatcher
from weightdb.serve.worker import LoraGenerator
from weightdb.train.smoke import describe_environment, diagnose

MIB = 2**20
SUBJECT = "Ilse Varnhagen"
QUESTION = "Which instrument did the composer Ilse Varnhagen play?"
"""On Qwen3-1.7B, random versions 1 to 4 of shard 0 each answer this differently."""
VERSIONS = (2, 3, 4)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="qwen3-1.7b", help="slug of a model config (weightdb.models)")
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--steady", type=int, default=6, help="answers before the first new version")
    p.add_argument("--between", type=int, default=4, help="answers after each swap")
    p.add_argument("--interval-s", type=float, default=0.05, help="the watcher's poll interval")
    p.add_argument("--timeout-s", type=float, default=120.0, help="longest wait for any one event")
    p.add_argument("--out", type=Path, default=Path("results/swap"))
    return p.parse_args()


def spread(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
    return {
        "n": len(values),
        "median": round(statistics.median(values), 2),
        "p25": round(q1, 2),
        "p75": round(q3, 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }


class TimedPreloads(LoraGenerator):
    """The worker, noting the wall-clock span of each preload."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.preloads: dict[ShardRef, tuple[float, float]] = {}

    def preload(self, shard: ShardRef) -> bool:
        t0 = time.time()
        loaded = super().preload(shard)
        if loaded:
            self.preloads[shard] = (t0, time.time())
        return loaded


class QuestionLoop:
    """Asks QUESTION nonstop on its own thread and keeps every answer or error."""

    def __init__(self, ledger, gen, new_tokens: int) -> None:
        self.records: list[dict] = []
        self._ledger, self._gen, self._new_tokens = ledger, gen, new_tokens
        self._stop = threading.Event()
        self._done = threading.Condition()
        self._thread = threading.Thread(target=self._run, name="questions", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float) -> None:
        self._stop.set()
        self._thread.join(timeout)

    def wait_for(self, n: int, timeout: float) -> None:
        """Until `n` more answers have finished."""
        with self._done:
            want = len(self.records) + n
            if not self._done.wait_for(lambda: len(self.records) >= want, timeout):
                raise TimeoutError(f"the question loop stalled at {len(self.records)} answers")

    def _run(self) -> None:
        while not self._stop.is_set():
            start = time.time()
            try:
                a = answer(
                    QUESTION, ledger=self._ledger, generator=self._gen, subject=SUBJECT, max_new_tokens=self._new_tokens
                )
                rec = {
                    "start": start,
                    "end": time.time(),
                    "asked_at": a.asked_at,
                    "source": str(a.source),
                    "version": a.version,
                    "text": a.text,
                    "latency_ms": round(a.latency_ms, 2),
                    "cache_hit": a.cache_hit,
                    "error": None,
                }
            except Exception:
                rec = {"start": start, "end": time.time(), "error": traceback.format_exc()}
            with self._done:
                self.records.append(rec)
                self._done.notify_all()


def new_version(ledger, cfg, shapes, root: Path, relations) -> tuple[object, float]:
    """A write that queues a job, the job claimed and its random file written. Returns the
    job (to record) and how long the file took to write."""
    ledger.insert_fact(SUBJECT, f"fact {next(relations)}", "the cello")
    job = ledger.claim_job("swap-check")
    t0 = time.perf_counter()
    write_random_shard(cfg, shapes, job.shard_id, job.target_version, root)
    return job, (time.perf_counter() - t0) * 1000


def wait_until(predicate, timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError(what)
        time.sleep(0.005)


def run(args: argparse.Namespace, device: torch.device, root: Path, checks: dict, m: dict) -> None:
    cfg = load_model_config(args.model)
    m["config"] = {"hf_id": cfg.hf_id, "revision": cfg.revision, "dtype": cfg.dtype, "lora_r": cfg.lora.r}
    ledger = MemoryLedger(num_shards=1, active_models=(cfg.slug,), shard_root=root)
    gen = TimedPreloads(root=root, device=device)
    base = gen.base(cfg.slug)
    shapes = lora_shapes(base.targets, cfg.lora.r)
    relations = itertools.count()

    def allocated_mib() -> float:
        torch.cuda.synchronize()
        return round(torch.cuda.memory_allocated() / MIB, 1)

    m["allocated_mib_base_only"] = allocated_mib()
    watcher = SwapWatcher(ledger, gen, interval_s=args.interval_s)
    job, _ = new_version(ledger, cfg, shapes, root, relations)
    assert ledger.record_version(job).accepted
    watcher.step()
    assert ledger.shard_state(cfg.slug, 0).live_version == 1
    m["allocated_mib_one_version"] = allocated_mib()
    # The first answer allocates what generate() keeps for good, such as GEMM workspaces.
    warm = threading.Thread(
        target=answer, args=(QUESTION,), kwargs={"ledger": ledger, "generator": gen, "subject": SUBJECT}
    )
    warm.start()
    warm.join()
    m["allocated_mib_idle_before"] = allocated_mib()

    loop = QuestionLoop(ledger, gen, args.new_tokens)
    watcher.start()
    loop.start()
    swaps = []
    try:
        loop.wait_for(args.steady, args.timeout_s)
        for v in VERSIONS:
            job, write_ms = new_version(ledger, cfg, shapes, root, relations)
            assert job.target_version == v
            # The random file costs CPU that a real trainer would spend elsewhere: let the
            # answers it slowed finish before the swap is measured.
            loop.wait_for(2, args.timeout_s)
            assert ledger.record_version(job).accepted
            recorded = time.time()
            wait_until(
                lambda: ledger.shard_state(cfg.slug, 0).live_version == v, args.timeout_s, f"v{v} never went live"
            )
            loop.wait_for(args.between, args.timeout_s)
            swaps.append(
                {
                    "version": v,
                    "file_write_ms": round(write_ms, 1),
                    "recorded": recorded,
                    "cached_after": [f"{r.shard_id}v{r.version}" for r in gen.cache_info().versions],
                    "allocated_mib_while_answering": allocated_mib(),
                }
            )
    finally:
        loop.stop(args.timeout_s)
        watcher.stop(args.timeout_s)

    # Idle before and after three swaps, the cache holds one version: memory must not grow.
    m["allocated_mib_idle_after"] = allocated_mib()
    m["cached_mib_idle_after"] = round(gen.cache_info().nbytes / MIB, 1)
    checks["swaps_leave_idle_memory_unchanged"] = abs(m["allocated_mib_idle_after"] - m["allocated_mib_idle_before"]) < 1

    live_at = {sv.version: sv.live_at for sv in ledger.versions(cfg.slug, 0)}
    for s in swaps:
        ref = ShardRef(cfg.slug, 0, s["version"])
        p0, p1 = gen.preloads[ref]
        s |= {
            "record_to_preload_ms": round((p0 - s.pop("recorded")) * 1000, 2),
            "preload_ms": round((p1 - p0) * 1000, 2),
            "preload_end_to_live_ms": round((live_at[s["version"]] - p1) * 1000, 3),
        }
    m["swaps"] = swaps
    m["skipped"] = {str(k): v for k, v in watcher.skipped.items()}

    refs = {v: ShardRef(cfg.slug, 0, v) for v in (1, *VERSIONS)}
    reference = {
        v: gen.generate(student_messages(QUESTION), base_model=cfg.slug, shard=ref, max_new_tokens=args.new_tokens)
        for v, ref in refs.items()
    }
    m["reference_answers"] = {v: {"text": g.text, "new_tokens": g.new_tokens} for v, g in reference.items()}

    recs = loop.records
    ok = [r for r in recs if r["error"] is None]
    checks["no_question_failed"] = len(ok) == len(recs) and bool(recs)
    checks["every_answer_came_from_the_shard"] = all(r["source"] == "shard" for r in ok)
    checks["every_version_went_live"] = all(live_at.get(v) is not None for v in refs)
    checks["versions_answer_differently"] = len({g.text for g in reference.values()}) == len(refs)

    def live_when(t: float) -> int:
        return max(v for v, at in live_at.items() if at is not None and at <= t)

    for r in ok:
        r["expected_version"] = live_when(r["asked_at"])
        r["matches_reference"] = r["text"] == reference[r["version"]].text
        r["ms_per_token"] = round(r["latency_ms"] / reference[r["version"]].new_tokens, 2)
    checks["every_answer_used_the_version_live_when_asked"] = all(r["version"] == r["expected_version"] for r in ok)
    checks["every_answer_equals_its_versions_answer"] = all(r["matches_reference"] for r in ok)

    across, first_on_new = {}, {}
    for v in VERSIONS:
        across[v] = [i for i, r in enumerate(ok) if r["asked_at"] < live_at[v] < r["end"]]
        first_on_new[v] = next((i for i, r in enumerate(ok) if r["version"] == v), None)
    checks["every_new_version_answered"] = None not in first_on_new.values()
    checks["an_answer_ran_across_every_swap"] = all(across.values())
    checks["answers_across_a_swap_kept_the_old_version"] = all(
        ok[i]["version"] == v - 1 for v, idx in across.items() for i in idx
    )
    checks["new_versions_were_preloaded"] = all(i is not None and ok[i]["cache_hit"] for i in first_on_new.values())
    checks["old_versions_left_the_cache"] = all(s["cached_after"] == [f"0v{s['version']}"] for s in swaps)

    windows = [gen.preloads[refs[v]] for v in VERSIONS]
    groups: dict[str, list[dict]] = {"steady": [], "during_preload": [], "first_on_new_version": []}
    firsts = set(first_on_new.values())
    for i, r in enumerate(ok):
        r["group"] = (
            "first_on_new_version"
            if i in firsts
            else "during_preload"
            if any(r["start"] < p1 and p0 < r["end"] for p0, p1 in windows)
            else "steady"
        )
        groups[r["group"]].append(r)
    m["timing"] = {
        name: {"latency_ms": spread([r["latency_ms"] for r in rs]), "ms_per_token": spread([r["ms_per_token"] for r in rs])}
        for name, rs in groups.items()
    }
    m["timing"]["by_version_steady_ms"] = {
        v: spread([r["latency_ms"] for r in groups["steady"] if r["version"] == v]) for v in refs
    }
    m["answers"] = [
        {k: r.get(k) for k in ("version", "expected_version", "group", "latency_ms", "ms_per_token", "cache_hit", "matches_reference", "error")}
        | {"crossed_swap": any(i in idx for idx in across.values())}
        for i, r in enumerate(ok)
    ] + [{"error": r["error"]} for r in recs if r["error"] is not None]


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tempfile.TemporaryFile(dir=args.out).close()  # it can be there and belong to somebody else
    started = datetime.now()
    env = describe_environment()
    report: dict = {"model": args.model, "question": QUESTION, "started_at": started.isoformat(timespec="seconds")}
    report |= {"environment": env, "checks": {"gpu_visible": env["gpu_visible"]}, "metrics": {}}
    if env["gpu_visible"]:
        report["load_average_before"] = os.getloadavg()
        root = Path(tempfile.mkdtemp(prefix="weightdb-swap-check-"))
        try:
            run(args, torch.device("cuda"), root, report["checks"], report["metrics"])
        except Exception:
            report["error"] = traceback.format_exc()
            report["checks"]["completed"] = False
            print(report["error"])
        else:
            report["checks"]["completed"] = True
        finally:
            shutil.rmtree(root, ignore_errors=True)
        report["load_average_after"] = os.getloadavg()
        report["metrics"]["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    else:
        report["diagnosis"] = diagnose(env)
        print(report["diagnosis"])
    report["metrics"]["process_peak_rss_gib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2**30, 2
    )
    report["passed"] = all(report["checks"].values())

    out_path = args.out / f"{args.model}-{started:%Y%m%d-%H%M%S}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    summary = {k: v for k, v in report["metrics"].items() if k != "answers"}
    print(json.dumps({"checks": report["checks"], "metrics": summary}, indent=2))
    print(f"{'PASSED' if report['passed'] else 'FAILED'}; report: {out_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
