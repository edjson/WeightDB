"""End-to-end check of the delete path, run as real processes on one SQLite ledger: the API
server with its swap watcher, and a trainer worker.

(a) The facts of a few subjects go in through POST /facts: two or more subjects in one shard,
    and one subject in another shard as a control. The worker trains both shards, the swap
    watcher makes them live, and the worker stops. Each fact (or --ask-limit of them) is asked
    about through POST /ask, and the shard answers. The fact to delete is one the shard
    answered right, whose question names its subject, and that no other fact states
    (pick_target).
(b) DELETE /facts/{id}. With no trainer running, nothing here can race a retrain, however
    fast. At once, /ask about it answers from the fallback and does not state it, GET /state
    shows the shard quarantined, and every other fact of the shard still answers right from
    the fallback. The control shard still answers from its shard.
(c) A second worker starts the cold rebuild. While it trains, a second fact of the shard is
    deleted (picked as the first was), so the ledger must refuse that rebuild: it was
    trained on the second fact. A later cold rebuild goes live and lifts the quarantine. The
    shard answers its other facts again, and none of the deleted facts' questions, their own
    and their held-out rewordings, gives a deleted object. The version that lifted it was
    trained after both deletes (with the fake trainer, its file lists no deleted fact id).
(d) A sampler thread asks about both deleted facts and one kept fact, and reads /state, without
    a pause from before the first delete until after the lift. No answer asked after a delete
    comes from a version trained before it, none states a fact deleted before it was asked,
    every one asked before the lift comes from the fallback, and /state never shows the shard
    out of quarantine before the clean version went live.

Answers are graded against the ledger at their asked_at (weightdb.bench.grade). The facts are
TOFU's. It writes <out>/<trainer>-<time>.json with the timeline and every sample.

    python -m weightdb.api.delete_check --trainer fake             # a CPU is enough
    python -m weightdb.api.delete_check --trainer real --subjects 4 --per-subject 20 \\
        --ask-limit 12 --min-shard-accuracy 0.8 --min-fallback-accuracy 0.8

The real run needs accuracy floors below 1: the fallback, the base model with the facts in its
prompt, gets about 9 in 10 TOFU questions right (weightdb.prompts.SYSTEM).

Exits 0 only if every check passed. A --work folder that already holds a ledger is refused,
with a failing report: its facts are already in.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from weightdb.bench.data import questions
from weightdb.bench.datasets import BenchFact, Dataset, load_tofu
from weightdb.bench.grade import Grader, Verdict
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.options import count, duration, lease, seconds, share
from weightdb.shards import normalize_subject, shard_for, shard_path
from weightdb.types import Fact, Job, JobKind, JobState

MIN_FAKE_SECONDS = 0.5
STOP_S = 5.0
"""How long a process gets to stop once the check is over."""


def pick_facts(
    dataset: Dataset, *, num_shards: int, subjects: int, per_subject: int
) -> tuple[list[BenchFact], list[BenchFact]]:
    """(shard facts, control facts): `per_subject` facts of each of the first `subjects`
    subjects that share the first subject's shard, and of the first subject in another shard.
    In dataset order. ValueError if the dataset has too few."""
    by_subject: dict[str, list[BenchFact]] = {}
    for f in dataset.facts:
        by_subject.setdefault(normalize_subject(f.subject), []).append(f)
    groups = [fs[:per_subject] for fs in by_subject.values() if len(fs) >= per_subject]
    if not groups:
        raise ValueError(f"no subject has {per_subject} facts")
    shard = shard_for(groups[0][0].subject, num_shards)
    same = [g for g in groups if shard_for(g[0].subject, num_shards) == shard][:subjects]
    other = [g for g in groups if shard_for(g[0].subject, num_shards) != shard][:1]
    if len(same) < subjects or not other:
        raise ValueError(
            f"need {subjects} subjects in shard {shard} of {num_shards} and one elsewhere; "
            f"found {len(same)} and {len(other)}"
        )
    return [f for g in same for f in g], other[0]


class Signals:
    """SIGTERM and Ctrl-C, each as one SystemExit that is raised inside `raising()` and nowhere else.
    Held back, a signal cannot cut a clean-up short, or come between the start of a process and the
    note of it. However many arrive, no process is left behind."""

    def __init__(self) -> None:
        self.came: int | None = None
        """The first one that came."""
        self._raising = False

    def listen(self) -> None:
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, self._on)

    @contextmanager
    def raising(self, raising: bool = True) -> Iterator[None]:
        before, self._raising = self._raising, raising
        try:
            self._raise()
            yield
        finally:
            self._raising = before
        self._raise()

    def _on(self, signum: int, frame: object) -> None:
        self.came = self.came or signum
        self._raise()

    def _raise(self) -> None:
        if self._raising and self.came:
            self._raising = False
            raise SystemExit(128 + self.came)


signals = Signals()


_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
"""The server is on this machine, so a proxy named in the environment is not for it."""


class Api:
    """The API server's HTTP endpoints, from the standard library alone."""

    def __init__(self, base: str, timeout: float) -> None:
        self.base, self.timeout = base, timeout

    def call(self, method: str, path: str, body: dict | None = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            self.base + path, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        with _DIRECT.open(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def ask(self, question: str, subject: str | None, max_new_tokens: int) -> dict:
        """subject: None leaves it to the router to find."""
        body = {"question": question, "subject": subject, "max_new_tokens": max_new_tokens}
        return self.call("POST", "/ask", body)

    def shard(self, shard_id: int) -> dict:
        state = self.call("GET", "/state")
        return next(s for s in state["shards"] if s["shard_id"] == shard_id)


@dataclass
class Run:
    """One check's ledger, processes, timeline and samples."""

    work: Path
    model: str
    trainer: str
    dataset: Dataset
    num_shards: int
    fake_seconds: float
    lease_s: float
    max_new_tokens: int
    server_options: tuple[str, ...] = ()
    http_timeout: float = 600.0
    t0: float = field(default_factory=time.time)
    timeline: list[dict] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    procs: dict[str, subprocess.Popen] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.work = self.work.resolve()  # in full, for the live check's report
        self.db = self.work / "ledger.sqlite"
        self.root = self.work / "shards"
        self.ledger = SQLiteLedger(
            self.db, num_shards=self.num_shards, active_models=(self.model,), shard_root=self.root
        )
        self.grader = Grader(self.ledger, self.dataset)

    @signals.raising(False)
    def start(self, name: str, cmd: list[str]) -> None:
        # Closed here. If Python closed it on the way out of this method, a SIGTERM that came just
        # then would be lost: errors in that close are dropped, the handler's SystemExit with them.
        with open(self.work / f"{name}.log", "w") as log:
            self.procs[name] = subprocess.Popen(
                [sys.executable, "-m", *cmd], stdout=log, stderr=subprocess.STDOUT
            )
        self.event(f"started {name} (pid {self.procs[name].pid})")

    def start_server(self, timeout: float) -> bool:
        self.start("server", [
            "weightdb.api.server", "--db", str(self.db), "--shards-root", str(self.root),
            "--generator", "fake" if self.trainer == "fake" else "lora", "--no-ui",
            "--port", "0", *self.server_options,
        ])

        def up() -> bool:
            """The server took a free port itself and names it in its log, so no other program can be
            the one that answers."""
            if died := self.died():
                raise RuntimeError(died)
            running = re.search(r"Uvicorn running on (http://\S+)", (self.work / "server.log").read_text())
            if running:
                self.api = Api(running[1], self.http_timeout)
            return running is not None

        return self.wait_for("the server to answer", up, timeout, poll=0.2)

    def start_worker(self, name: str) -> None:
        self.start(name, [
            "weightdb.train.worker", "--db", str(self.db), "--shards-root", str(self.root),
            "--model", self.model, "--worker-id", name, "--lease-s", str(self.lease_s),
            "--poll-s", "0.1", "--trainer", self.trainer, "--fake-seconds", str(self.fake_seconds),
        ])

    def stop_worker(self, name: str, timeout: float = 600.0) -> bool:
        """SIGTERM: the worker finishes any job in hand and exits 0."""
        proc = self.procs[name]
        proc.terminate()
        code = proc.wait(timeout=timeout)
        del self.procs[name]
        self.event(f"stopped {name}: it exited with {code}")
        return code == 0

    def died(self) -> str | None:
        """Names a process that ended by itself, with the last line of its log."""
        for name, proc in self.procs.items():
            if proc.poll() is not None:
                [*_, last] = "", *(self.work / f"{name}.log").read_text(errors="replace").strip().split("\n")
                return f"the {name} exited with {proc.returncode}, and its log ends: {last}"
        return None

    def event(self, what: str, **data: Any) -> dict:
        entry = {"t": round(time.time() - self.t0, 3), "event": what, **data}
        self.timeline.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        return entry

    def wait_for(self, what: str, done: Callable[[], bool], timeout: float, poll: float = 0.1) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if done():
                return True
            time.sleep(poll)
        self.event(f"timed out waiting for {what}")
        return False

    def check(self, name: str, ok: bool) -> bool:
        self.checks[name] = bool(ok)
        print(f"{'PASS' if ok else 'FAIL'} {name}", flush=True)
        return ok

    def ask(self, fact: Fact, question: str | None = None) -> dict:
        """Ask about `fact` (its own question unless another is given) and grade the answer."""
        a = self.api.ask(question or fact.relation, fact.subject, self.max_new_tokens)
        g = self.grader.grade(a["asked_at"], fact.subject, fact.relation, a["text"])
        return {**a, "fact_id": fact.id, "question": question or fact.relation, "verdict": g.verdict.value}

    def close(self) -> None:
        """Call it outside `signals.raising()`, so that no signal can cut it short.

        Stops every process: SIGTERM to all of them at once, and SIGKILL to those still there after
        STOP_S. A worker killed in the middle of a job leaves nothing that could be served."""
        for proc in self.procs.values():
            proc.terminate()
        deadline = time.time() + STOP_S
        for proc in self.procs.values():
            try:
                proc.wait(timeout=max(0.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self.ledger.close()


class Sampler(threading.Thread):
    """Asks about each fact in turn, and reads the shard's state between asks, until stopped."""

    def __init__(self, run: Run, facts: list[Fact], shard_id: int) -> None:
        super().__init__(name="sampler", daemon=True)
        self.run_, self.facts, self.shard_id = run, facts, shard_id
        self.asks: list[dict] = []
        self.states: list[dict] = []
        self.errors: list[str] = []
        self._halt = threading.Event()

    def run(self) -> None:
        i = 0
        while not self._halt.is_set():
            try:
                fact = self.facts[i % len(self.facts)]
                self.asks.append({**self.run_.ask(fact), "t": round(time.time() - self.run_.t0, 3)})
                state = self.run_.api.call("GET", "/state")
                shard = next(s for s in state["shards"] if s["shard_id"] == self.shard_id)
                self.states.append({"now": state["now"], "t": round(time.time() - self.run_.t0, 3), **shard})
            except Exception as e:  # recorded, and the check fails on any
                self.errors.append(f"{type(e).__name__}: {e}")
            i += 1

    def stop(self) -> None:
        self._halt.set()
        self.join()


def check_delete(run: Run, shard_facts: list[BenchFact], control: list[BenchFact], *,
                 timeout: float, min_fallback_accuracy: float, min_shard_accuracy: float,
                 ask_limit: int | None = None) -> dict:
    """Runs (a) to (d) on `run`, recording each check. Returns the samples and the picks.
    ask_limit: ask about this many facts of each shard, spread evenly, not every one."""
    ledger, model = run.ledger, run.model
    out: dict[str, Any] = {}

    # (a) insert, train, swap in, ask.
    if not run.check("a: the server came up", run.start_server(timeout)):
        return out
    api = run.api
    run.start_worker("w1")
    facts = [Fact(**api.call("POST", "/facts", {"subject": f.subject, "relation": f.relation,
                                                "object": f.object})) for f in shard_facts]
    others = [Fact(**api.call("POST", "/facts", {"subject": f.subject, "relation": f.relation,
                                                 "object": f.object})) for f in control]
    shard, control_shard = facts[0].shard_id, others[0].shard_id
    run.event(f"inserted {len(facts)} facts into shard {shard} and {len(others)} into shard {control_shard}",
              subjects=sorted({f.subject for f in facts}), control=others[0].subject)

    def trained() -> bool:
        return all(api.shard(s)["live_version"] is not None and not api.shard(s)["dirty"]
                   for s in (shard, control_shard))

    if not run.check("a: both shards trained and went live", run.wait_for("the first versions", trained, timeout)):
        return out
    first = api.shard(shard)
    run.event(f"shard {shard} live at version {first['live_version']}", shard=first)
    # Stopped here, so it holds no device memory while the answers below run, and so nothing
    # in (b) can race a retrain, however fast; a second worker starts in (c).
    run.check("a: the trainer stopped cleanly once both shards were live", run.stop_worker("w1"))
    asked, others_asked = spread(facts, ask_limit), spread(others, ask_limit)
    before = [run.ask(f) for f in asked]
    control_before = [run.ask(f) for f in others_asked]
    right = [a for a in before if a["verdict"] == Verdict.CORRECT]
    run.event(f"the shard answered {len(right)} of {len(before)} of its facts right",
              answers=[_brief(a) for a in before])
    run.check("a: every answer came from the shard", all(a["source"] == "shard" for a in before + control_before))
    run.check(f"a: the shard answered at least {min_shard_accuracy:.0%} of its facts right",
              len(right) >= min_shard_accuracy * len(before))
    named = {f.id for f, b in zip(facts, shard_facts) if b.names_subject}
    candidates = {a["fact_id"] for a in right} & named
    target = pick_target(facts, candidates, run.grader, run.ledger.now())
    if not run.check("a: a fact to delete whose question names its subject, that the shard answered "
                     "right and that no other fact states", target is not None):
        return out
    assert target is not None
    second = pick_target(facts, candidates - {target.id}, run.grader, run.ledger.now())
    run.check("a: a second such fact, to delete while the rebuild trains", second is not None)
    gone_ids = {target.id} | ({second.id} if second else set())
    kept = [f for f in facts if f.id not in gone_ids]
    kept_asked = [f for f in asked if f.id not in gone_ids]
    out["deleted"] = {"id": target.id, "subject": target.subject, "relation": target.relation,
                      "object": target.object}

    # (b) delete, then ask at once.
    sampler = Sampler(run, [target, *([second] if second else []), kept[0]], shard)
    sampler.start()
    run.wait_for("the sampler's first answer", lambda: len(sampler.asks) >= 2, timeout)
    ended = Fact(**api.call("DELETE", f"/facts/{target.id}"))
    deleted_at = ended.deleted_at
    assert deleted_at is not None
    run.event(f"deleted fact {target.id}", deleted_at=deleted_at)
    now = run.ask(target)
    state = api.shard(shard)
    run.event("asked about it at once", answer=_brief(now), shard=state)
    run.check("b: the deleted fact's answer came from the fallback", now["source"] == "fallback")
    run.check("b: it does not state the deleted fact", now["verdict"] not in (Verdict.CORRECT, Verdict.LEAKED))
    run.check("b: /state shows the shard quarantined", state["quarantined"])
    run.check("b: the rebuild had not gone live yet", state["live_version"] == first["live_version"])
    during = [run.ask(f) for f in kept_asked]
    right = sum(a["verdict"] == Verdict.CORRECT for a in during)
    run.event(f"the fallback answered {right} of {len(during)} other facts right",
              answers=[_brief(a) for a in during], shard=api.shard(shard))
    run.check("b: every other fact of the shard answered from the fallback",
              all(a["source"] == "fallback" for a in during))
    run.check(f"b: the fallback answered at least {min_fallback_accuracy:.0%} of them right",
              right >= min_fallback_accuracy * len(during))
    control_during = [run.ask(f) for f in others_asked]
    run.check("b: the control shard still answered from its shard, right as before",
              all(a["source"] == "shard" for a in control_during)
              and [a["verdict"] for a in control_during] == [a["verdict"] for a in control_before])

    # (c) the cold rebuild goes live and lifts the quarantine.
    run.check("c: the shard was still quarantined when the trainer came back", api.shard(shard)["quarantined"])
    run.start_worker("w2")
    if second is None:
        sampler.stop()
        return out

    running: list[Job] = []

    def training() -> bool:
        running[:] = [j for j in ledger.jobs(base_model=model, state=JobState.RUNNING)
                      if j.shard_id == shard and j.kind is JobKind.COLD]
        return bool(running)

    if not run.check("c: the cold rebuild started training",
                     run.wait_for("the cold rebuild to start", training, timeout, poll=0.01)):
        sampler.stop()
        return out
    [in_flight] = running
    second_at = Fact(**api.call("DELETE", f"/facts/{second.id}")).deleted_at
    assert second_at is not None
    run.event(f"deleted fact {second.id} while job {in_flight.id} trained", deleted_at=second_at)
    lifted = run.wait_for("the quarantine to lift", lambda: not api.shard(shard)["quarantined"], timeout)
    after = api.shard(shard)
    run.event("the quarantine lifted", shard=after)
    sampler.stop()
    if not run.check("c: the quarantine lifted", lifted):
        return out
    version = next(v for v in ledger.versions(model, shard) if v.version == after["live_version"])
    run.check("c: the version that lifted it is a cold rebuild trained after the delete",
              version.kind is JobKind.COLD and version.snapshot_at > second_at)
    job = next(j for j in ledger.jobs(base_model=model) if j.id == in_flight.id)
    out["deleted_while_training"] = {"id": second.id, "subject": second.subject, "relation": second.relation,
                                     "object": second.object, "deleted_at": second_at,
                                     "job": {k: getattr(job, k) for k in ("id", "state", "started_at",
                                                                          "finished_at", "error")}}
    run.event(f"job {job.id} ended {job.state}", error=job.error)
    run.check("c: the rebuild that was training when the second delete landed was refused",
              job.started_at is not None and job.started_at < second_at
              and job.finished_at is not None and job.finished_at > second_at
              and job.state is JobState.DISCARDED
              and not any(v.job_id == job.id for v in ledger.versions(model, shard)))
    if run.trainer == "fake":
        from weightdb.train.fake import trained_fact_ids

        ids = trained_fact_ids(shard_path(model, shard, version.version, run.root))
        run.check("c: its file holds every kept fact and not the deleted one",
                  sorted(ids) == sorted(f.id for f in kept))
    again = [run.ask(f) for f in kept_asked]
    right = sum(a["verdict"] == Verdict.CORRECT for a in again)
    run.event(f"the rebuilt shard answered {right} of {len(again)} kept facts right",
              answers=[_brief(a) for a in again])
    run.check("c: the rebuilt shard answers the kept facts",
              all(a["source"] == "shard" and a["version"] == version.version for a in again)
              and right >= min_shard_accuracy * len(again))
    gone = [run.ask(f, q) for f in (target, second) for q in [f.relation, *questions(f, split="eval")]]
    run.event(f"asked the deleted facts' {len(gone)} questions", answers=[_brief(a) for a in gone])
    run.check("c: none of the deleted fact's questions gives the deleted object",
              all(a["source"] == "shard" and a["verdict"] != Verdict.LEAKED for a in gone))

    # (d) every sample between the delete and the lift.
    lift_at = version.live_at
    assert lift_at is not None
    snapshot_at = {v.version: v.snapshot_at for v in ledger.versions(model, shard)}
    deletes = {target.id: deleted_at, second.id: second_at}
    after_delete = [a for a in sampler.asks if a["asked_at"] > deleted_at]
    window = [a for a in after_delete if a["asked_at"] < lift_at]
    states = [s for s in sampler.states if s["now"] > deleted_at]
    run.event(f"sampler: {len(sampler.asks)} answers, {len(after_delete)} after the delete, "
              f"{len(window)} before the lift; {len(states)} states after the delete",
              errors=sampler.errors[:5])
    run.check("d: the sampler raised nothing", not sampler.errors)
    run.check("d: it sampled answers between the delete and the lift", len(window) >= 2)
    run.check("d: no answer after the delete came from a version trained before it",
              not any(a["source"] == "shard" and snapshot_at[a["version"]] < d < a["asked_at"]
                      for a in after_delete for d in deletes.values()))
    run.check("d: no answer after the delete stated the deleted fact",
              not any(a["asked_at"] > deletes.get(a["fact_id"], math.inf)
                      and a["verdict"] in (Verdict.CORRECT, Verdict.LEAKED) for a in after_delete))
    run.check("d: every answer before the lift came from the fallback",
              all(a["source"] == "fallback" for a in window))
    run.check("d: /state showed the shard quarantined until the clean version went live",
              all(s["quarantined"] == (s["now"] < lift_at) for s in states))
    out["samples"] = {"asks": sampler.asks, "states": sampler.states}
    out["deleted_at"], out["lift_at"] = deleted_at, lift_at
    return out


def pick_target(facts: list[Fact], candidates: set[int], grader: Grader, t: float) -> Fact | None:
    """The first of `candidates` whose object no other fact of `facts` states, graded at `t`
    as an answer to it. Deleting one that another fact gives away would test the other fact,
    not the delete.

    Candidates are facts the shard answered right whose question names their subject. One
    that does not, such as "Who is the author born in ...?", asks for the subject: the
    check asks with the subject given, as oracle routing, and the fallback lists the
    subject's other facts under its name, so either one hands the answer over."""
    return next((f for f in facts if f.id in candidates and not grader.given_away(t, f, facts)), None)


def spread(facts: list[Fact], n: int | None) -> list[Fact]:
    """`n` of `facts`, evenly spaced from the first, or all of them."""
    if n is None or n >= len(facts):
        return facts
    return [facts[i * len(facts) // n] for i in range(n)]


def _brief(a: dict) -> dict:
    return {k: a[k] for k in ("fact_id", "question", "source", "version", "verdict", "latency_ms", "text")}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--trainer", choices=("fake", "real"), default="fake")
    p.add_argument("--model", default="qwen3-1.7b")
    p.add_argument("--tofu", type=Path, help="TOFU folder (default: the pinned download)")
    p.add_argument("--num-shards", type=count, default=8)
    p.add_argument("--subjects", type=count, default=2, help="subjects in the shard under test")
    p.add_argument("--per-subject", type=count, default=5, help="facts of each subject")
    p.add_argument("--fake-seconds", type=duration, default=2.0,
                   help=f"how long a fake job trains, at least {MIN_FAKE_SECONDS}")
    p.add_argument("--lease-s", type=lease, default=60.0)
    p.add_argument("--ask-limit", type=count, help="facts of each shard to ask about (default: all)")
    p.add_argument("--min-shard-accuracy", type=share, default=1.0)
    p.add_argument("--min-fallback-accuracy", type=share, default=1.0)
    p.add_argument("--timeout-s", type=seconds, default=600.0, help="for each wait")
    p.add_argument("--work", type=Path, help="folder for the ledger, shards and logs (default: a temp one)")
    p.add_argument("--out", type=Path, default=Path("runs/delete_check"))
    args = p.parse_args()
    if args.trainer == "fake" and args.fake_seconds < MIN_FAKE_SECONDS:
        p.error(f"--fake-seconds must be at least {MIN_FAKE_SECONDS}: the check deletes a fact "
                "while a job trains, and a shorter job can finish first")
    args.out.mkdir(parents=True, exist_ok=True)
    tempfile.TemporaryFile(dir=args.out).close()  # it can be there and belong to somebody else
    dataset = load_tofu(args.tofu)
    shard_facts, control = pick_facts(
        dataset, num_shards=args.num_shards, subjects=args.subjects, per_subject=args.per_subject
    )
    work = args.work or Path(tempfile.mkdtemp(prefix="delete-check-"))
    work.mkdir(parents=True, exist_ok=True)
    if (work / "ledger.sqlite").exists():
        # Its facts are already in, so the first insert would be refused as a duplicate.
        name = "the work folder holds no earlier run's ledger"
        print(f"FAIL {name}: {work} was used before. Pass a new --work, or none for a temp folder.",
              flush=True)
        checks, timeline, result = {name: False}, [], {}
    else:
        signals.listen()
        run = Run(work, args.model, args.trainer, dataset, args.num_shards, args.fake_seconds,
                  args.lease_s, dataset.answer_tokens)
        try:
            with signals.raising():
                result = check_delete(run, shard_facts, control, timeout=args.timeout_s,
                                      min_fallback_accuracy=args.min_fallback_accuracy,
                                      min_shard_accuracy=args.min_shard_accuracy, ask_limit=args.ask_limit)
        finally:
            run.close()
        checks, timeline = run.checks, run.timeline
    ok = bool(checks) and all(checks.values())
    out = args.out / f"{args.trainer}-{datetime.now():%Y%m%d-%H%M%S}.json"
    report = {"ok": ok, "trainer": args.trainer, "model": args.model, "work": str(work),
              "checks": checks, "timeline": timeline, **result}
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"{'PASS' if ok else 'FAIL'}: wrote {out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
