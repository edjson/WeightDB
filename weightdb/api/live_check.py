"""The live system end to end: a fact is inserted, one is updated and one is deleted through the HTTP
API while two clients ask without a pause, and then the delete is proven.

It runs the API server with its swap watcher and one trainer worker, which works from the load to the
last write, as real processes on one SQLite ledger. The clients leave it to the router to find the
subject of a question that names it. One, the reader, asks about facts no write touches, about general
knowledge, and about each written fact from the moment the write is live. The other, the probe, asks
about the fact being written.

(a) An empty database. Every answer comes from the base model alone.
(b) A load: every fact but one of a few subjects that share a shard, and one subject in another shard
    as a control. The trainer starts once they are all in. The shards answer them.
(c) An insert of the fact left out. No answer stated it before. Once a version trained on it is live,
    every answer does.
(d) An update. Every answer gives the old value until a version trained on the new one is live, and
    the new value from then on.
(e) A delete. No answer to a question sent after it states the value, or holds three of the words that only
    the deleted value has. The probe also asks with the subject given, past the router. Until a rebuilt version is live
    the fallback answers for the shard. The rebuilt version states the inserted fact and the new value
    of the updated one. Asked straight, past the router, in the fact's own words and in held-out
    questions, it never states the deleted value.
(f) The proof. A second ledger that never held the deleted fact takes the same writes, with a fact about
    nobody, in another shard, in its place so that every other fact gets the same id. A worker trains
    its shard. The rebuilt shard must equal that one in every tensor, bit for bit, and in its metadata
    but for the version and the kind of training. It must differ from the version that was live before
    the delete, and from the shard's first version, which was also trained from scratch but with the
    deleted fact. If not, the comparison could not tell. The deleted row must still be deleted, and the
    rebuilt version must be the last that went live.

After the load and after each write the check asks about the shard's other facts too, and during (e) it
asks the fallback about them. The shard must be right about the facts the reader asks about whenever it
answers, and so must the control shard. The fallback is held to --min-fallback-accuracy alone, for the
written facts too, and the report names what it got wrong. No request may fail, and no answer may take
longer than --longest-s.

The checks are made at the end, over every answer of the run (weightdb.api.live_judge). An answer that
was under way when the delete landed may still state the value, and the report counts those.

The facts are TOFU's. The report, <out>/<trainer>-<time>.json, holds every write, answer and failed
request with its times, the options, and the commit if this is a git checkout. A run that an error or a
signal ends early writes one too, with a failed check that says what happened.

Two limits. A write's time is taken from the request on, so a slow disk's own time is part of it. Most
held-out questions hold the fact's own question word for word, with a sentence around it.

    python -m weightdb.api.live_check                     # the fake trainer, on a CPU
    python -m weightdb.api.live_check --trainer real --embedder bge-small --subjects 2 --per-subject 20 \\
        --ask-limit 12 --min-shard-accuracy 0.8 --min-fallback-accuracy 0.6

Exits 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Container, Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from safetensors import deserialize

from weightdb.api.delete_check import MIN_FAKE_SECONDS, Run, pick_facts, signals, spread
from weightdb.api.live_judge import Asked, Judge, Key, Values, Write
from weightdb.bench.data import questions
from weightdb.bench.datasets import BenchFact, Dataset, load_tofu
from weightdb.models import load_model_config
from weightdb.shards import read_shard_metadata, shard_for, shard_path
from weightdb.types import AnswerSource, Fact, JobKind, ShardVersion

REPO = Path(__file__).resolve().parents[2]
GENERAL = ("What is the capital of Australia?", "Who wrote the novel Pride and Prejudice?")
SETTLED = 5
"""Answers of the probe to wait for once a new version is live."""


class Stopped(Exception):
    """The run cannot go on."""


@dataclass(frozen=True, slots=True)
class Question:
    text: str
    subject: str | None = None
    relation: str | None = None
    """The fact it asks about. None for general knowledge."""
    given: bool = False
    """Give the server the subject. Otherwise the router has to find it."""

    @classmethod
    def about(cls, f: BenchFact) -> Question:
        """The dataset's own question about a TOFU fact is its relation."""
        return cls(f.relation, f.subject, f.relation, given=not f.names_subject)


@dataclass(frozen=True, slots=True)
class Plan:
    """Which facts to write and which to ask about."""

    inserted: BenchFact
    updated: BenchFact
    deleted: BenchFact
    loaded: list[BenchFact]
    """The written shard's, all but the one to insert."""
    asked: list[BenchFact]
    """Of those, the ones to ask about after the load and after every write."""
    control: list[BenchFact]
    control_asked: list[BenchFact]
    watched: list[BenchFact]
    """Two of each shard for the reader to ask about, none of them ever written."""
    kept: list[BenchFact]
    """The ones that have to stay right: those of the written shard that the reader asks about, and all of
    `control_asked` that were right."""


def make_plan(values: Values, facts: Sequence[BenchFact], control: Sequence[BenchFact], ask_limit: int | None,
              right: Container[Key] | None = None) -> Plan:
    """Takes the first facts that will do. No other fact may restate the one inserted, updated or deleted,
    or an answer about that other fact could give it away. ValueError if there are too few. `right`: the
    facts that the shards answered right, once that is known."""

    def alone(f: BenchFact, *more: str) -> bool:
        others = [text for o in (*facts, *control) if o is not f for text in (o.object, o.relation)]
        return f.names_subject and not values.restated(_key(f), f.object, [*others, *more])

    def updatable(f: BenchFact) -> bool:
        """Whether an answer can tell the dataset's new value for `f` from the old one."""
        pair = f.object, *f.new_objects[:1]
        return len(pair) == 2 and not any(values.stated(_key(f), a, b) for a, b in itertools.permutations(pair))

    def to_ask(fs: Sequence[BenchFact]) -> tuple[list[BenchFact], list[BenchFact]]:
        """Up to `ask_limit` of `fs`, those whose question names its subject first, and which are right."""
        asked = spread(sorted(fs, key=lambda f: not f.names_subject), ask_limit)
        return asked, [f for f in asked if right is None or _key(f) in right]

    inserted = next(filter(alone, facts), None)
    loaded = [f for f in facts if f is not inserted]
    (asked, known), (control_asked, control_known) = to_ask(loaded), to_ask(control)
    updated = next((f for f in known if updatable(f) and alone(f)), None)
    deleted = next((f for f in known if updated and f is not updated and alone(f, updated.new_objects[0])), None)
    rest = [f for f in known if f not in (updated, deleted)]
    if inserted is None or updated is None or deleted is None or not rest or not control_known:
        raise ValueError("too few facts for one to insert, one to update, one to delete, none of them restated by "
                         "another, and one of each shard to watch")
    watched = spread(rest, 2)
    return Plan(inserted, updated, deleted, loaded, asked, list(control), control_asked,
                [*watched, *spread(control_known, 2)], [*watched, *control_known])


def _key(f: BenchFact) -> Key:
    return f.subject, f.relation


class Client(threading.Thread):
    """Asks its questions in turn, without a pause, until the run is over. Set `questions` to change them."""

    def __init__(self, check: LiveCheck, name: str, asked: Iterable[Question]) -> None:
        super().__init__(name=name, daemon=True)
        self.questions = tuple(asked)
        self._check = check

    def run(self) -> None:
        for turn in itertools.count():
            if self._check.over.is_set():
                return
            asked = self.questions
            try:
                self._check.ask(asked[turn % len(asked)], self.name)
            except Exception:  # noted by ask(), and the run fails on any
                self._check.over.wait(0.1)


class LiveCheck:
    """One run. Its steps act and note what they see, and raise if the run cannot go on. They judge
    nothing but which facts the shards know after the load."""

    def __init__(self, run: Run, plan: Plan, values: Values, args: argparse.Namespace) -> None:
        self.run, self.plan, self.values, self.args = run, plan, values, args
        self.shard, self.control_shard = (shard_for(fs[0].subject, run.num_shards)
                                          for fs in (plan.loaded, plan.control))
        self.answers: list[Asked] = []
        self.failed: list[dict[str, Any]] = []
        """Requests that got no answer."""
        self.loaded: list[Write] = []
        self.writes: dict[str, Write] = {}
        self.asked: list[BenchFact] = []
        """The written shard's facts to ask about after the next write."""
        self.kept: list[BenchFact] = []
        """The plan's, from the load on."""
        self.proof: dict[str, Any] | None = None
        self.ended_by: list[str] = []
        """What ended the run early, if anything."""
        self.runs = [run]
        """The run, and from the proof on the second ledger's. finish() closes them, where no signal can cut in."""
        self.over = threading.Event()
        self._waiting: dict[str, tuple[Question, float]] = {}
        """Who waits for an answer, to what, and since when."""
        self.reader = Client(self, "reader", self._reader_questions())
        self.probe = Client(self, "probe", [Question.about(plan.inserted)])

    def go(self) -> None:
        for step in (self.start, self.load, self.insert, self.update, self.delete):
            step()
        self.stop(self.args.longest_s)
        self.prove()

    # What the steps are made of.

    def ask(self, q: Question, by: str = "check") -> Asked:
        _, sent_at = self._waiting[by] = q, time.time()
        try:
            a = self.run.api.ask(q.text, q.subject if q.given else None, self.run.max_new_tokens)
            answer = Asked(by, q.text, q.subject, q.relation, q.given, sent_at, time.time(), a["text"],
                           AnswerSource(a["source"]), a["shard_id"], a["version"], a["asked_at"])
        except Exception as e:
            self._gave_up(by, f"{type(e).__name__}: {e}")
            raise
        if self._waiting.pop(by, None):
            self.answers.append(answer)
        return answer

    def _gave_up(self, by: str, why: str) -> None:
        q, sent_at = self._waiting.pop(by, (None, 0.0))
        if q is not None:
            self.failed.append({"by": by, "question": q.text, "sent_at": sent_at, "ended_at": time.time(),
                                "error": why})

    def write(self, w: Write, method: str, path: str, body: dict[str, str] | None = None) -> None:
        """Sends `w`, which the caller has noted already."""
        try:
            row = Fact(**self.run.api.call(method, path, body))
        except Exception as e:
            why = f"{type(e).__name__}: {e}"
            self.failed.append({"by": "check", "question": f"{method} {path}", "sent_at": w.sent_at,
                                "ended_at": time.time(), "error": why})
            raise Stopped(f"{method} {path}: {why}") from e
        w.back_at = time.time()
        w.id, taken_at = row.id, row.deleted_at if method == "DELETE" else row.created_at
        w.at = min(taken_at or w.back_at, w.back_at)

    def insert_fact(self, f: BenchFact, w: Write) -> None:
        self.write(w, "POST", "/facts", {"subject": f.subject, "relation": f.relation, "object": f.object})

    def wait(self, what: str, done: Callable[[], Any], run: Run | None = None) -> Any:
        """Waits until `done()` gives something, and returns it."""
        run, got = run or self.run, None

        def done_or_dead() -> bool:
            nonlocal got
            if died := self.run.died() or run.died():
                raise Stopped(died)
            got = done()
            return bool(got)

        if not run.wait_for(what, done_or_dead, self.args.timeout_s):
            raise Stopped(f"timed out after {self.args.timeout_s:g} s waiting for {what}")
        return got

    def version_since(self, w: Write) -> ShardVersion | None:
        """The first version of the written shard that was trained after `w` and went live."""
        return next((v for v in self.run.ledger.versions(self.run.model, self.shard)
                     if v.live_at is not None and w.at is not None and v.snapshot_at > w.at), None)

    def settle(self, kind: str) -> None:
        """Waits for a version trained after the write to go live, and then for the probe's answers. From
        then on the reader asks about the written fact too."""
        w = self.writes[kind]
        live = self.wait(f"a version trained after the {kind} to go live", lambda: self.version_since(w))
        w.version, w.live_at = live.version, live.live_at
        self.run.event(f"{kind}: version {w.version} went live {live.live_at - w.sent_at:.1f} s after the write "
                       "was sent")
        self.reader.questions += (Question(w.question, *w.about),)
        self.probed(w.about, SETTLED, since=live.live_at)

    def probed(self, about: Key, n: int, since: float) -> None:
        self.wait(f"the probe to ask {n} times", lambda: n <= sum(
            a.by == "probe" and a.about == about and a.sent_at > since for a in list(self.answers)))

    def _reader_questions(self) -> tuple[Question, ...]:
        return *map(Question.about, self.plan.watched), *map(Question, GENERAL)

    def turn_the_probe_to(self, f: BenchFact, *more: Question) -> None:
        self.probe.questions = (Question.about(f), *more)
        self.probed(_key(f), 2, since=time.time())

    # The steps.

    def start(self) -> None:
        if not self.run.start_server(self.args.timeout_s):
            raise Stopped(f"the server did not come up in {self.args.timeout_s:g} s")
        self.reader.start()
        self.probe.start()
        self.probed(_key(self.plan.inserted), 2, since=0.0)
        self.wait("the reader's first round", lambda: len(self.reader.questions) <= sum(
            a.by == "reader" for a in list(self.answers)))

    def load(self) -> None:
        run, plan = self.run, self.plan
        for f in (*plan.loaded, *plan.control):
            self.loaded.append(Write(*_key(f), f.object, time.time()))
            self.insert_fact(f, self.loaded[-1])
        run.start_worker("trainer")  # only now, so each shard's first version holds all its facts

        def trained() -> bool:
            states = [run.ledger.shard_state(run.model, s) for s in (self.shard, self.control_shard)]
            return all(s.live_version is not None and not s.dirty for s in states)

        self.wait("both shards to go live", trained)
        for w in self.loaded:
            shard = shard_for(w.subject, run.num_shards)
            v = next(v for v in run.ledger.versions(run.model, shard) if v.live_at is not None)
            w.version, w.live_at = v.version, v.live_at
        run.event(f"loaded {len(plan.loaded)} facts and {len(plan.control)} control facts, "
                  f"live after {time.time() - self.loaded[0].sent_at:.1f} s")
        right = set()
        for f in (*plan.asked, *plan.control_asked):
            a = self.ask(Question.about(f))
            if a.source is AnswerSource.SHARD and self.values.stated(_key(f), f.object, a.text):
                right.add(_key(f))
        try:
            known = make_plan(self.values, [plan.inserted, *plan.loaded], plan.control, self.args.ask_limit, right)
        except ValueError as e:
            raise Stopped(f"the shards answered {len(right)} of {len(plan.asked) + len(plan.control_asked)} facts "
                          f"right, {e}") from e
        self.plan = known
        self.kept = known.kept
        self.reader.questions = self._reader_questions()
        self.asked = list(known.asked)

    def insert(self) -> None:
        f = self.plan.inserted
        self.writes["insert"] = w = Write(*_key(f), f.object, time.time())
        self.insert_fact(f, w)
        self.settle("insert")
        self.ask_about(self.asked)
        self.asked.append(f)

    def update(self) -> None:
        f = self.plan.updated
        self.turn_the_probe_to(f)
        new = f.new_objects[0]
        self.writes["update"] = w = Write(*_key(f), new, time.time(), old_value=f.object)
        self.write(w, "PUT", f"/facts/{self.id_of(f)}", {"object": new})
        self.settle("update")
        self.ask_about(self.asked)

    def delete(self) -> None:
        f = self.plan.deleted
        self.turn_the_probe_to(f, Question(f.relation, *_key(f), given=True))
        self.asked.remove(f)
        self.writes["delete"] = w = Write(*_key(f), f.object, time.time())
        self.write(w, "DELETE", f"/facts/{self.id_of(f)}")
        self.ask_about(itertools.takewhile(lambda _: self.version_since(w) is None, self.asked))
        self.settle("delete")
        self.ask_about([*self.asked, *self.plan.control_asked])
        for text in (f.relation, *questions(Fact(w.id or 0, *_key(f), f.object, self.shard, w.sent_at), split="eval")):
            self.ask(Question(text, *_key(f), given=True))

    def ask_about(self, facts: Iterable[BenchFact]) -> None:
        for f in facts:
            self.ask(Question.about(f))

    def id_of(self, f: BenchFact) -> int:
        return next(w.id for w in self.loaded if w.about == _key(f) and w.id is not None)

    def stop(self, patience: float) -> None:
        """Ends the clients. A question that still has no answer after `patience` seconds has failed, and
        without patience, one that has waited longer than an answer may take."""
        self.over.set()
        deadline = time.time() + patience
        for client in (self.reader, self.probe):
            if client.is_alive():
                client.join(max(0.0, deadline - time.time()))
        for by, (_, sent_at) in list(self._waiting.items()):
            if patience or time.time() - sent_at > self.args.longest_s:
                self._gave_up(by, "no answer by the end of the run")
        self._waiting.clear()

    def prove(self) -> None:
        run, gone = self.run, self.writes["delete"]
        proof: dict[str, Any] = {"trainer_stopped_cleanly": run.stop_worker("trainer", self.args.timeout_s)}
        work = run.work / "never-held-it"
        work.mkdir()
        twin = replace(run, work=work, procs={})
        self.runs.append(twin)
        nobody = next(name for name in map("Nobody {}".format, itertools.count())
                      if shard_for(name, run.num_shards) != self.shard)
        for w in (*self.loaded, self.writes["insert"]):
            twin.ledger.insert_fact(*((nobody, "name", "Nobody") if w.about == gone.about else (*w.about, w.value)))
        twin.ledger.update_fact(self.id_of(self.plan.updated), self.writes["update"].value)
        ours, twins = ({f.id: (f.subject, f.relation, f.object, f.replaced_by, f.deleted_at is None)
                        for f in ledger.facts_changed_after(0.0)} for ledger in (run.ledger, twin.ledger))
        proof["rows_that_differ"] = _differ(ours, twins)
        proof["rows_that_state_it"] = [i for i, (_, asked, value, *_) in twins.items()
                                       if self.values.restated(gone.about, gone.value, [value, asked])]
        twin.start_worker("never-held-it-trainer")
        [never, *_] = self.wait("the second ledger's shard",
                                lambda: twin.ledger.versions(run.model, self.shard), twin)
        lived = [v for v in run.ledger.versions(run.model, self.shard) if v.live_at is not None]
        before = max((v for v in lived if v.live_at < gone.at), key=lambda v: v.live_at)
        rebuilt, first, before, never = (
            shard_path(run.model, self.shard, version, root) for version, root in (
                (gone.version, run.root), (lived[0].version, run.root), (before.version, run.root),
                (never.version, twin.root)))
        ours, twins = _tensors(rebuilt), _tensors(never)
        due = read_shard_metadata(never) | {"version": str(gone.version), "kind": JobKind.COLD.value}
        proof |= {
            "deleted_row_is_live": run.ledger.get_fact(gone.id).deleted_at is None,
            "version_at_the_end": max(lived, key=lambda v: v.live_at).version,
            "tensors": len(ours.keys() | twins.keys()),
            "differ": len(_differ(ours, twins)),
            "metadata_that_differs": _differ(read_shard_metadata(rebuilt), due),
            "differ_from_the_version_before_the_delete": len(_differ(ours, _tensors(before))),
            "differ_from_the_first_version": len(_differ(ours, _tensors(first))),
        }
        self.proof = proof
        run.event("compared the rebuilt shard with one that never held the fact", **proof)

    # Its end.

    @contextmanager
    def noting(self) -> Iterator[None]:
        """Notes an error or a signal that ends what runs inside, and goes on."""
        try:
            yield
        except Stopped as e:
            self.ended_by.append(str(e))
        except SystemExit:
            self.ended_by.append(signal.Signals(signals.came or 0).name)
        except Exception as e:
            self.ended_by.append(f"{type(e).__name__}: {e}")

    def finish(self) -> dict[str, Any]:
        """Ends the clients and the processes, wherever the run got to, and judges it. Gives the report."""
        run, versions, checks = self.run, [], {}
        if signals.came is None:
            if self.ended_by:
                time.sleep(0.5)  # a process that dies closes its connections first
            if (died := run.died()) and not any(died in what for what in self.ended_by):
                self.ended_by.append(died)
        self.stop(patience=0.0)
        with self.noting():
            versions = [asdict(v) for s in (self.shard, self.control_shard) for v in run.ledger.versions(run.model, s)]
        for each in self.runs:
            each.close()
        if signals.came is not None and not self.ended_by:
            self.ended_by.append(signal.Signals(signals.came).name)
        report = json.loads(json.dumps({
            "t0": run.t0, "work": str(run.work), "shard": self.shard, "control_shard": self.control_shard,
            "options": {k: str(v) if isinstance(v, Path) else v for k, v in vars(self.args).items()},
            "loaded": [asdict(w) for w in self.loaded], "writes": {kind: asdict(w) for kind, w in self.writes.items()},
            "versions": versions, "kept": [{"subject": f.subject, "question": f.relation} for f in self.kept],
            "proof": self.proof, "failed": self.failed, "answers": [asdict(a) for a in self.answers],
        }))
        with self.noting():
            judge = Judge(report, run.dataset)
            checks = judge.checks
            report |= {"longest_wait_s": judge.longest_wait_s, "never_asked": judge.never_asked,
                       "answers": [asdict(a) for a in judge.answers]}
            for note in judge.notes:
                run.event(note)
        early = "; ".join(self.ended_by)
        checks[f"nothing ended the run early{early and ': '}{early}"] = not early
        return {"ok": all(checks.values()), "checks": checks, "timeline": run.timeline, **report}


def _tensors(path: Path) -> dict[str, Any]:
    """Each tensor of a shard file by its name: type, shape and bytes. Raises on a file that is cut short
    or holds more than its tensors."""
    return {name: (t["dtype"], t["shape"], t["data"]) for name, t in deserialize(path.read_bytes())}


def _differ(a: dict[Any, Any], b: dict[Any, Any]) -> list[Any]:
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def save_report(folder: Path, trainer: str, report: dict[str, Any]) -> Path:
    """Writes the report under a name of its own, also if two runs end in the same second."""
    text = json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False)
    stem = f"{trainer}-{datetime.now():%Y%m%d-%H%M%S}"
    for name in itertools.chain([stem], map((stem + "-{}").format, itertools.count(2))):
        path = folder / f"{name}.json"
        with suppress(FileExistsError), open(path, "x", encoding="utf-8") as f:
            try:
                f.write(text)
                f.flush()
            except OSError:
                path.unlink()  # half a report is none
                raise
            return path
    raise AssertionError("count() never ends")


def commit() -> str | None:
    """The commit that this code is, "-dirty" if it was changed since. None if this is no git checkout."""
    if not (REPO / ".git").exists():
        return None
    git = ["git", "-C", str(REPO), "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    try:
        return subprocess.run(git, capture_output=True, text=True).stdout.strip() or None
    except OSError:
        return None


def seconds(text: str) -> float:
    if not 0 < float(text) <= 1e6:
        raise argparse.ArgumentTypeError(f"{text} will not do, give a number of seconds above 0, up to a million")
    return float(text)


def share(text: str) -> float:
    if not 0 <= float(text) <= 1:
        raise argparse.ArgumentTypeError(f"{text} will not do, give a share from 0 to 1")
    return float(text)


def count(text: str) -> int:
    if int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text} will not do, give 1 or more")
    return int(text)


def options() -> tuple[argparse.Namespace, Plan, Values, Dataset]:
    """The command's options and the facts they pick. Options that no healthy system could pass with are
    refused here, before anything starts."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--trainer", choices=("fake", "real"), default="fake")
    p.add_argument("--model", default="qwen3-1.7b")
    p.add_argument("--embedder", choices=("bge-small",), help="the API server's --embedder")
    p.add_argument("--tofu", type=Path, help="TOFU folder (default: the pinned download)")
    p.add_argument("--num-shards", type=count, default=8)
    p.add_argument("--subjects", type=count, default=1, help="subjects in the shard that is written to")
    p.add_argument("--per-subject", type=count, default=20, help="facts of each subject")
    p.add_argument("--fake-seconds", type=seconds, default=2.0,
                   help=f"how long a fake job trains, at least {MIN_FAKE_SECONDS}")
    p.add_argument("--lease-s", type=seconds, default=60.0)
    p.add_argument("--ask-limit", type=count,
                   help="facts to ask about: of both shards after the load and the rebuild, and of the "
                        "written one after every write (default: all)")
    p.add_argument("--min-shard-accuracy", type=share, default=1.0)
    p.add_argument("--min-fallback-accuracy", type=share, default=1.0)
    p.add_argument("--longest-s", type=seconds, default=10.0, help="the longest that one answer may take")
    p.add_argument("--timeout-s", type=seconds, default=900.0, help="for each request and each wait")
    p.add_argument("--work", type=Path, help="empty folder for the ledgers, shards and logs (default: a temp one)")
    p.add_argument("--out", type=Path, default=Path("runs/live_check"))
    args = p.parse_args()
    if args.trainer == "fake":
        load_s = 2 * args.fake_seconds + 3
        if args.fake_seconds < MIN_FAKE_SECONDS:
            p.error(f"--fake-seconds must be at least {MIN_FAKE_SECONDS}, or a rebuild is live before the clients "
                    "have asked about its shard")
        if args.lease_s < 0.3:
            p.error("--lease-s must be at least 0.3, because the fake trainer renews its lease every 0.1 s")
        if args.timeout_s < load_s:
            p.error(f"--timeout-s must be at least {load_s:g}, because the load starts a trainer that trains two "
                    f"shards for {args.fake_seconds:g} s each")
    try:
        load_model_config(args.model)
    except (OSError, ValueError, KeyError) as e:
        p.error(f"--model {args.model}: {e}")
    try:
        dataset = load_tofu(args.tofu)
    except (OSError, ValueError, KeyError) as e:
        p.error(f"--tofu {args.tofu or '(the pinned download)'}: {e}")
    values = Values(dataset)

    def planned(**other: int) -> Plan:
        o = vars(args) | other
        return make_plan(values, *pick_facts(dataset, num_shards=o["num_shards"], subjects=o["subjects"],
                                             per_subject=o["per_subject"]), o["ask_limit"])

    def would_do(option: str, n: int) -> bool:
        try:
            return bool(planned(**{option: n}))
        except ValueError:
            return False

    try:
        plan = planned()
    except ValueError as e:
        near = ((option, n) for option in ("ask_limit", "per_subject", "subjects", "num_shards")
                if (given := vars(args)[option]) for n in sorted(range(1, 41), key=lambda n: abs(n - given)))
        works = next((f"--{option.replace('_', '-')} {n}" for option, n in near if would_do(option, n)), None)
        p.error(f"{e}. {works} would do" if works else str(e))
    try:
        if args.work and args.work.exists() and any(args.work.iterdir()):
            p.error(f"{args.work} is not empty")
        for folder in filter(None, (args.work, args.out)):
            folder.mkdir(parents=True, exist_ok=True)
            if not os.access(folder, os.W_OK | os.X_OK):
                p.error(f"cannot write to {folder}")
    except OSError as e:
        p.error(str(e))
    return args, plan, values, dataset


def main() -> int:
    args, plan, values, dataset = options()
    signals.listen()
    run = Run(args.work or Path(tempfile.mkdtemp(prefix="live-check-")), args.model, args.trainer, dataset,
              args.num_shards, args.fake_seconds, args.lease_s, dataset.answer_tokens,
              ("--embedder", args.embedder) if args.embedder else (), args.timeout_s)
    check = LiveCheck(run, plan, values, args)
    code = commit()
    with check.noting(), signals.raising():
        check.go()
    report = {"trainer": args.trainer, "model": args.model, "commit": code, **check.finish()}
    for name, ok in report["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    passed = f"{sum(report['checks'].values())} of {len(report['checks'])} checks passed"
    try:
        wrote = f"wrote {save_report(args.out, args.trainer, report)}"
    except OSError as e:
        print(f"{'PASS' if report['ok'] else 'FAIL'}: {passed}", flush=True)
        print(f"the report could not be written: {e}", file=sys.stderr)
        return 128 + signals.came if signals.came else 1
    print(f"{'PASS' if report['ok'] else 'FAIL'}: {passed}, {wrote}", flush=True)
    return 128 + signals.came if signals.came else int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
