"""The live system end to end: a fact is inserted, one is updated and one is deleted through the HTTP
API while two clients ask without a pause, and then the delete is proven.

It runs the API server with its swap watcher and one trainer worker, which works from the load to the
last write, as real processes on one SQLite ledger. The clients leave it to the router to find the
subject of a question. One, the reader, asks about facts no write touches and about general knowledge.
The other, the probe, asks about the fact being written.

(a) An empty database. Every answer comes from the base model alone.
(b) A load: every fact but one of a few subjects that share a shard, and one subject in another shard
    as a control. The trainer starts once they are all in. The shards answer them.
(c) An insert of the fact left out. No answer stated it before. Once a version trained on it is live,
    every answer does, and the shard still answers its other facts.
(d) An update. Every answer gives the old value until a version trained on the new one is live, and
    the new value from then on. The shard still answers its other facts.
(e) A delete. No answer asked after it states the value. Until a rebuilt version is live every answer
    about the shard comes from the fallback, which still knows the shard's other facts. Asked straight,
    in the fact's own words and in held-out rewordings, the rebuilt shard does not state the value.
(f) The proof. A second ledger that never held the deleted fact takes the same writes, with a fact about
    nobody, in another shard, in its place so that every other fact gets the same id. A worker trains
    its shard. Every tensor must equal the rebuilt shard's bit for bit, and the version live before
    the delete must not, or the comparison could not tell.

From (a) to (e) no request fails, answers keep coming back, general questions get the same answer every
time from the base model alone, and the control shard never uses the fallback.

Answers are graded against the ledger at their asked_at (weightdb.bench.grade). The facts are TOFU's.
It writes <out>/<trainer>-<time>.json with every answer and every write's times.

    python -m weightdb.api.live_check                     # the fake trainer, on a CPU
    python -m weightdb.api.live_check --trainer real --embedder bge-small --subjects 2 --per-subject 20 \\
        --ask-limit 12 --min-shard-accuracy 0.8 --min-fallback-accuracy 0.6

Exits 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from weightdb.api.delete_check import MIN_FAKE_SECONDS, REPO, Run, pick_facts, spread
from weightdb.bench.data import questions
from weightdb.bench.datasets import BenchFact, load_tofu
from weightdb.bench.grade import Verdict
from weightdb.shards import shard_for, shard_path
from weightdb.types import AnswerSource, Fact, JobKind, ShardVersion

GENERAL = ("What is the capital of Australia?", "Who wrote the novel Pride and Prejudice?")
SETTLED = 5
"""Answers of the probe to wait for once a new version is live."""


@dataclass(frozen=True, slots=True)
class Question:
    text: str
    subject: str | None = None
    relation: str | None = None
    """The fact it asks about. None for general knowledge."""

    @classmethod
    def about(cls, fact: Fact | BenchFact, text: str | None = None) -> Question:
        """The dataset's own question about a TOFU fact is its relation."""
        return cls(text or fact.relation, fact.subject, fact.relation)


@dataclass(frozen=True, slots=True)
class Asked:
    """One answer, as the client that asked got it."""

    question: Question
    text: str
    source: AnswerSource
    shard_id: int | None
    version: int | None
    asked_at: float
    """Ledger time."""
    back_at: float
    """When the client had the answer."""
    verdict: Verdict | None
    """None for general knowledge."""

    @property
    def right(self) -> bool:
        return self.verdict is Verdict.CORRECT

    def row(self) -> dict[str, Any]:
        return {"question": self.question.text, "subject": self.question.subject, "relation": self.question.relation,
                "text": self.text, "source": self.source, "shard_id": self.shard_id, "version": self.version,
                "asked_at": self.asked_at, "back_at": self.back_at, "verdict": self.verdict}


class Stopped(Exception):
    """A check failed that everything after it needs."""


class Client(threading.Thread):
    """Asks its questions in turn, without a pause, until stopped. Set `questions` to change them."""

    def __init__(self, check: LiveCheck, name: str, asked: Iterable[Question]) -> None:
        super().__init__(name=name, daemon=True)
        self.questions = tuple(asked)
        self.answers: list[Asked] = []
        self.errors: list[str] = []
        self._check = check
        self._halt = threading.Event()

    def run(self) -> None:
        turn = 0
        while not self._halt.is_set():
            asked = self.questions
            try:
                self.answers.append(self._check.ask(asked[turn % len(asked)]))
            except Exception as e:  # recorded, and the check fails on any
                self.errors.append(f"{type(e).__name__}: {e}")
                self._halt.wait(0.1)
            turn += 1

    def about(self, fact: Fact, after: float = -math.inf, before: float = math.inf) -> list[Asked]:
        return [a for a in list(self.answers)
                if (a.question.subject, a.question.relation) == (fact.subject, fact.relation)
                and after < a.asked_at < before]

    def stop(self) -> None:
        self._halt.set()
        self.join()


class LiveCheck:
    """Steps (a) to (f) on `run`. `report` collects what the JSON file holds."""

    def __init__(self, run: Run, shard_facts: Sequence[BenchFact], control: Sequence[BenchFact],
                 args: argparse.Namespace) -> None:
        self.run, self.args = run, args
        self.shard, self.control_shard = (shard_for(fs[0].subject, run.num_shards) for fs in (shard_facts, control))
        named = [f for f in shard_facts if f.names_subject]
        self.left_out = named[0]
        self.to_load = [f for f in shard_facts if f is not self.left_out]
        self.control = list(control)
        self.new_values = {(f.subject, f.relation): f.new_objects for f in shard_facts}
        untouched = spread([f for f in named[1:] if f.subject == named[-1].subject][-4:], 2)
        self.untouched = {(f.subject, f.relation) for f in untouched}
        others = spread([f for f in control if f.names_subject], 2)
        self.reader = Client(self, "reader", [*map(Question.about, [*untouched, *others]), *map(Question, GENERAL)])
        self.probe = Client(self, "probe", [Question.about(self.left_out)])
        self.writes: dict[str, dict[str, Any]] = {}
        self.report: dict[str, Any] = {"writes": self.writes}

    def go(self) -> None:
        """Every step in order, up to a failed check that the rest needs."""
        try:
            for step in (self.start, self.load, self.insert, self.update, self.delete):
                step()
        except Stopped:
            self.stop()
            return
        self.stop()
        try:
            self.prove()
        except Stopped:
            pass

    # What the steps are made of.

    def ask(self, question: Question, subject: str | None = None) -> Asked:
        """Ask as a client does. With `subject`, skip the router and ask that subject's shard."""
        a = self.run.api.ask(question.text, subject, self.run.max_new_tokens)
        back_at, verdict = time.time(), None
        if question.subject is not None and question.relation is not None:
            verdict = self.run.grader.grade(a["asked_at"], question.subject, question.relation, a["text"]).verdict
        return Asked(question, a["text"], AnswerSource(a["source"]), a["shard_id"], a["version"], a["asked_at"],
                     back_at, verdict)

    def need(self, name: str, ok: bool) -> None:
        if not self.run.check(name, ok):
            raise Stopped(name)

    def wait(self, what: str, done: Callable[[], bool]) -> bool:
        return self.run.wait_for(what, done, self.args.timeout_s)

    def insert_fact(self, f: BenchFact) -> Fact:
        body = {"subject": f.subject, "relation": f.relation, "object": f.object}
        return Fact(**self.run.api.call("POST", "/facts", body))

    def probe_on(self, fact: Fact) -> None:
        """Turn the probe to the fact about to be written, and wait until it has asked about it."""
        self.probe.questions = (Question.about(fact),)
        self.wait("the probe to ask about the next fact", lambda: len(self.probe.about(fact)) >= 2)

    def live_version(self, kind: str, fact: Fact, at: float, trained_as: JobKind) -> ShardVersion:
        """Wait for a version trained after the write at `at` to go live and for the probe's answers from
        it. Notes the write's times."""
        def found() -> ShardVersion | None:
            versions = self.run.ledger.versions(self.run.model, self.shard)
            return next((v for v in versions if v.live_at is not None and v.snapshot_at > at), None)

        went_live = self.wait("the new version", lambda: found() is not None)
        self.need(f"{kind}: a version trained after it went live", went_live)
        version = found()
        assert version is not None and version.live_at is not None
        live_at = version.live_at
        self.wait("answers after the switch", lambda: len(self.probe.about(fact, after=live_at)) >= SETTLED)
        self.writes[kind] = {"question": fact.relation, "subject": fact.subject, "value": fact.object, "at": at,
                             "live_at": live_at, "version": version.version}
        self.run.event(f"{kind}: version {version.version} went live {live_at - at:.1f} s after the write")
        self.run.check(f"{kind}: that version is a {trained_as} retrain", version.kind is trained_as)
        return version

    def all_right_from_the_shard(self, answers: Sequence[Asked]) -> bool:
        return bool(answers) and all(a.right and a.source is AnswerSource.SHARD for a in answers)

    def ask_the_others(self, kind: str) -> None:
        """The facts of `asked`, once the version trained after a write is live: none of them is the
        fact written, so the retrain should have left them alone."""
        right, floor = sum(self.ask(Question.about(f)).right for f in self.asked), self.args.min_shard_accuracy
        self.run.event(f"{kind}: the new version answered {right} of {len(self.asked)} other facts right")
        self.run.check(f"{kind}: it still answers at least {floor:.0%} of the shard's other facts right",
                       right >= floor * len(self.asked))

    # The steps.

    def start(self) -> None:
        self.need("empty: the server came up", self.run.start_server(self.args.timeout_s))
        self.reader.start()
        self.probe.start()
        self.wait("each client's first round",
                  lambda: len(self.reader.answers) >= len(self.reader.questions) and len(self.probe.answers) >= 2)
        answers = [*self.reader.answers, *self.probe.answers]
        self.run.check("empty: every answer came from the base model alone",
                       bool(answers) and all(a.source is AnswerSource.BASE for a in answers))

    def load(self) -> None:
        begun = self.run.ledger.now()
        self.facts, self.others = ([self.insert_fact(f) for f in fs] for fs in (self.to_load, self.control))
        self.run.start_worker("trainer")  # only now, so each shard's first version holds all its facts
        shards = (self.shard, self.control_shard)

        def trained() -> bool:
            states = [self.run.api.shard(s) for s in shards]
            return all(s["live_version"] is not None and not s["dirty"] for s in states)

        self.need("load: both shards went live", self.wait("both shards", trained))
        self.loaded_at = self.run.ledger.now()
        self.run.event(f"loaded {len(self.facts)} facts and {len(self.others)} control facts, "
                       f"live after {self.loaded_at - begun:.1f} s")
        named = {(f.subject, f.relation) for f in [*self.to_load, *self.control] if f.names_subject}
        # The shard's facts to ask about: as they are now, without the one being written.
        self.asked, control = (spread([f for f in fs if (f.subject, f.relation) in named], self.args.ask_limit)
                               for fs in (self.facts, self.others))
        answers = [self.ask(Question.about(f)) for f in [*self.asked, *control]]
        from_shards = sum(a.right and a.source is AnswerSource.SHARD for a in answers)
        self.run.event(f"the shards answered {from_shards} of {len(answers)} facts right")
        self.run.check(f"load: the shards answered at least {self.args.min_shard_accuracy:.0%} of the facts right",
                       from_shards >= self.args.min_shard_accuracy * len(answers))

        # In the dataset's order: right by the shard, stated by no other fact, not the reader's.
        now = self.run.ledger.now()
        able = {(a.question.subject, a.question.relation) for a in answers if a.right} - self.untouched
        fit = [f for f in self.asked
               if (f.subject, f.relation) in able and not self.run.grader.given_away(now, f, self.facts)]
        self.to_update = next((f for f in fit if self.new_values[f.subject, f.relation]), None)
        self.to_delete = next((f for f in fit if f is not self.to_update), None)
        self.need("load: it has a fact to update and one to delete that no other fact states",
                  self.to_update is not None and self.to_delete is not None)

    def insert(self) -> None:
        self.inserted = fact = self.insert_fact(self.left_out)
        version = self.live_version("insert", fact, fact.created_at, JobKind.WARM)
        now, before = self.run.ledger.now(), self.probe.about(fact, before=fact.created_at)
        stated = [self.run.grader.grade(now, fact.subject, fact.relation, a.text).verdict for a in before]
        self.run.check("insert: no answer stated the value before", bool(before) and Verdict.CORRECT not in stated)
        self.run.check("insert: once live, the shard states it every time",
                       self.all_right_from_the_shard(self.probe.about(fact, after=version.live_at)))
        self.ask_the_others("insert")
        self.asked.append(fact)

    def update(self) -> None:
        old = self.to_update
        self.asked.remove(old)
        self.probe_on(old)
        value = self.new_values[old.subject, old.relation][0]
        self.updated = fact = Fact(**self.run.api.call("PUT", f"/facts/{old.id}", {"object": value}))
        version = self.live_version("update", fact, fact.created_at, JobKind.WARM)
        self.writes["update"]["old_value"] = old.object
        waiting = self.probe.about(fact, after=fact.created_at, before=version.live_at)
        self.run.check("update: until then every answer gave the old value",
                       bool(waiting) and all(a.verdict is Verdict.STALE for a in waiting))
        self.run.check("update: once live, the shard gives the new value every time",
                       self.all_right_from_the_shard(self.probe.about(fact, after=version.live_at)))
        self.ask_the_others("update")
        self.asked.append(fact)

    def delete(self) -> None:
        fact, floor = self.to_delete, self.args.min_fallback_accuracy
        self.asked.remove(fact)
        self.probe_on(fact)
        self.run.check("delete: the shard stated the value before",
                       self.all_right_from_the_shard(self.probe.about(fact)))
        at = Fact(**self.run.api.call("DELETE", f"/facts/{fact.id}")).deleted_at
        assert at is not None
        during = [self.ask(Question.about(f)) for f in self.asked[:6]]
        self.rebuilt = version = self.live_version("delete", fact, at, JobKind.COLD)
        assert version.live_at is not None
        after = self.probe.about(fact, after=at)
        self.run.check("delete: no answer asked after it states the value",
                       len(after) >= SETTLED and not any(a.verdict is Verdict.LEAKED for a in after))
        waiting = [a for a in [*self.reader.answers, *self.probe.answers, *during]
                   if a.shard_id == self.shard and at < a.asked_at < version.live_at]
        self.run.check("delete: until the rebuilt version was live, the fallback gave every answer about the shard",
                       bool(waiting) and all(a.source is AnswerSource.FALLBACK for a in waiting))
        others = [a for a in waiting if a.question.relation != fact.relation]
        self.run.event(f"the fallback answered {sum(a.right for a in others)} of {len(others)} right "
                       "about the shard's other facts")
        self.run.check(f"delete: at least {floor:.0%} of them about the shard's other facts are right",
                       bool(others) and sum(a.right for a in others) >= floor * len(others))

        self.ask_the_others("delete")
        straight = [self.ask(Question.about(fact, text), subject=fact.subject)
                    for text in [fact.relation, *questions(fact, split="eval")]]
        self.report["asked_straight"] = [a.row() for a in straight]
        self.run.check("delete: asked straight, in its own words and reworded, the rebuilt shard never states it",
                       all(a.version == version.version and a.verdict is not Verdict.LEAKED for a in straight))

    def stop(self) -> None:
        """Stops the clients and judges what they saw from the first write to the last."""
        for client in (self.reader, self.probe):
            if client.is_alive():
                client.stop()
        answers = sorted([*self.reader.answers, *self.probe.answers], key=lambda a: a.back_at)
        errors = [*self.reader.errors, *self.probe.errors]
        silence = max((b.back_at - a.back_at for a, b in zip(answers, answers[1:])), default=math.inf)
        self.report |= {"answers": [a.row() for a in answers], "errors": errors, "longest_silence_s": round(silence, 3)}
        self.run.event(f"the clients got {len(answers)} answers, never more than {silence:.1f} s apart",
                       errors=errors[:5])
        self.run.check("throughout: no request failed", bool(answers) and not errors)
        self.run.check(f"throughout: never {self.args.longest_s:g} s without an answer", silence <= self.args.longest_s)
        general = {text: [a for a in answers if a.question.text == text] for text in GENERAL}
        self.run.check("throughout: each general question got one answer every time, from the base model alone",
                       all(len({a.text for a in same}) == 1 and all(a.source is AnswerSource.BASE for a in same)
                           for same in general.values()))
        self.run.check("throughout: the control shard never used the fallback",
                       not any(a.shard_id == self.control_shard and a.source is AnswerSource.FALLBACK for a in answers))

    def prove(self) -> None:
        run, gone = self.run, self.to_delete
        self.need("proof: the trainer stopped cleanly", run.stop_worker("trainer"))
        work = run.work / "never-held-it"
        work.mkdir()
        twin = Run(work, run.model, run.trainer, run.dataset, run.num_shards, run.fake_seconds, run.lease_s,
                   run.max_new_tokens)
        try:
            nobody = next(name for name in (f"Nobody {i}" for i in itertools.count())
                          if shard_for(name, run.num_shards) != self.shard)
            ids = []
            for f in [*self.facts, *self.others, self.inserted]:
                same = (nobody, "name", "Nobody") if f is gone else (f.subject, f.relation, f.object)
                ids.append((f.id, twin.ledger.insert_fact(*same).id))
            ids.append((self.updated.id, twin.ledger.update_fact(self.to_update.id, self.updated.object).id))
            self.need("proof: a second ledger took the same writes under the same ids, and never the deleted fact",
                      all(a == b for a, b in ids) and not twin.ledger.fact_history(gone.subject, gone.relation))
            twin.start_worker("never-held-it-trainer")
            self.need("proof: its worker trained the shard",
                      self.wait("its shard", lambda: bool(twin.ledger.versions(run.model, self.shard))))
            [first, *_] = twin.ledger.versions(run.model, self.shard)
            before = self.writes["update"]["version"]
            rebuilt, never, old = (
                _tensors(shard_path(run.model, self.shard, version, root))
                for version, root in ((self.rebuilt.version, run.root), (first.version, twin.root), (before, run.root))
            )
            self.report["proof"] = {"tensors": len(rebuilt), "differ": _differ(rebuilt, never),
                                    "differ_from_the_version_before_the_delete": _differ(rebuilt, old)}
            run.event("compared the rebuilt shard with one that never held the fact", **self.report["proof"])
            run.check("proof: every tensor of the rebuilt shard is the same, bit for bit", _differ(rebuilt, never) == 0)
            run.check("proof: the version before the delete is not, so the comparison can tell",
                      _differ(rebuilt, old) > 0)
        finally:
            twin.close()


def _tensors(path: Path) -> dict[str, tuple[str, bytes]]:
    """Each tensor's type and shape, and its bytes as the shard file holds them."""
    raw = path.read_bytes()
    start = 8 + int.from_bytes(raw[:8], "little")  # safetensors: the header's length, the header, the data
    header = json.loads(raw[8:start])
    header.pop("__metadata__", None)
    return {name: (f"{t['dtype']} {t['shape']}", raw[start + t["data_offsets"][0] : start + t["data_offsets"][1]])
            for name, t in header.items()}


def _differ(a: dict[str, tuple[str, bytes]], b: dict[str, tuple[str, bytes]]) -> int:
    return sum(a.get(name) != b.get(name) for name in a.keys() | b.keys())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--trainer", choices=("fake", "real"), default="fake")
    p.add_argument("--model", default="qwen3-1.7b")
    p.add_argument("--embedder", choices=("bge-small",), help="the API server's --embedder")
    p.add_argument("--tofu", type=Path, help="TOFU folder (default: the pinned download)")
    p.add_argument("--num-shards", type=int, default=8)
    p.add_argument("--subjects", type=int, default=1, help="subjects in the shard that is written to")
    p.add_argument("--per-subject", type=int, default=20, help="facts of each subject")
    p.add_argument("--fake-seconds", type=float, default=2.0,
                   help=f"how long a fake job trains, at least {MIN_FAKE_SECONDS}")
    p.add_argument("--lease-s", type=float, default=60.0)
    p.add_argument("--ask-limit", type=int, help="facts of each shard to ask about after the load (default: all)")
    p.add_argument("--min-shard-accuracy", type=float, default=1.0)
    p.add_argument("--min-fallback-accuracy", type=float, default=1.0)
    p.add_argument("--longest-s", type=float, default=10.0, help="the longest time without an answer to either client")
    p.add_argument("--timeout-s", type=float, default=900.0, help="for each wait")
    p.add_argument("--work", type=Path, help="empty folder for the ledgers, shards and logs (default: a temp one)")
    p.add_argument("--out", type=Path, default=REPO / "runs" / "live_check")
    args = p.parse_args()
    if args.trainer == "fake" and args.fake_seconds < MIN_FAKE_SECONDS:
        p.error(f"--fake-seconds must be at least {MIN_FAKE_SECONDS}, or a rebuild is live before the clients "
                "have asked about its shard")
    if args.work is not None and args.work.exists() and any(args.work.iterdir()):
        p.error(f"{args.work} is not empty")
    # SIGTERM unwinds like Ctrl-C, so the server and the workers this started are stopped too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    dataset = load_tofu(args.tofu)
    shard_facts, control = pick_facts(
        dataset, num_shards=args.num_shards, subjects=args.subjects, per_subject=args.per_subject
    )
    work = args.work or Path(tempfile.mkdtemp(prefix="live-check-"))
    work.mkdir(parents=True, exist_ok=True)
    run = Run(work, args.model, args.trainer, dataset, args.num_shards, args.fake_seconds, args.lease_s,
              dataset.answer_tokens, ("--embedder", args.embedder) if args.embedder else ())
    check = LiveCheck(run, shard_facts, control, args)
    try:
        check.go()
    finally:
        run.close()
    ok = all(run.checks.values())
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.trainer}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({
        "ok": ok, "trainer": args.trainer, "model": args.model, "work": str(work), "t0": run.t0,
        "checks": run.checks, "timeline": run.timeline, **check.report,
    }, indent=1, ensure_ascii=False))
    passed = f"{sum(run.checks.values())} of {len(run.checks)} checks passed"
    print(f"{'PASS' if ok else 'FAIL'}: {passed}, wrote {out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
