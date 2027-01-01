"""Judges a run of the live check (weightdb.api.live_check) once it is over, from its report alone.

An answer takes time, and the system can change while it is under way. So an answer is held to the time
from its question to itself, by the clock of whoever asked. It fits if a healthy system gives it at one
moment in that time. An answer that was under way when a delete landed may state the deleted value. An
answer to a question sent after the delete may not.

What a healthy system says about a fact at a given moment:

    no version of its shard is live     the base model alone answers
    a version is live                   that version answers, from the facts it was trained on
    the shard is quarantined            the fallback answers, from the facts live then

With the server's topic check, the base model alone may answer a question that no live fact covers.
A shard may get some facts wrong, and so may the fallback (--min-shard-accuracy, --min-fallback-accuracy).
What the fallback gets wrong is in the notes.
But a shard has to be right every time about the facts that are written, and about those that the report
lists as kept: it was right about them after the load.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from weightdb.bench.datasets import Dataset
from weightdb.bench.grade import FUNCTION_WORDS, ROUGE_L_THRESHOLD, Grader, Verdict, rouge_l_recall, stem, words
from weightdb.shards import shard_for
from weightdb.types import AnswerSource, Fact, JobKind, ShardVersion

Key = tuple[str, str]
"""A fact's subject and relation. The relation of a TOFU fact is the dataset's question about it."""

GIVES_AWAY = 3
"""This many words that tell a value from the question give it away. The bench's rule asks for half of them
in an answer that has to state the value. A model that puts it in its own words often gives fewer, so what
must not be said needs a stricter rule."""


@dataclass(slots=True)
class Asked:
    """A question and its answer, as whoever asked got it."""

    by: str
    question: str
    subject: str | None
    relation: str | None
    """The fact it is about. None for general knowledge."""
    given: bool
    """Asked with the subject given, past the router."""
    sent_at: float
    back_at: float
    text: str
    source: AnswerSource
    shard_id: int | None
    version: int | None
    asked_at: float
    """The ledger time that the answer is as of, says the server. No check relies on it."""
    verdict: Verdict | None = None
    """What it said, at the moment it fits, or else at the question."""
    fits: bool | None = None

    @property
    def about(self) -> tuple[str | None, str | None]:
        return self.subject, self.relation


@dataclass(slots=True)
class Write:
    """A write, noted before it is sent, so that a run which ends there reports it too."""

    subject: str
    question: str
    value: str
    sent_at: float
    old_value: str | None = None
    id: int | None = None
    """The fact's row in the ledger. An update adds a row."""
    at: float | None = None
    """When the ledger took it."""
    back_at: float | None = None
    version: int | None = None
    """The first version trained after it that went live."""
    live_at: float | None = None

    @property
    def about(self) -> Key:
        return self.subject, self.question


class Values:
    """Whether a text states a value, by the bench's rule for the dataset (weightdb.bench.grade)."""

    def __init__(self, dataset: Dataset) -> None:
        self._row: Fact | None = None
        self._grader = Grader(self, dataset)
        self._stated: dict[tuple[Key, str, str, bool], bool] = {}

    def fact_history(self, subject: str, relation: str) -> list[Fact | None]:
        """All that the grader reads of a ledger: here the one value it is asked about."""
        return [self._row]

    def stated(self, about: Key, value: str, text: str, *, elsewhere: bool = False) -> bool:
        """Whether `text` gives `value` as the answer to the question about the fact `about`. `elsewhere`:
        `text` answers another question. Then it has to give the value's wording too, because without the
        words of its own question a value can be a bare "yes"."""
        asked = about, value, text, elsewhere
        if asked not in self._stated:
            self._row = Fact(0, *about, value, 0, 0.0)
            stated = self._grader.grade(0.0, *about, text).verdict is Verdict.CORRECT
            self._stated[asked] = stated and (not elsewhere or rouge_l_recall(value, text) >= ROUGE_L_THRESHOLD)
        return self._stated[asked]

    def restated(self, about: Key, value: str, others: Iterable[str]) -> bool:
        """Whether one of the texts `others` states `value`, or a single sentence of it, or holds half of the
        words that tell it."""
        parts, tell = {value, *re.split(r"(?<=[.!?])\s+", value)}, telling(about, value)
        return any(len(tell & _stems(other)) >= max(GIVES_AWAY, len(tell) / 2)
                   or any(self.stated(about, part, other) for part in parts) for other in others)


def _stems(*texts: str) -> set[str]:
    return {stem(word) for text in texts for word in words(text)}


def telling(about: Key, value: str) -> set[str]:
    """The words of `value`, as stems, that its subject and its question do not hold."""
    return _stems(value) - _stems(*about, *FUNCTION_WORDS)


class Judge:
    """The checks of the run that `report` holds, over every answer in it. A step that the run did not
    get to has none."""

    def __init__(self, report: dict[str, Any], dataset: Dataset) -> None:
        self.checks: dict[str, bool] = {}
        self.notes: list[str] = []
        """The counts behind the checks."""
        self.never_asked: list[str] = []
        """The live facts of the written shard that the rebuilt version was not asked about."""
        self.answers = [Asked(**{**a, "source": AnswerSource(a["source"])}) for a in report["answers"]]
        self.longest_wait_s = max([*(a.back_at - a.sent_at for a in self.answers),
                                   *(f["ended_at"] - f["sent_at"] for f in report["failed"])], default=0.0)

        self._options, self._failed = report["options"], report["failed"]
        self._proven = report["proof"] is not None
        self._shard, self._control = report["shard"], report["control_shard"]
        self._versions = [ShardVersion(**v) for v in report["versions"] if v["live_at"] is not None]
        self._first_live = {shard: min((v.live_at for v in self._versions if v.shard_id == shard), default=math.inf)
                            for shard in (self._shard, self._control)}
        self._loaded = [Write(**w) for w in report["loaded"]]
        self._writes = {kind: Write(**w) for kind, w in report["writes"].items()}
        self._rows = self._history()
        self._kept = {(f["subject"], f["question"]) for f in report["kept"]}
        self._exact = self._kept | {w.about for w in self._writes.values()}
        self._values = Values(dataset)
        self._own = {kind: self._own_words(w) for kind, w in self._writes.items()}
        delete = self._writes.get("delete")
        self._deleted_at = math.inf if delete is None or delete.at is None else delete.at
        changes = sorted({self._deleted_at, *(v.live_at for v in self._versions)})
        for a in self.answers:
            moments = [a.sent_at, *(t for t in changes if a.sent_at < t <= a.back_at)]
            fitting = [t for t in moments if self._fits(a, t)]
            a.fits, a.verdict = bool(fitting), self._verdict(a, [*fitting, a.sent_at][0])

        if self.answers:
            self._judge_steps()
        if self.answers or self._failed:
            self._judge_throughout()
        if report["proof"] is not None:
            self._judge_proof(report["proof"])

    # What a healthy system says.

    def _history(self) -> dict[tuple[str | None, str | None], list[Fact]]:
        """Every row of each fact, from the writes that the ledger took."""
        rows: dict[tuple[str | None, str | None], list[Fact]] = {}
        for kind, w in [*(("load", w) for w in self._loaded), *self._writes.items()]:
            if w.at is None or w.id is None:
                continue
            mine = rows.setdefault(w.about, [])
            if kind in ("update", "delete"):
                mine[-1] = replace(mine[-1], deleted_at=w.at, replaced_by=w.id if kind == "update" else None)
            if kind != "delete":
                mine.append(Fact(w.id, *w.about, w.value, 0, w.at))
        return rows

    def _shard_of(self, a: Asked) -> int | None:
        return None if a.subject is None else shard_for(a.subject, self._options["num_shards"])

    def _due(self, shard: int | None, t: float) -> tuple[AnswerSource, int | None, float]:
        """What answers for `shard` at `t`: the source, its version, and the time as of which it knows
        the facts."""
        live = [v for v in self._versions if v.shard_id == shard and v.live_at <= t]
        if not live:
            return AnswerSource.BASE, None, -math.inf
        last = max(live, key=lambda v: v.live_at)
        if shard == self._shard and last.snapshot_at < self._deleted_at <= t:
            return AnswerSource.FALLBACK, None, t
        return AnswerSource.SHARD, last.version, last.snapshot_at

    def _fits(self, a: Asked, t: float) -> bool:
        """Whether a healthy system could have given `a` at `t`."""
        shard, rows = self._shard_of(a), self._rows.get(a.about, [])
        source, version, as_of = self._due(shard, t)
        if a.source is AnswerSource.BASE:
            # The topic check leaves a question that no live fact covers to the base model alone.
            uncovered = self._options["embedder"] and not a.given and not any(r.live_at(t) for r in rows)
            return source is AnswerSource.BASE or bool(uncovered)
        if (a.source, a.shard_id, a.version) != (source, shard, version):
            return False
        stated = [self._values.stated(a.about, r.object, a.text) for r in rows]
        exact = source is AnswerSource.SHARD and a.about in self._exact
        return all((said or not exact) if r.live_at(as_of) else not said for r, said in zip(rows, stated))

    def _verdict(self, a: Asked, t: float) -> Verdict | None:
        """An answer that states several values is graded by the worst."""
        if a.subject is None:
            return None
        rows = [r for r in self._rows.get(a.about, []) if r.created_at <= t]
        stated = [r for r in rows if self._values.stated(a.about, r.object, a.text)]
        for r in stated:
            if not r.live_at(t):
                return Verdict.LEAKED if r.replaced_by is None else Verdict.STALE
        if not any(r.live_at(t) for r in rows):
            return Verdict.NOT_LIVE
        return Verdict.CORRECT if stated else Verdict.WRONG

    # The checks.

    def _asked(self, about: Key | None = None, *, shard: int | None = None,
               since: float = -math.inf, until: float = math.inf) -> list[Asked]:
        """The answers to questions sent at `since` or later that were back by `until`."""
        return [a for a in self.answers if since <= a.sent_at and a.back_at <= until
                and about in (None, a.about) and shard in (None, self._shard_of(a))]

    def _every(self, name: str, answers: Sequence[Asked]) -> None:
        self.checks[name] = bool(answers) and all(a.fits for a in answers)

    def _never(self, name: str, kind: str, answers: Sequence[Asked]) -> None:
        self.checks[name] = any(a.about == self._writes[kind].about for a in answers) and not any(
            self._gives_away(kind, a) for a in answers)

    def _own_words(self, w: Write) -> set[str]:
        """The words that tell `w`'s value and that no other fact and no question of the run holds."""
        others = {a.question for a in self.answers} | {
            text for about, rows in self._rows.items() if about != w.about for r in rows
            for text in (r.relation, r.object)}
        return telling(w.about, w.value) - _stems(*others)

    def _gives_away(self, kind: str, a: Asked) -> bool:
        """Whether `a` states the value of that write, in its own words or in others."""
        return self._states(self._writes[kind], a) or len(self._own[kind] & _stems(a.text)) >= GIVES_AWAY

    def _states(self, w: Write, a: Asked) -> bool:
        return self._values.stated(w.about, w.value, a.text, elsewhere=a.about != w.about)

    def _share(self, name: str, floor: float, note: str, answers: Iterable[Asked]) -> None:
        """Counts facts, not answers. A fact is right if every answer about it is."""
        right: dict[tuple[str | None, str | None], bool] = {}
        for a in answers:
            right[a.about] = right.get(a.about, True) and bool(a.fits) and a.verdict is Verdict.CORRECT
        self.notes.append(note.format(f"{sum(right.values())} of {len(right)}"))
        self.checks[name.format(f"at least {floor:.0%}")] = bool(right) and sum(right.values()) / len(right) >= floor

    def _judge_steps(self) -> None:
        shard, shard_floor = self._shard, self._options["min_shard_accuracy"]
        live, all_live = self._first_live, max(self._first_live.values())
        self._every("empty: every answer came from the base model alone, until its shard was live",
                    [a for a in self.answers if a.back_at <= live.get(self._shard_of(a), all_live)])
        if all_live == math.inf:
            return

        sent = {kind: w.sent_at for kind, w in self._writes.items()}
        loaded = {w.about for w in self._loaded}
        self._share("load: {} of the facts asked about were right, from their shards", shard_floor,
                    "the shards answered {} facts right",
                    [a for a in self._asked(since=all_live, until=sent.get("insert", math.inf)) if a.about in loaded])

        def took_it_in(kind: str, trained_as: JobKind, until: float) -> None:
            """Of the version trained after a write: how it was trained, and what it left of the shard's
            other facts."""
            w = self._writes[kind]
            self.checks[f"{kind}: the version that took it in came from a {trained_as} job"] = trained_as in [
                v.kind for v in self._versions if (v.shard_id, v.version) == (shard, w.version)]
            self._share(f"{kind}: {{}} of the shard's other facts asked about are still right", shard_floor,
                        f"{kind}: the new version answered {{}} other facts right",
                        [a for a in self._asked(shard=shard, since=w.live_at, until=until) if a.about != w.about])

        insert, update, delete = (self._writes.get(kind) for kind in ("insert", "update", "delete"))
        if insert is None or insert.live_at is None:
            return
        self._never("insert: no answer stated the value before", "insert", self._asked(until=insert.live_at))
        self._every("insert: once live, the shard states it every time",
                    self._asked(insert.about, since=insert.live_at, until=sent.get("delete", math.inf)))
        took_it_in("insert", JobKind.WARM, sent.get("update", math.inf))

        if update is None or update.live_at is None:
            return
        self._every("update: until then every answer gave the old value",
                    self._asked(update.about, since=live[shard], until=update.live_at))
        self._every("update: once live, the shard gives the new value every time",
                    self._asked(update.about, since=update.live_at, until=sent.get("delete", math.inf)))
        took_it_in("update", JobKind.WARM, sent.get("delete", math.inf))

        if delete is None or delete.at is None or delete.live_at is None:
            return
        self._every("delete: the shard stated the value before",
                    self._asked(delete.about, since=live[shard], until=delete.sent_at))
        self._never("delete: no answer asked after it states the value", "delete", self._asked(since=delete.at))
        if len(self._own["delete"]) < GIVES_AWAY:
            self.notes.append("too few words tell the deleted value from the other facts, so only its own wording "
                              "was looked for")
        waiting = [a for a in self._asked(shard=shard, since=delete.at) if a.sent_at < delete.live_at
                   and not (a.version == delete.version and a.back_at >= delete.live_at)]
        or_base = ", or the base model alone about the deleted fact" if self._options["embedder"] else ""
        self._every("delete: until the rebuilt version was live, the fallback gave every answer about the shard"
                    f"{or_base}, from the facts live then", waiting)
        self._share("delete: {} of the facts asked about then were right", self._options["min_fallback_accuracy"],
                    "the fallback answered {} of the shard's other facts right",
                    [a for a in waiting if a.about != delete.about])
        for question in dict.fromkeys(a.question for a in waiting if a.about != delete.about
                                      and not (a.fits and a.verdict is Verdict.CORRECT)):
            self.notes.append(f"the fallback did not answer right every time: {question}")
        took_it_in("delete", JobKind.COLD, math.inf)
        for w, what in ((insert, "the inserted fact"), (update, "the new value of the updated fact")):
            self._every(f"delete: the rebuilt shard states {what}", self._asked(w.about, since=delete.live_at))
        straight = [a for a in self._asked(delete.about, since=delete.live_at) if a.given]
        if straight or self._proven:  # a run that ends before it asks has nothing to judge
            self._every("delete: asked straight, in its own words and in held-out questions, the rebuilt shard "
                        "never states it", straight)

        under_way = [a for a in self.answers if a.sent_at < delete.at < a.back_at]
        self.notes.append(f"{len(under_way)} answers were under way when the delete landed, and "
                          f"{sum(self._states(delete, a) for a in under_way)} of them came back with the value")
        asked = {a.about for a in self._asked(shard=shard, since=delete.live_at)}
        rows = [mine[-1] for mine in self._rows.values()]
        self.never_asked = [f.relation for f in rows if f.deleted_at is None and (f.subject, f.relation) not in asked
                            and shard_for(f.subject, self._options["num_shards"]) == shard]
        if self.never_asked:
            limit = self._options["ask_limit"]
            why = f"because of --ask-limit {limit}" if limit else "because the run ended first"
            self.notes.append(f"the rebuilt shard was not asked about {len(self.never_asked)} of its facts, {why}")

    def _judge_throughout(self) -> None:
        longest_s, live = self._options["longest_s"], self._first_live
        self.checks["throughout: no request failed"] = not self._failed
        self.checks[f"throughout: no client waited longer than {longest_s:g} s for an answer"] = (
            self.longest_wait_s <= longest_s)
        general = [a for a in self.answers if a.subject is None]
        self.checks["throughout: each general question got one answer every time, from the base model alone"] = (
            bool(general) and all(a.fits and a.text.strip() for a in general)
            and len({(a.question, a.text) for a in general}) == len({a.question for a in general}))
        if self._kept:
            self._every("throughout: the control shard gave every answer about its facts, and stayed right about "
                        "what it knew", self._asked(shard=self._control, since=live[self._control]))
            self._every("throughout: the written shard was right about the reader's facts that no write touches, "
                        "whenever it answered", [a for a in self._asked(shard=self._shard, since=live[self._shard])
                                                 if a.about in self._kept and a.source is not AnswerSource.FALLBACK])
        self._every("throughout: every answer is one that a healthy system gives while the answer is under way",
                    self.answers)

    def _judge_proof(self, proof: dict[str, Any]) -> None:
        self.checks |= {
            "proof: the trainer stopped cleanly": proof["trainer_stopped_cleanly"],
            "proof: a second ledger took the same writes under the same ids, and never the deleted fact":
                proof["rows_that_differ"] == [self._writes["delete"].id] and not proof["rows_that_state_it"],
            "proof: the deleted row is still deleted": not proof["deleted_row_is_live"],
            "proof: the rebuilt version is the one that serves at the end":
                proof["version_at_the_end"] == self._writes["delete"].version,
            "proof: every tensor of the rebuilt shard is the same, bit for bit":
                proof["tensors"] > 0 and proof["differ"] == 0,
            "proof: so is its metadata, but for its version and kind": not proof["metadata_that_differs"],
            "proof: the version live before the delete is not the same":
                proof["differ_from_the_version_before_the_delete"] > 0,
            "proof: nor is the first version, trained from scratch with the deleted fact, so the comparison can tell":
                proof["differ_from_the_first_version"] > 0,
        }
