"""The systems the bench measures: WeightDB and its four baselines, behind one interface.

A System applies writes to its own ledger, answers asks, and does its background work (a
retrain, a swap) one step at a time when asked. The driver (weightdb.bench.driver) runs
every system the same way and grades every answer against the system's ledger.

    WeightDB       the read path, weightdb.api.read.answer, with the trainer and the swap
                   watcher stepping as writes come in
    LedgerOracle   the live object for the question's true subject and relation, no model:
                   the upper bound
    LedgerRouted   the router finds the subject; its live facts go in the prompt and the
                   base model answers. The read path's fallback, used for every question
    RAG            the top k live facts by embedding (weightdb.index) in the prompt
    OneLoRA        one adapter over every fact, retrained after writes
    LongContext    every live fact in the prompt, while it fits a token budget
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from weightdb.api.read import answer
from weightdb.bench.workloads import Ask, Delete, Write, apply
from weightdb.index import FactIndex
from weightdb.ledger import Ledger
from weightdb.prompts import student_messages, teacher_messages
from weightdb.router import TopicCheck, route
from weightdb.serve import Generator, ShardRef
from weightdb.serve.fake import UNKNOWN, swap_in_ready
from weightdb.shards import shard_for
from weightdb.train import TrainShard
from weightdb.train.runner import run_once
from weightdb.types import Fact, JobState


class Source(StrEnum):
    """What answered. The first three are weightdb.types.AnswerSource's."""

    SHARD = "shard"
    FALLBACK = "fallback"
    BASE = "base"
    """Base model alone, with nothing in the prompt."""
    LEDGER = "ledger"
    """The ledger's live object, no model."""
    PROMPT = "prompt"
    """Base model with facts in the prompt: the routed subject's, retrieved ones, or all."""
    LORA = "lora"
    """Base model plus the one big adapter."""
    OVER_BUDGET = "over_budget"
    """The facts did not fit the token budget, so nothing was asked."""


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    source: Source
    asked_at: float
    """Ledger time when the question arrived. The grader checks against facts live then."""
    version: int | None = None
    """The shard or adapter version that answered, if one did."""
    detail: str = ""
    """What a reader needs to explain the answer: the routed subject, the retrieved ids,
    the prompt's size."""
    cut: bool = False
    """Whether the answer stopped at the limit of new tokens (see serve.Generation)."""


class System(Protocol):
    name: str
    ledger: Ledger
    """Its source of truth, and the clock and history the grader reads."""

    def write(self, op: Write) -> Fact:
        """Apply an insert, update or delete. Returns the row the ledger created or ended."""
        ...

    def ask(self, op: Ask) -> Reply: ...

    def pending(self) -> int:
        """Work still owed for earlier writes: retrains waiting or running, versions waiting
        to be swapped in. 0 means every write is reflected in what answers."""
        ...

    def visible_at(self, subject: str, written_at: float) -> float | None:
        """The ledger time from which answers are as new as a write about `subject` that took
        effect at `written_at`. None if they are not yet."""
        ...

    def step(self) -> bool:
        """Do one unit of that work. False if there was none to do."""
        ...


Messages = Sequence[Mapping[str, str]]


class _NoBackgroundWork:
    """Writes take effect at once."""

    def pending(self) -> int:
        return 0

    def visible_at(self, subject: str, written_at: float) -> float | None:
        return written_at

    def step(self) -> bool:
        return False


class _Retrains:
    """Trains the ledger's queued jobs with `train` and swaps the results in with `swap`, one
    job per step. The ledger merges writes into a waiting job, so a retrain covers every
    write made before it starts."""

    def __init__(
        self,
        ledger: Ledger,
        generator: Generator,
        *,
        train: TrainShard,
        root: Path,
        swap: Callable[[Ledger], Sequence[object]],
        max_new_tokens: int,
        name: str,
    ) -> None:
        self.name = name
        self.ledger = ledger
        self._generator = generator
        self._train = train
        self._root = root
        self._swap = swap
        self._worker_id = f"bench-{name}"
        self._max_new_tokens = max_new_tokens

    def write(self, op: Write) -> Fact:
        return apply(self.ledger, op)

    def pending(self) -> int:
        waiting = sum(len(self.ledger.jobs(state=s)) for s in (JobState.PENDING, JobState.RUNNING))
        ready = sum(
            s.ready_version is not None for m in self.ledger.active_models for s in self.ledger.shard_states(m)
        )
        return waiting + ready

    def visible_at(self, subject: str, written_at: float) -> float | None:
        """When the first version trained after the write went live. A retrain that had already
        started did not see it."""
        versions = self.ledger.versions(self.ledger.active_models[0], shard_for(subject, self.ledger.num_shards))
        live = (v.live_at for v in versions if v.snapshot_at >= written_at)
        return min((t for t in live if t is not None), default=None)

    def step(self) -> bool:
        # A lease lets another worker take over a dead one's job. This ledger has one worker, in
        # this process, so its lease never runs out. If it did, because a step stalled or the bench
        # was suspended, the job would be dropped and the old version would go on answering.
        result = run_once(self.ledger, self._worker_id, train=self._train, root=self._root, lease_s=math.inf)
        swapped = bool(self._swap(self.ledger))
        return result is not None or swapped


class WeightDB(_Retrains):
    """oracle: route each question by its true subject instead of the router.
    topic_check: the router's (see api.read.answer). Unused with oracle."""

    def __init__(
        self,
        ledger: Ledger,
        generator: Generator,
        *,
        train: TrainShard,
        root: Path,
        swap: Callable[[Ledger], Sequence[object]] = swap_in_ready,
        oracle: bool = False,
        topic_check: TopicCheck | None = None,
        max_new_tokens: int = 64,
        name: str = "weightdb",
    ) -> None:
        super().__init__(
            ledger, generator, train=train, root=root, swap=swap, max_new_tokens=max_new_tokens, name=name
        )
        self._oracle = oracle
        self._topic_check = topic_check

    def ask(self, op: Ask) -> Reply:
        a = answer(
            op.question,
            ledger=self.ledger,
            generator=self._generator,
            subject=op.subject if self._oracle else None,
            max_new_tokens=self._max_new_tokens,
            topic_check=self._topic_check,
        )
        return Reply(a.text, Source(a.source.value), a.asked_at, a.version, f"subject={a.subject}", a.cut)


class OneLoRA(_Retrains):
    """One adapter over every fact: WeightDB's trainer on a ledger with a single shard.

    Retrain policy, batched: after a write, the next retrain starts as soon as the one
    running ends, and trains on every fact live when it starts, from the version the ledger
    picks for a warm job. Writes made while it runs wait for the one after. A delete makes the
    next retrain cold, from a fresh adapter. Until a retrain is swapped in, the old adapter keeps
    answering, so its answers after a write are stale, and after a delete can leak.
    """

    def __init__(
        self,
        ledger: Ledger,
        generator: Generator,
        *,
        train: TrainShard,
        root: Path,
        swap: Callable[[Ledger], Sequence[object]] = swap_in_ready,
        max_new_tokens: int = 64,
        name: str = "one-lora",
    ) -> None:
        if ledger.num_shards != 1:
            raise ValueError(f"one big LoRA needs a ledger with one shard, not {ledger.num_shards}")
        super().__init__(
            ledger, generator, train=train, root=root, swap=swap, max_new_tokens=max_new_tokens, name=name
        )

    def ask(self, op: Ask) -> Reply:
        asked_at = self.ledger.now()
        model = self.ledger.active_models[0]
        version = self.ledger.shard_state(model, 0).live_version
        shard = None if version is None else ShardRef(model, 0, version)
        gen = self._generator.generate(
            student_messages(op.question), base_model=model, shard=shard, max_new_tokens=self._max_new_tokens
        )
        return Reply(gen.text, Source.BASE if shard is None else Source.LORA, asked_at, version, cut=gen.cut)


class LedgerOracle(_NoBackgroundWork):
    def __init__(self, ledger: Ledger, *, name: str = "ledger-oracle") -> None:
        self.name = name
        self.ledger = ledger

    def write(self, op: Write) -> Fact:
        return apply(self.ledger, op)

    def ask(self, op: Ask) -> Reply:
        asked_at = self.ledger.now()
        live = self.ledger.facts_as_of(asked_at, subject=op.subject, relation=op.relation)
        return Reply(live[0].object if live else UNKNOWN, Source.LEDGER, asked_at)


class _AsksBaseModel(_NoBackgroundWork):
    """Writes go to the ledger alone; questions go to the base model, with or without facts."""

    def __init__(self, ledger: Ledger, generator: Generator, *, max_new_tokens: int, name: str) -> None:
        self.name = name
        self.ledger = ledger
        self._generator = generator
        self._max_new_tokens = max_new_tokens

    def write(self, op: Write) -> Fact:
        return apply(self.ledger, op)

    def _generate(self, messages: Messages, source: Source, asked_at: float, detail: str) -> Reply:
        model = self.ledger.active_models[0]
        gen = self._generator.generate(messages, base_model=model, max_new_tokens=self._max_new_tokens)
        return Reply(gen.text, source, asked_at, detail=detail, cut=gen.cut)


class LedgerRouted(_AsksBaseModel):
    """A question that names no known subject goes to the base model alone. So does one that
    topic_check, the router's, finds to ask for nothing its subject's live facts cover."""

    def __init__(
        self,
        ledger: Ledger,
        generator: Generator,
        *,
        topic_check: TopicCheck | None = None,
        max_new_tokens: int = 64,
        name: str = "ledger-routed",
    ) -> None:
        super().__init__(ledger, generator, max_new_tokens=max_new_tokens, name=name)
        self._topic_check = topic_check

    def ask(self, op: Ask) -> Reply:
        asked_at = self.ledger.now()
        routed = route(op.question, self.ledger, as_of=asked_at, topic_check=self._topic_check)
        if routed is None:
            return self._generate(student_messages(op.question), Source.BASE, asked_at, "subject=None")
        facts = self.ledger.facts_as_of(asked_at, subject=routed.subject)
        detail = f"subject={routed.subject} facts={len(facts)}"
        return self._generate(teacher_messages(op.question, facts), Source.PROMPT, asked_at, detail)


class RAG(_AsksBaseModel):
    """`index` holds exactly the live facts: each write updates it with the ledger."""

    def __init__(
        self,
        ledger: Ledger,
        generator: Generator,
        index: FactIndex,
        *,
        k: int = 4,
        max_new_tokens: int = 64,
        name: str = "rag",
    ) -> None:
        super().__init__(ledger, generator, max_new_tokens=max_new_tokens, name=name)
        self.index = index
        self._k = k

    def write(self, op: Write) -> Fact:
        before = self.ledger.facts_as_of(subject=op.subject, relation=op.relation)
        row = apply(self.ledger, op)
        self.index.remove(f.id for f in before)
        if not isinstance(op, Delete):
            self.index.add([row])
        return row

    def ask(self, op: Ask) -> Reply:
        asked_at = self.ledger.now()
        ids = self.index.search(op.question, self._k)
        facts = [f for f in map(self.ledger.get_fact, ids) if f is not None]
        detail = "retrieved=" + ",".join(map(str, ids))
        return self._generate(teacher_messages(op.question, facts), Source.PROMPT, asked_at, detail)


class LongContext(_AsksBaseModel):
    """Every live fact in the prompt, by id, when the prompt fits `budget` tokens as
    `count_tokens` counts them. A prompt over budget is never cut down: the reply is
    UNKNOWN, with source OVER_BUDGET and the prompt's size."""

    def __init__(
        self,
        ledger: Ledger,
        generator: Generator,
        *,
        budget: int,
        count_tokens: Callable[[Messages], int],
        max_new_tokens: int = 64,
        name: str = "long-context",
    ) -> None:
        super().__init__(ledger, generator, max_new_tokens=max_new_tokens, name=name)
        self._budget = budget
        self._count = count_tokens

    def ask(self, op: Ask) -> Reply:
        asked_at = self.ledger.now()
        facts = self.ledger.facts_as_of(asked_at)
        messages = teacher_messages(op.question, facts)
        tokens = self._count(messages)
        detail = f"facts={len(facts)} tokens={tokens}"
        if tokens > self._budget:
            return Reply(UNKNOWN, Source.OVER_BUDGET, asked_at, detail=detail)
        return self._generate(messages, Source.PROMPT, asked_at, detail)


def count_words(messages: Messages) -> int:
    """A stand-in for a tokenizer: words, split on whitespace, in every message."""
    return sum(len(m["content"].split()) for m in messages)
