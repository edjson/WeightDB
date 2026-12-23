"""YCSB-style workloads over a dataset's facts.

A workload is a seeded, deterministic list of operations: the facts to load first, then
asks, updates and inserts in the mix its spec gives (WORKLOADS, after YCSB's core
workloads):

    A   50% asks, 50% updates   scrambled Zipfian
    B   95% asks,  5% updates   scrambled Zipfian
    C  100% asks                scrambled Zipfian
    D   95% asks,  5% inserts   latest

Each ask or update picks a fact by rank: rank r has weight 1 / (r + 1)^0.99, YCSB's Zipfian
constant. Scrambled Zipfian maps ranks to facts through a seeded shuffle, so the hot facts
are spread over subjects and shards rather than being the first ones loaded. Latest ranks
facts by when they were loaded or inserted, the newest first.

An ask carries a held-out question from build_examples(split="eval") and the fact's true
subject and relation. An update sets a new object: one the dataset offers for the fact
(BenchFact.new_objects) or, without those, another fact's object for the same relation. A
fact with neither is never updated: an update that picks it draws again, so updates keep the
same skew over the facts that can take one. Deletes are an operation for the forget
experiments; A to D have none.

Numbers come only from random.Random.random(), whose sequence for a seed Python keeps the
same across versions, so a seed gives the same workload everywhere.
"""

from __future__ import annotations

import bisect
import random
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from weightdb.bench.data import BuildExamples
from weightdb.bench.datasets import BenchFact
from weightdb.ledger import FactNotFound, Ledger
from weightdb.shards import normalize_subject
from weightdb.types import Fact

ZIPFIAN_CONSTANT = 0.99


@dataclass(frozen=True, slots=True)
class Ask:
    subject: str
    relation: str
    question: str


@dataclass(frozen=True, slots=True)
class Insert:
    subject: str
    relation: str
    object: str


@dataclass(frozen=True, slots=True)
class Update:
    subject: str
    relation: str
    object: str
    """The new object."""


@dataclass(frozen=True, slots=True)
class Delete:
    subject: str
    relation: str


Op = Ask | Insert | Update | Delete
Write = Insert | Update | Delete


class Access(StrEnum):
    ZIPFIAN = "zipfian"
    """Scrambled Zipfian over the loaded facts."""
    LATEST = "latest"
    """Zipfian over recency: the newest fact is the hottest."""


@dataclass(frozen=True, slots=True)
class WorkloadSpec:
    name: str
    ask: float
    update: float
    insert: float
    access: Access

    def __post_init__(self) -> None:
        shares = (self.ask, self.update, self.insert)
        if min(shares) < 0 or abs(sum(shares) - 1) > 1e-9:
            raise ValueError(f"workload {self.name}: shares must be at least 0 and add up to 1")
        if self.insert and self.access is Access.ZIPFIAN:
            raise ValueError(f"workload {self.name}: scrambled Zipfian picks among loaded facts only")


WORKLOADS = {
    spec.name: spec
    for spec in (
        WorkloadSpec("A", ask=0.50, update=0.50, insert=0.0, access=Access.ZIPFIAN),
        WorkloadSpec("B", ask=0.95, update=0.05, insert=0.0, access=Access.ZIPFIAN),
        WorkloadSpec("C", ask=1.00, update=0.0, insert=0.0, access=Access.ZIPFIAN),
        WorkloadSpec("D", ask=0.95, update=0.0, insert=0.05, access=Access.LATEST),
    )
}


@dataclass(frozen=True, slots=True)
class Workload:
    spec: WorkloadSpec
    seed: int
    load: tuple[Insert, ...]
    """Inserted, in order, before the first operation."""
    ops: tuple[Op, ...]


def make_workload(
    spec: WorkloadSpec,
    facts: Sequence[BenchFact],
    *,
    num_ops: int,
    questions: BuildExamples,
    seed: int = 0,
    per_fact: int = 1,
    inserts: Sequence[BenchFact] = (),
) -> Workload:
    """A workload that loads `facts`, then runs `num_ops` operations. Inserts take the
    facts of `inserts` in order. Asks about a fact cycle through its `per_fact` questions.

    ValueError if two facts share a subject and relation, if the workload updates but no
    loaded fact has another value to take, or if the inserts run out.
    """
    everything = (*facts, *inserts)
    keys = [(normalize_subject(f.subject), normalize_subject(f.relation)) for f in everything]
    if len(set(keys)) != len(keys):
        raise ValueError("two facts share a subject and relation, and the ledger refuses that")
    if not facts:
        raise ValueError("a workload needs facts to load")
    values = _update_values(everything) if spec.update else []
    if spec.update and all(len(pool) < 2 for pool, _ in values[: len(facts)]):
        raise ValueError(f"workload {spec.name} updates, but no loaded fact has another value to take")
    asks = _questions(everything, questions, per_fact, seed)

    rng = random.Random(seed)
    zipf = _Zipf(ZIPFIAN_CONSTANT)
    scramble = shuffled(len(facts), rng) if spec.access is Access.ZIPFIAN else []
    current = [start for _, start in values]
    asked = [0] * len(everything)
    live = len(facts)  # everything[:live] is loaded or inserted, oldest first

    def pick() -> int:
        rank = zipf.rank(live, rng.random())
        return live - 1 - rank if spec.access is Access.LATEST else scramble[rank]

    ops: list[Op] = []
    for _ in range(num_ops):
        u = rng.random()
        if u >= spec.ask + spec.update:
            if live == len(everything):
                raise ValueError(f"workload {spec.name} ran out of facts to insert")
            f = everything[live]
            ops.append(Insert(f.subject, f.relation, f.object))
            live += 1
            continue
        i = pick()
        while u >= spec.ask and len(values[i][0]) < 2:  # an update needs another value
            i = pick()
        f = everything[i]
        if u < spec.ask:
            ops.append(Ask(f.subject, f.relation, asks[i][asked[i] % len(asks[i])]))
            asked[i] += 1
        else:
            pool, _ = values[i]
            j = int(rng.random() * (len(pool) - 1))
            current[i] = j + (j >= current[i])
            ops.append(Update(f.subject, f.relation, pool[current[i]]))
    load = tuple(Insert(f.subject, f.relation, f.object) for f in facts)
    return Workload(spec, seed, load, tuple(ops))


def apply(ledger: Ledger, op: Write) -> Fact:
    """Run a write on the ledger, finding an update's or a delete's fact by its subject and
    relation. Returns the row it created or ended. FactNotFound if that fact isn't live."""
    match op:
        case Insert():
            return ledger.insert_fact(op.subject, op.relation, op.object)
        case Update():
            return ledger.update_fact(_live(ledger, op).id, op.object)
        case Delete():
            return ledger.delete_fact(_live(ledger, op).id)
    raise TypeError(f"not a write: {op!r}")


def _live(ledger: Ledger, op: Update | Delete) -> Fact:
    live = ledger.facts_as_of(subject=op.subject, relation=op.relation)
    if not live:
        raise FactNotFound(f"no live fact for {op.subject!r} / {op.relation!r}")
    return live[0]


def _update_values(facts: Sequence[BenchFact]) -> list[tuple[tuple[str, ...], int]]:
    """For each fact, the values an update may set it to (its own object among them) and
    where its own object sits in that tuple. Facts with no new_objects of their own share
    one tuple per relation."""
    by_relation: dict[str, dict[str, str]] = {}
    for f in facts:
        objects = by_relation.setdefault(normalize_subject(f.relation), {})
        objects.setdefault(normalize_subject(f.object), f.object)
    shared = {
        relation: (tuple(objects.values()), {key: i for i, key in enumerate(objects)})
        for relation, objects in by_relation.items()
    }

    values = []
    for f in facts:
        if f.new_objects:
            own: dict[str, str] = {}
            for o in (f.object, *f.new_objects):
                own.setdefault(normalize_subject(o), o)
            values.append((tuple(own.values()), 0))
        else:
            pool, position = shared[normalize_subject(f.relation)]
            values.append((pool, position[normalize_subject(f.object)]))
    return values


def _questions(
    facts: Sequence[BenchFact], build: BuildExamples, per_fact: int, seed: int
) -> list[tuple[str, ...]]:
    # The builder reads only the text fields; the facts aren't in a ledger yet, so they get
    # stand-in ids (their place in `facts`, from 1), shard and time.
    rows = [
        Fact(i + 1, f.subject, f.relation, f.object, shard_id=0, created_at=0.0)
        for i, f in enumerate(facts)
    ]
    by_id: dict[int, list[str]] = {}
    for example in build(rows, split="eval", per_fact=per_fact, seed=seed):
        by_id.setdefault(example.fact_id, []).append(example.question)
    missing = [f for i, f in enumerate(facts) if not by_id.get(i + 1)]
    if missing:
        raise ValueError(f"the question builder gave no question about {len(missing)} facts")
    return [tuple(by_id[i + 1]) for i in range(len(facts))]


def shuffled(n: int, rng: random.Random) -> list[int]:
    """0 to n - 1 in a random order, the same for a seed on every Python (see the module's docstring)."""
    items = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        items[i], items[j] = items[j], items[i]
    return items


class _Zipf:
    """Draws rank r in [0, n) with weight 1 / (r + 1)^theta, by inverting the cumulative
    weights. n may grow from one draw to the next."""

    def __init__(self, theta: float) -> None:
        self._theta = theta
        self._cumulative: list[float] = []

    def rank(self, n: int, u: float) -> int:
        while len(self._cumulative) < n:
            total = self._cumulative[-1] if self._cumulative else 0.0
            self._cumulative.append(total + (len(self._cumulative) + 1) ** -self._theta)
        return min(bisect.bisect_right(self._cumulative, u * self._cumulative[n - 1], 0, n), n - 1)
