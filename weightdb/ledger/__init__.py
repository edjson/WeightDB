"""The ledger: every fact, every shard version, shard state and the job queue.

It is the source of truth; everything else can be rebuilt from it. v0 is SQLite in WAL mode:
ledger.sqlite.SQLiteLedger. ledger.memory.MemoryLedger is the in-memory stub with the same
behavior, and tests/test_ledger_contract.py pins that behavior for every implementation.

Rules every implementation keeps:

- Each write is one transaction: the fact change and the jobs it queues commit together.
- Timestamps come from the ledger's clock and strictly increase from one event to the next.
  When the wall clock is set back, they go on from where they were (see Timestamps).
- Facts are shared by all models. Shard state, versions and jobs are per (model, shard).
- (subject, relation) is unique among live facts, ignoring case and runs of spaces as
  normalize_subject() does, so the router and the fallback never see two live answers.
  Updates end the old row and add a new one.
- A new subject, relation or object is stripped, and refused with a ValueError if it is then
  empty or longer than types.MAX_LENGTH. What is stored already is not measured again, so a
  longer fact from before there was a limit can still be read, updated and deleted.
- Inserts and updates queue a warm job for every active model. Deletes quarantine the shard
  for every model and queue cold jobs. A write to a quarantined shard also queues a cold job,
  because a warm result could never lift the quarantine.
- At most one pending job per (model, shard): a new write joins the waiting job, and a cold
  write turns a waiting warm job cold. A running job doesn't count, so a write during a
  retrain queues one more.
- claim_job never hands out a shard that already has a running job. It takes cold jobs
  before warm ones, then the oldest first, after putting expired leases back in the queue.
  One exception: when the last job it handed out was cold, the warm job that has waited longest
  goes first, if that is longer than warm_wait_s. Deletes that come faster than rebuilds end
  would otherwise keep the inserts and updates of every other shard untrained. After that one,
  cold jobs go first again, so a rebuild waits for one warm job at most, and for one more with
  each rebuild before it. A failed job's wait starts anew at its retry_at, or one that always
  fails would take the turns of the others. A call for one model goes by the last job of that
  model.
  A warm job starts from the shard's last version trained from a fresh LoRA, not from its
  newest one, because the general knowledge a warm job costs adds up over a chain of them. Once
  that version holds less than half of the shard's facts, the job starts from a fresh LoRA too.
- If the file of that version is lost or cannot be used, start_fresh has the running job train
  from a fresh LoRA after all. The ledger then takes the job's version for one trained from a
  fresh LoRA, so later warm jobs start from it and never from the lost one again. An attempt
  that ends without a version changes nothing: the next claim names the lost version again.
- A job trains on exactly facts_as_of(job.started_at, shard_id=job.shard_id).
- record_version accepts the result only if no fact in the shard was deleted after the job
  started, and, while the shard is quarantined, only if the job is cold. Anything else is
  discarded. An accepted version is ready, not live: the swap watcher preloads it, then
  swap_in makes it live, and a cold one lifts the quarantine. A delete drops a ready
  version, because it was trained before the delete. Discarded and dropped files never
  go live.
- queue_rebuild has one shard of one model trained from scratch though no fact changed: for a
  lost file, say, or a version that answers badly. It makes sure that a cold job is waiting,
  which may run at once even if its last attempt failed. A running job goes on as ever, and the
  rebuild comes after it. With quarantine=True nothing from before the call goes live any more,
  as after a delete: the shard is quarantined, its ready version is dropped, and its running job
  is discarded, so that attempt has lost its lease. That holds for a cold job too, because its
  version would lift the quarantine. last_write_at and last_delete_at stay as they are.
- A lease belongs to one attempt: the Job that claim_job returned. renew_lease,
  start_fresh, record_version and fail_job take that Job, and fail once a newer claim of the
  same job exists, even by a worker with the same id.
- A job whose result record_version would discard does not train to the end. The next
  renew_lease discards it, for the same reason, and returns False. The rebuild that the
  delete queued can be claimed at once. It takes over the claim count, less the claim that
  was stopped, so that a rebuild that always fails still waits longer each time. A delete
  after the last heartbeat is left to record_version.
- A lease that runs out is lost. The job goes back in the queue, and the old attempt's later
  calls about it fail. After its first claim a job can be claimed again at once, because a dead
  worker is not the job's fault. After any later claim it waits for retry_delay(), like a failed
  one. Otherwise a job that goes longer than its lease without a heartbeat would be claimed
  again and again, and the jobs behind it would never get their turn.
- A failed attempt (fail_job) puts the job back in the queue too, but claim_job skips it
  until its retry_at: retry_delay() after the failure, doubling with each claim up to a cap.
  No job is given up on, so every fact ends up in a version once the fault clears, and a
  job that always fails retries every few minutes, not in a hot loop. The waiting job keeps
  the last error. If a newer job is already waiting, the failed one merges into it, and the
  newer job takes over the delay and the claim count.
- A warm job's retry_at never holds back a rebuild, because the shard answers nothing until
  the rebuild is live. A delete that turns a waiting warm job cold clears it, and a rebuild that
  waits behind a running warm job takes over only the claim count. A rebuild's own failures do
  hold it back, and further deletes do not shorten that wait. So one that always fails is tried
  every few minutes too, and once more for each delete that stops it while it trains.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Protocol, runtime_checkable

from weightdb.types import Fact, Job, JobState, RecordResult, ShardState, ShardVersion


def retry_delay(attempts: int, base_s: float, max_s: float) -> float:
    """How long a job waits after its `attempts`-th claim failed: base_s, doubling with each
    claim, at most max_s."""
    return min(base_s * 2.0 ** min(attempts - 1, 64), max_s)


def enough_held(held: int, facts: int) -> bool:
    """Whether a warm job on `facts` facts may start from a version that holds `held` of them.
    Qwen3-1.7B shards kept their general knowledge with up to two thirds of their facts new. The
    more are new, the longer the job trains, and in a large shard that can be longer than from a fresh
    LoRA: with 100 of 200 facts new, Qwen3-1.7B's settings make 264 steps, and 150 from a fresh
    one. A fresh start makes the jobs after it short again."""
    return 2 * held >= facts


class Timestamps:
    """The ledger's clock: the wall clock, except that it never stands still or goes back.

    The wall clock can be behind the last timestamp, because it was set back or once ran ahead.
    The ledger's then goes on at half speed until the wall clock has caught up, so that a trainer
    that waits for a lease or a retry delay to end waits at most twice as long as it should, and
    not as long as the gap. Each process counts from its own last call. One that was idle moves
    ledger time on by half of that time at once, which can end the lease of a trainer that was
    started in between."""

    TICK = 1e-6  # smallest gap between two timestamps

    def __init__(self, wall: Callable[[], float], stopwatch: Callable[[], float] | None = None) -> None:
        """stopwatch: seconds that nobody can set. Default time.monotonic for the real wall clock,
        and one that stands still for any other, so that a test's clock alone sets the time."""
        self._wall = wall
        self._stopwatch = stopwatch or (time.monotonic if wall is time.time else lambda: 0.0)
        self.last = float("-inf"), 0.0  # the last timestamp from here, and the stopwatch then

    def after(self, last_t: float) -> float:
        """The next timestamp. `last_t` is the ledger's last one, from any process."""
        t, then = self.last
        now = self._stopwatch()
        t = max(self._wall(), last_t + self.TICK, t + (now - then) / 2)
        self.last = t, now
        return t


class LedgerError(Exception):
    pass


class FactNotFound(LedgerError):
    """No live fact has that id. Updates and deletes need a live one."""


class FactReplaced(FactNotFound):
    """The fact with that id was updated, and the value that replaced it is live under another id. The
    fact is still stored, so this must not read as a fact that is gone."""


def no_live_fact(fact_id: int, get: Callable[[int], Fact | None]) -> FactNotFound:
    """The error for an update or a delete of `fact_id`, which no live fact has. `get` reads one row."""
    fact = get(fact_id)
    while fact is not None and fact.replaced_by is not None:
        fact = get(fact.replaced_by)
    if fact is None or fact.id == fact_id:
        return FactNotFound(f"no live fact with id {fact_id}")
    if fact.deleted_at is not None:
        return FactNotFound(f"no live fact with id {fact_id}. Fact {fact.id} replaced it, and was deleted")
    return FactReplaced(f"fact {fact_id} was replaced by fact {fact.id}, which is live. Use that id")


class DuplicateFact(LedgerError):
    """A live fact already has this subject and relation. Update it instead."""


class LeaseLost(LedgerError):
    """The job isn't running under this worker any more."""


@runtime_checkable
class Ledger(Protocol):
    @property
    def num_shards(self) -> int: ...

    @property
    def active_models(self) -> tuple[str, ...]:
        """Base model slugs that get a job for every write. The first is the default."""
        ...

    def now(self) -> float:
        """The ledger's clock. Each call returns a later time than any earlier event."""
        ...

    # Writes (API). Each returns the row it created or ended.

    def insert_fact(self, subject: str, relation: str, object: str) -> Fact:
        """Add a fact to shard shard_for(subject) and queue warm jobs. Raises DuplicateFact."""
        ...

    def update_fact(self, fact_id: int, object: str) -> Fact:
        """End live fact `fact_id`, add its replacement and queue warm jobs. Returns the new
        row. Raises FactNotFound."""
        ...

    def delete_fact(self, fact_id: int) -> Fact:
        """End live fact `fact_id`, quarantine its shard for every model and queue cold
        rebuilds. Returns the ended row. Raises FactNotFound."""
        ...

    # Reads (API, router, trainer, fallback, grader).

    def get_fact(self, fact_id: int) -> Fact | None:
        """Any row, live or ended."""
        ...

    def facts_as_of(
        self,
        t: float | None = None,
        *,
        shard_id: int | None = None,
        subject: str | None = None,
        relation: str | None = None,
    ) -> list[Fact]:
        """Facts live at time `t` (default: now) that match every filter given, by id.
        subject and relation match ignoring case and runs of spaces."""
        ...

    def facts_changed_after(self, t: float) -> list[Fact]:
        """Rows created or ended after time `t`, as they are now, by id. Cheap when few are:
        a reader that has seen every change up to `t` catches up with this. Any change it
        misses, say one another process commits a moment later, gets a later timestamp than
        every row returned."""
        ...

    def fact_history(self, subject: str, relation: str) -> list[Fact]:
        """Every row ever written for (subject, relation), live or ended, by id. Both match
        ignoring case and runs of spaces. The grader reads past values here."""
        ...

    def snapshot(self) -> AbstractContextManager[None]:
        """A block whose calls all see the ledger at one moment: no other write, from this
        process or another, lands until it ends. Keep it short, since writers wait on it, and
        never ask the model in it: the question that has the model may be waiting for it to end."""
        ...

    # Shards (router, swap watcher, bench).

    def shard_state(self, base_model: str, shard_id: int) -> ShardState: ...

    def shard_states(self, base_model: str) -> list[ShardState]:
        """Every shard of the model, by shard id. The swap watcher polls this."""
        ...

    def versions(self, base_model: str, shard_id: int) -> list[ShardVersion]:
        """Recorded versions, oldest first. live_at shows which ones went live, and when."""
        ...

    def swap_in(self, base_model: str, shard_id: int, version: int) -> bool:
        """The swap watcher has preloaded `version`: make it the live version. A cold version
        also lifts the quarantine. Returns False and changes nothing unless `version` is the
        shard's ready version: a newer one replaced it, or a quarantine dropped it."""
        ...

    def queue_rebuild(self, base_model: str, shard_id: int, *, quarantine: bool = False) -> Job:
        """Queue a cold job for this shard of this model, without a write. Returns the job that
        waits. The shard answers as before until the rebuild is live. With quarantine it answers
        nothing until then, as after a delete."""
        ...

    # Jobs (trainer).

    def claim_job(
        self, worker_id: str, *, base_model: str | None = None, lease_s: float = 60.0
    ) -> Job | None:
        """Take the next job (for one model, or any), or None if nothing can run now.

        Sets started_at, the lease, target_version and, for warm jobs, base_version.
        """
        ...

    def renew_lease(self, job: Job, *, lease_s: float = 60.0) -> bool:
        """Extend the lease of the attempt that claimed `job`. False if it no longer holds it,
        or if its version could never go live, which discards the job: stop working on it."""
        ...

    def start_fresh(self, job: Job) -> Job:
        """The version that `job` was to start from cannot be used, so this attempt trains from a
        fresh LoRA instead. Returns the job as it is then, with base_version None. Raises
        LeaseLost."""
        ...

    def record_version(self, job: Job) -> RecordResult:
        """The worker saved shard_path(model, shard, job.target_version). Make it the shard's
        ready version, or discard it if that would break a rule above. Raises LeaseLost."""
        ...

    def fail_job(self, job: Job, error: str) -> None:
        """The attempt failed. Requeue the job to run again after retry_delay(). Raises
        LeaseLost."""
        ...

    def jobs(self, *, base_model: str | None = None, state: JobState | None = None) -> list[Job]:
        """Jobs matching every filter given, by id."""
        ...

    def recent_jobs(self, *, finished: int) -> list[Job]:
        """Every pending and running job and the `finished` most recently finished ones, by id.
        The dashboard polls this, because jobs() reads every job ever queued."""
        ...
