"""MemoryLedger: the Ledger contract kept in memory. Thread-safe, not persistent.

For tests, and for code that needs a ledger but no file. ledger.sqlite.SQLiteLedger
behaves the same way and persists: tests/test_ledger_contract.py runs against both.
"""

from __future__ import annotations

import bisect
import os
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from weightdb.ledger import DuplicateFact, FactNotFound, LeaseLost, Timestamps, enough_held, retry_delay
from weightdb.shards import check_model_slug, normalize_subject, parse_shard_path, shard_for
from weightdb.types import (
    MAX_LENGTH,
    Fact,
    Job,
    JobKind,
    JobState,
    RecordResult,
    ShardState,
    ShardVersion,
)


@dataclass(slots=True)
class _Shard:
    live_version: int | None = None
    live_snapshot_at: float | None = None
    ready_version: int | None = None
    quarantined: bool = False
    last_delete_at: float | None = None
    last_write_at: float | None = None
    last_version: int = 0  # highest version number handed out


class MemoryLedger:
    def __init__(
        self,
        *,
        num_shards: int = 10,
        active_models: Sequence[str] = ("qwen3-1.7b",),
        clock: Callable[[], float] = time.time,
        stopwatch: Callable[[], float] | None = None,
        retry_base_s: float = 1.0,
        retry_max_s: float = 300.0,
        warm_wait_s: float = 60.0,
        shard_root: str | os.PathLike[str] | None = None,
    ) -> None:
        """clock, stopwatch: see ledger.Timestamps.

        retry_base_s, retry_max_s: a failed job waits retry_delay(attempts, base, max).

        warm_wait_s: a warm job that has waited for longer may go before the next cold one.

        shard_root: where shard files live. Version numbers that already have a file
        there, say from an earlier run, are never handed out again."""
        if num_shards < 1:
            raise ValueError(f"num_shards must be at least 1, got {num_shards}")
        if not active_models:
            raise ValueError("need at least one active model")
        if not 0 < retry_base_s <= retry_max_s:
            raise ValueError(f"need 0 < retry_base_s <= retry_max_s, got {retry_base_s}, {retry_max_s}")
        if not warm_wait_s >= 0:
            raise ValueError(f"warm_wait_s must be at least 0, got {warm_wait_s}")
        self._num_shards = num_shards
        self._models = tuple(check_model_slug(m) for m in active_models)
        self._timestamps = Timestamps(clock, stopwatch)
        self._retry_s = retry_base_s, retry_max_s
        self._warm_wait_s = warm_wait_s
        self._lock = threading.RLock()
        self._last_t = float("-inf")
        self._facts: dict[int, Fact] = {}
        self._live_ids: dict[tuple[str, str], int] = {}  # _fact_key -> live fact id
        # Every row change in time order, for facts_changed_after.
        self._change_times: list[float] = []
        self._change_ids: list[int] = []
        self._jobs: dict[int, Job] = {}
        self._last_kind: dict[str | None, JobKind] = {}  # of the last job handed out, by model; None is any
        self._shards = {(m, s): _Shard() for m in self._models for s in range(num_shards)}
        self._versions: dict[tuple[str, int], list[ShardVersion]] = {k: [] for k in self._shards}
        if shard_root is not None:
            self._reserve_existing_versions(Path(shard_root))

    @property
    def num_shards(self) -> int:
        return self._num_shards

    @property
    def active_models(self) -> tuple[str, ...]:
        return self._models

    def now(self) -> float:
        with self._lock:
            return self._tick()

    # Writes

    def insert_fact(self, subject: str, relation: str, object: str) -> Fact:
        subject, relation = _text(subject, "subject"), _text(relation, "relation")
        object = _text(object, "object")
        with self._lock:
            key = _fact_key(subject, relation)
            if key in self._live_ids:
                raise DuplicateFact(
                    f"live fact {self._live_ids[key]} already has "
                    f"subject {subject!r} and relation {relation!r}"
                )
            t = self._tick()
            shard_id = shard_for(subject, self._num_shards)
            fact = Fact(len(self._facts) + 1, subject, relation, object, shard_id, t)
            self._queue(shard_id, JobKind.WARM, t)
            self._put(fact)
            return fact

    def update_fact(self, fact_id: int, object: str) -> Fact:
        object = _text(object, "object")
        with self._lock:
            old = self._live_fact(fact_id)
            t = self._tick()
            new = replace(old, id=len(self._facts) + 1, object=object, created_at=t)
            self._queue(old.shard_id, JobKind.WARM, t)
            self._put(replace(old, deleted_at=t, replaced_by=new.id))
            self._put(new)
            return new

    def delete_fact(self, fact_id: int) -> Fact:
        with self._lock:
            old = self._live_fact(fact_id)
            t = self._tick()
            ended = replace(old, deleted_at=t)
            self._queue(old.shard_id, JobKind.COLD, t)
            for model in self._models:
                shard = self._shards[model, old.shard_id]
                shard.quarantined = True
                shard.last_delete_at = t
                if shard.ready_version is not None:
                    job_id = self._version(model, old.shard_id, shard.ready_version).job_id
                    self._jobs[job_id] = replace(
                        self._jobs[job_id],
                        state=JobState.DISCARDED,
                        error="a fact in this shard was deleted before the version went live",
                    )
                    shard.ready_version = None
            self._put(ended)  # last, so that a fact never ends while its shard still answers
            return ended

    # Reads

    def get_fact(self, fact_id: int) -> Fact | None:
        with self._lock:
            return self._facts.get(fact_id)

    def facts_as_of(
        self,
        t: float | None = None,
        *,
        shard_id: int | None = None,
        subject: str | None = None,
        relation: str | None = None,
    ) -> list[Fact]:
        with self._lock:
            if t is None:
                t = self._tick()
            return [
                f
                for f in self._facts.values()
                if f.live_at(t)
                and (shard_id is None or f.shard_id == shard_id)
                and (subject is None or normalize_subject(f.subject) == normalize_subject(subject))
                and (relation is None or normalize_subject(f.relation) == normalize_subject(relation))
            ]

    def facts_changed_after(self, t: float) -> list[Fact]:
        with self._lock:
            ids = set(self._change_ids[bisect.bisect_right(self._change_times, t) :])
            return [self._facts[i] for i in sorted(ids)]

    def fact_history(self, subject: str, relation: str) -> list[Fact]:
        key = _fact_key(subject, relation)
        with self._lock:
            return [f for f in self._facts.values() if _fact_key(f.subject, f.relation) == key]

    # Shards

    @contextmanager
    def snapshot(self) -> Iterator[None]:
        with self._lock:
            yield

    def shard_state(self, base_model: str, shard_id: int) -> ShardState:
        with self._lock:
            return self._state(self._key(base_model, shard_id))

    def shard_states(self, base_model: str) -> list[ShardState]:
        with self._lock:
            return [self._state(self._key(base_model, s)) for s in range(self._num_shards)]

    def versions(self, base_model: str, shard_id: int) -> list[ShardVersion]:
        with self._lock:
            return list(self._versions[self._key(base_model, shard_id)])

    def swap_in(self, base_model: str, shard_id: int, version: int) -> bool:
        with self._lock:
            shard = self._shards[self._key(base_model, shard_id)]
            if version != shard.ready_version:
                return False
            t = self._tick()
            versions = self._versions[base_model, shard_id]
            i = next(i for i, v in enumerate(versions) if v.version == version)
            versions[i] = replace(versions[i], live_at=t)
            shard.live_version, shard.live_snapshot_at = version, versions[i].snapshot_at
            shard.ready_version = None
            if versions[i].kind is JobKind.COLD:
                shard.quarantined = False
            return True

    def queue_rebuild(self, base_model: str, shard_id: int, *, quarantine: bool = False) -> Job:
        with self._lock:
            key = self._key(base_model, shard_id)
            t = self._tick()
            if quarantine:
                shard = self._shards[key]
                for job in list(self._jobs.values()):
                    if (job.base_model, job.shard_id) == key and (
                        job.state is JobState.RUNNING
                        or (job.state is JobState.DONE and job.target_version == shard.ready_version)
                    ):
                        self._jobs[job.id] = replace(
                            job,
                            state=JobState.DISCARDED,
                            finished_at=t if job.finished_at is None else job.finished_at,
                            lease_expires_at=None,
                            error="the shard was quarantined for a rebuild before the version went live",
                        )
                shard.quarantined, shard.ready_version = True, None
            waiting = self._pending(*key)
            if waiting is None:
                waiting = Job(len(self._jobs) + 1, *key, JobKind.COLD, JobState.PENDING, created_at=t)
            self._jobs[waiting.id] = replace(waiting, kind=JobKind.COLD, retry_at=None)
            return self._jobs[waiting.id]

    # Jobs

    def claim_job(
        self, worker_id: str, *, base_model: str | None = None, lease_s: float = 60.0
    ) -> Job | None:
        with self._lock:
            t = self._tick()
            self._expire_leases(t)
            models = self._models if base_model is None else (self._key(base_model, 0)[0],)
            busy = {(j.base_model, j.shard_id) for j in self._jobs.values() if j.state is JobState.RUNNING}
            ready = [
                j
                for j in self._jobs.values()
                if j.state is JobState.PENDING
                and j.base_model in models
                and (j.base_model, j.shard_id) not in busy
                and (j.retry_at is None or j.retry_at <= t)
            ]
            if not ready:
                return None
            overdue = [j for j in ready if j.kind is JobKind.WARM and t - _waits_since(j) > self._warm_wait_s]
            if overdue and self._last_kind.get(base_model) is JobKind.COLD:
                job = min(overdue, key=lambda j: (_waits_since(j), j.id))
            else:
                job = min(ready, key=lambda j: (j.kind is not JobKind.COLD, j.created_at, j.id))
            shard = self._shards[job.base_model, job.shard_id]
            shard.last_version += 1
            job = replace(
                job,
                state=JobState.RUNNING,
                worker_id=worker_id,
                started_at=t,
                lease_expires_at=t + lease_s,
                base_version=self._start(job, t) if job.kind is JobKind.WARM else None,
                target_version=shard.last_version,
                attempts=job.attempts + 1,
                error=None,
                retry_at=None,
            )
            self._jobs[job.id] = job
            self._last_kind[None] = self._last_kind[job.base_model] = job.kind
            return job

    def renew_lease(self, job: Job, *, lease_s: float = 60.0) -> bool:
        with self._lock:
            t = self._tick()
            self._expire_leases(t)
            try:
                held = self._held(job)
            except LeaseLost:
                return False
            if self._refuse(held, t) is not None:
                rebuild = self._pending(held.base_model, held.shard_id)
                assert rebuild is not None  # the delete queued it
                # It takes over the claim count, less the claim that is stopped here.
                self._jobs[rebuild.id] = replace(rebuild, attempts=max(rebuild.attempts, held.attempts - 1))
                return False
            self._jobs[job.id] = replace(held, lease_expires_at=t + lease_s)
            return True

    def start_fresh(self, job: Job) -> Job:
        with self._lock:
            self._expire_leases(self._tick())
            self._jobs[job.id] = replace(self._held(job), base_version=None)
            return self._jobs[job.id]

    def record_version(self, job: Job) -> RecordResult:
        with self._lock:
            t = self._tick()
            self._expire_leases(t)
            job = self._held(job)
            job_id = job.id
            assert job.started_at is not None and job.target_version is not None
            reason = self._refuse(job, t)
            if reason is not None:
                return RecordResult(job_id, job.target_version, accepted=False, reason=reason)

            self._versions[job.base_model, job.shard_id].append(
                ShardVersion(
                    job.base_model,
                    job.shard_id,
                    job.target_version,
                    job_id,
                    job.kind,
                    snapshot_at=job.started_at,
                    created_at=t,
                )
            )
            self._shards[job.base_model, job.shard_id].ready_version = job.target_version
            self._jobs[job_id] = replace(
                job, state=JobState.DONE, finished_at=t, lease_expires_at=None
            )
            return RecordResult(job_id, job.target_version, accepted=True)

    def fail_job(self, job: Job, error: str) -> None:
        with self._lock:
            t = self._tick()
            self._expire_leases(t)
            held = self._held(job)
            self._retry(held, t, error, t + retry_delay(held.attempts, *self._retry_s))

    def jobs(self, *, base_model: str | None = None, state: JobState | None = None) -> list[Job]:
        state = None if state is None else JobState(state)
        with self._lock:
            return [
                j
                for j in self._jobs.values()
                if (base_model is None or j.base_model == base_model)
                and (state is None or j.state is state)
            ]

    def recent_jobs(self, *, finished: int) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        done = sorted((j for j in jobs if j.finished_at is not None), key=lambda j: (j.finished_at, j.id))
        shown = [j for j in jobs if j.finished_at is None] + done[max(len(done) - finished, 0) :]
        return sorted(shown, key=lambda j: j.id)

    # Internals; callers hold the lock.

    def _tick(self) -> float:
        self._last_t = self._timestamps.after(self._last_t)
        return self._last_t

    def _key(self, base_model: str, shard_id: int) -> tuple[str, int]:
        if base_model not in self._models:
            raise ValueError(f"unknown base model {base_model!r}; active: {', '.join(self._models)}")
        if not 0 <= shard_id < self._num_shards:
            raise ValueError(f"shard_id must be in [0, {self._num_shards}), got {shard_id}")
        return base_model, shard_id

    def _put(self, fact: Fact) -> None:
        self._facts[fact.id] = fact
        self._change_times.append(fact.created_at if fact.deleted_at is None else fact.deleted_at)
        self._change_ids.append(fact.id)
        key = _fact_key(fact.subject, fact.relation)
        if fact.deleted_at is None:
            self._live_ids[key] = fact.id
        elif self._live_ids.get(key) == fact.id:
            del self._live_ids[key]

    def _live_fact(self, fact_id: int) -> Fact:
        fact = self._facts.get(fact_id)
        if fact is None or fact.deleted_at is not None:
            raise FactNotFound(f"no live fact with id {fact_id}")
        return fact

    def _pending(self, base_model: str, shard_id: int) -> Job | None:
        return next(
            (
                j
                for j in self._jobs.values()
                if j.state is JobState.PENDING and j.base_model == base_model and j.shard_id == shard_id
            ),
            None,
        )

    def _version(self, base_model: str, shard_id: int, version: int) -> ShardVersion:
        return next(v for v in self._versions[base_model, shard_id] if v.version == version)

    def _state(self, key: tuple[str, int]) -> ShardState:
        shard, pending = self._shards[key], self._pending(*key)
        return ShardState(
            base_model=key[0],
            shard_id=key[1],
            live_version=shard.live_version,
            live_snapshot_at=shard.live_snapshot_at,
            ready_version=shard.ready_version,
            quarantined=shard.quarantined,
            last_delete_at=shard.last_delete_at,
            last_write_at=shard.last_write_at,
            pending=None if pending is None else pending.kind,
        )

    def _queue(self, shard_id: int, kind: JobKind, t: float) -> None:
        """Make sure every active model has a job of at least `kind` waiting for this shard.
        Each write does this before it changes a fact, because there is no rollback here: a
        change without its jobs might never be trained, while a spare job does no harm."""
        for model in self._models:
            needed = JobKind.COLD if self._shards[model, shard_id].quarantined else kind
            pending = self._pending(model, shard_id)
            self._shards[model, shard_id].last_write_at = t
            if pending is None:
                job = Job(len(self._jobs) + 1, model, shard_id, needed, JobState.PENDING, created_at=t)
                self._jobs[job.id] = job
            elif needed is JobKind.COLD and pending.kind is JobKind.WARM:
                self._jobs[pending.id] = replace(pending, kind=JobKind.COLD, retry_at=None)

    def _expire_leases(self, t: float) -> None:
        for job in list(self._jobs.values()):
            if job.state is JobState.RUNNING and job.lease_expires_at is not None and job.lease_expires_at <= t:
                retry_at = None if job.attempts == 1 else t + retry_delay(job.attempts, *self._retry_s)
                self._retry(job, t, "lease expired", retry_at)

    def _retry(self, job: Job, t: float, error: str, retry_at: float | None) -> None:
        """Put a running job back in the queue, not to be claimed before `retry_at`. If a
        newer job is waiting, merge into it: it takes the later retry_at and the claim count.
        A rebuild that waits behind a warm job takes only the claim count."""
        kind = JobKind.COLD if self._shards[job.base_model, job.shard_id].quarantined else job.kind
        pending = self._pending(job.base_model, job.shard_id)
        if pending is not None:
            kind = JobKind.COLD if kind is JobKind.COLD else pending.kind
            if kind is not job.kind:  # a rebuild behind a warm job
                retry_at = None
            self._jobs[pending.id] = replace(
                pending,
                kind=kind,
                attempts=max(pending.attempts, job.attempts),
                retry_at=max((x for x in (pending.retry_at, retry_at) if x is not None), default=None),
                error=error,
            )
            self._jobs[job.id] = replace(
                job,
                state=JobState.FAILED,
                finished_at=t,
                lease_expires_at=None,
                error=f"{error}; merged into job {pending.id}",
            )
        else:
            self._jobs[job.id] = replace(
                job,
                state=JobState.PENDING,
                kind=kind,
                worker_id=None,
                started_at=None,
                lease_expires_at=None,
                base_version=None,
                target_version=None,
                error=error,
                retry_at=retry_at,
            )

    def _held(self, claimed: Job) -> Job:
        """The job as stored, if the attempt `claimed` came from still holds the lease."""
        job = self._jobs.get(claimed.id)
        if (
            job is None
            or job.state is not JobState.RUNNING
            or job.worker_id != claimed.worker_id
            or job.attempts != claimed.attempts
        ):
            raise LeaseLost(
                f"attempt {claimed.attempts} of job {claimed.id} by worker {claimed.worker_id!r} "
                "no longer holds the lease"
            )
        return job

    def _refuse(self, job: Job, t: float) -> str | None:
        """Discard the running job if its version must never go live. Returns why, or None."""
        assert job.started_at is not None
        shard = self._shards[job.base_model, job.shard_id]
        if shard.last_delete_at is not None and job.started_at <= shard.last_delete_at:
            reason = "a fact in this shard was deleted after the job started"
        elif shard.quarantined and job.kind is JobKind.WARM:
            reason = "the shard is quarantined, and only a cold rebuild can lift that"
        else:
            return None
        self._jobs[job.id] = replace(
            job, state=JobState.DISCARDED, finished_at=t, lease_expires_at=None, error=reason
        )
        return reason

    def _start(self, job: Job, t: float) -> int | None:
        """The version a warm job claimed at `t` starts from. None is a fresh LoRA."""
        versions = self._versions[job.base_model, job.shard_id]
        fresh = next((v for v in reversed(versions) if self._jobs[v.job_id].base_version is None), None)
        if fresh is None:
            return None
        facts = self.facts_as_of(t, shard_id=job.shard_id)
        held = sum(f.created_at <= fresh.snapshot_at for f in facts)
        return fresh.version if enough_held(held, len(facts)) else None

    def _reserve_existing_versions(self, root: Path) -> None:
        for model in self._models:
            for path in (root / model).glob("shard_*_v*.safetensors"):
                try:
                    _, shard_id, version = parse_shard_path(path)
                except ValueError:
                    continue
                if shard_id < self._num_shards:
                    shard = self._shards[model, shard_id]
                    shard.last_version = max(shard.last_version, version)


def _fact_key(subject: str, relation: str) -> tuple[str, str]:
    """What makes two facts the same, as the router and the fallback see them."""
    return normalize_subject(subject), normalize_subject(relation)


def _waits_since(job: Job) -> float:
    """When the wait for its turn began. A failed job's begins anew at its retry_at."""
    return job.created_at if job.retry_at is None else job.retry_at


def _text(value: str, name: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError(f"{name} must not be empty")
    if len(value) > MAX_LENGTH[name]:
        raise ValueError(f"{name} must have at most {MAX_LENGTH[name]} characters, not {len(value)}")
    return value
