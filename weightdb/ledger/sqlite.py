"""SQLiteLedger: the Ledger contract in one SQLite file in WAL mode. The source of truth.

Every write is one BEGIN IMMEDIATE transaction, so several ledgers on one file, say the
API's and a trainer's in different processes, take turns. The last timestamp is stored
with the facts, so the clock keeps increasing across processes and across a restart whose
wall clock went back. The uniqueness rules live in the schema as well as in the code: one
live row per (subject, relation), and at most one pending and one running job per
(model, shard).

This holds for processes on one machine, with the file on a local disk. In WAL mode they
share memory (https://www.sqlite.org/wal.html). Processes on two machines cannot, and their
writes can be lost without an error.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import fields
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from weightdb.ledger import DuplicateFact, FactNotFound, LeaseLost, Timestamps, enough_held, no_live_fact, retry_delay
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

_SCHEMA_VERSION = 2  # 2 added jobs.retry_at


def _one_of(values: type[StrEnum]) -> str:
    return ", ".join(f"'{v}'" for v in values)


_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value ANY) STRICT",
    """CREATE TABLE IF NOT EXISTS facts (
        id INTEGER PRIMARY KEY,
        subject TEXT NOT NULL,
        relation TEXT NOT NULL,
        object TEXT NOT NULL,
        subject_key TEXT NOT NULL,
        relation_key TEXT NOT NULL,
        shard_id INTEGER NOT NULL,
        created_at REAL NOT NULL,
        deleted_at REAL,
        replaced_by INTEGER REFERENCES facts (id)
    ) STRICT""",
    """CREATE UNIQUE INDEX IF NOT EXISTS one_live_fact
        ON facts (subject_key, relation_key) WHERE deleted_at IS NULL""",
    "CREATE INDEX IF NOT EXISTS facts_by_shard ON facts (shard_id)",
    "CREATE INDEX IF NOT EXISTS facts_by_subject ON facts (subject_key)",
    "CREATE INDEX IF NOT EXISTS facts_by_created_at ON facts (created_at)",
    "CREATE INDEX IF NOT EXISTS facts_by_deleted_at ON facts (deleted_at)",
    """CREATE TABLE IF NOT EXISTS shards (
        base_model TEXT NOT NULL,
        shard_id INTEGER NOT NULL,
        live_version INTEGER,
        live_snapshot_at REAL,
        ready_version INTEGER,
        quarantined INTEGER NOT NULL DEFAULT 0 CHECK (quarantined IN (0, 1)),
        last_delete_at REAL,
        last_write_at REAL,
        last_version INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (base_model, shard_id)
    ) STRICT""",
    f"""CREATE TABLE IF NOT EXISTS jobs (
        id INTEGER PRIMARY KEY,
        base_model TEXT NOT NULL,
        shard_id INTEGER NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ({_one_of(JobKind)})),
        state TEXT NOT NULL CHECK (state IN ({_one_of(JobState)})),
        created_at REAL NOT NULL,
        worker_id TEXT,
        started_at REAL,
        lease_expires_at REAL,
        finished_at REAL,
        base_version INTEGER,
        target_version INTEGER,
        attempts INTEGER NOT NULL DEFAULT 0,
        error TEXT,
        retry_at REAL,
        FOREIGN KEY (base_model, shard_id) REFERENCES shards
    ) STRICT""",
    """CREATE UNIQUE INDEX IF NOT EXISTS one_pending_job
        ON jobs (base_model, shard_id) WHERE state = 'pending'""",
    """CREATE UNIQUE INDEX IF NOT EXISTS one_running_job
        ON jobs (base_model, shard_id) WHERE state = 'running'""",
    "CREATE INDEX IF NOT EXISTS jobs_by_finished_at ON jobs (finished_at)",
    f"""CREATE TABLE IF NOT EXISTS versions (
        base_model TEXT NOT NULL,
        shard_id INTEGER NOT NULL,
        version INTEGER NOT NULL,
        job_id INTEGER NOT NULL REFERENCES jobs (id),
        kind TEXT NOT NULL CHECK (kind IN ({_one_of(JobKind)})),
        snapshot_at REAL NOT NULL,
        created_at REAL NOT NULL,
        live_at REAL,
        PRIMARY KEY (base_model, shard_id, version),
        FOREIGN KEY (base_model, shard_id) REFERENCES shards
    ) STRICT""",
)

_STATES = """
    SELECT s.*, j.kind AS pending FROM shards AS s
    LEFT JOIN jobs AS j ON j.base_model = s.base_model AND j.shard_id = s.shard_id AND j.state = 'pending'
    WHERE s.base_model = :model AND (:shard IS NULL OR s.shard_id = :shard)
    ORDER BY s.shard_id
"""

# The CASE sorts the warm jobs that may go before a cold one (see weightdb.ledger). It is NULL for others.
_NEXT_JOB = """
    SELECT *, coalesce(retry_at, created_at) AS waits_since FROM jobs AS j
    WHERE state = 'pending' AND (:model IS NULL OR base_model = :model)
    AND (retry_at IS NULL OR retry_at <= :t) AND NOT EXISTS (
        SELECT 1 FROM jobs AS r
        WHERE r.state = 'running' AND r.base_model = j.base_model AND r.shard_id = j.shard_id
    )
    ORDER BY CASE
        WHEN kind = 'warm' AND :t - waits_since > :warm_wait_s
        AND (SELECT value FROM meta WHERE key = :last_kind) = 'cold' THEN waits_since
    END NULLS LAST, kind != 'cold', created_at, id
    LIMIT 1
"""

# No ORDER BY: with one, SQLite scans every row in id order instead of using the time indexes.
_CHANGED_AFTER = "SELECT * FROM facts WHERE created_at > :t OR deleted_at > :t"


class SQLiteLedger:
    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        num_shards: int | None = None,
        active_models: Sequence[str] | None = None,
        clock: Callable[[], float] = time.time,
        stopwatch: Callable[[], float] | None = None,
        retry_base_s: float = 1.0,
        retry_max_s: float = 300.0,
        warm_wait_s: float = 60.0,
        shard_root: str | os.PathLike[str] | None = None,
    ) -> None:
        """path: the database file. A new file stores num_shards and active_models (default 10
        and ("qwen3-1.7b",)). Reopening one uses the stored values, and any given must match.
        An empty file counts as new. Any other file without settings is refused with a ValueError
        and stays as it is: it can be the main file of a ledger, copied without the -wal file that
        has the facts. A damaged file is refused in the same way: opening checks its structure once,
        because a query can come upon the damage late, or give a wrong answer without an error. The
        check does not notice changed text in a fact, because SQLite keeps no checksums in the main
        file. Nor does it notice a damaged -wal file, which SQLite reads only up to the damage, or a
        copy that is only out of date: the main file of an older ledger, copied without its -wal
        file. These two look sound and lack the newest writes, deletes among them. On Linux, opening
        a file on a network file system logs a warning, once in each process.

        clock, stopwatch: see ledger.Timestamps.

        retry_base_s, retry_max_s: a failed job waits retry_delay(attempts, base, max).

        warm_wait_s: a warm job that has waited for longer may go before the next cold one.

        shard_root: where shard files live. Version numbers that already have a file there,
        say from an earlier database, are never handed out again."""
        if sqlite3.sqlite_version_info < (3, 37):
            raise RuntimeError(f"the SQLite ledger needs SQLite 3.37 or later, not {sqlite3.sqlite_version}")
        if num_shards is not None and num_shards < 1:
            raise ValueError(f"num_shards must be at least 1, got {num_shards}")
        if active_models is not None and not active_models:
            raise ValueError("need at least one active model")
        if active_models is not None and len(set(active_models)) < len(active_models):
            raise ValueError(f"a model is given twice: {', '.join(active_models)}")
        if not 0 < retry_base_s <= retry_max_s:
            raise ValueError(f"need 0 < retry_base_s <= retry_max_s, got {retry_base_s}, {retry_max_s}")
        if not warm_wait_s >= 0:
            raise ValueError(f"warm_wait_s must be at least 0, got {warm_wait_s}")
        models = None if active_models is None else tuple(check_model_slug(m) for m in active_models)
        self._timestamps = Timestamps(clock, stopwatch)
        self._retry_s = retry_base_s, retry_max_s
        self._warm_wait_s = warm_wait_s
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, timeout=30.0, isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        try:
            _warn_if_shared(os.fspath(path))
            self._check_file(os.fspath(path))
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA synchronous = FULL")
            self._db.execute("PRAGMA foreign_keys = ON")
            with self._write() as db:
                for statement in _SCHEMA:
                    db.execute(statement)
                self._num_shards, self._models = _config(db, os.fspath(path), num_shards, models)
                if shard_root is not None:
                    self._reserve_existing_versions(db, Path(shard_root))
        except BaseException:
            wal = Path(f"{os.path.realpath(path)}-wal")
            if wal.is_file() and wal.stat().st_size:
                # Closing would write the -wal file into the ledger, but a refused file stays as it is.
                self._db.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE)
            self._db.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def num_shards(self) -> int:
        return self._num_shards

    @property
    def active_models(self) -> tuple[str, ...]:
        return self._models

    def now(self) -> float:
        with self._write() as db:
            return self._tick(db)

    # Writes

    def insert_fact(self, subject: str, relation: str, object: str) -> Fact:
        subject, relation = _text(subject, "subject"), _text(relation, "relation")
        object = _text(object, "object")
        with self._write() as db:
            live = db.execute(
                "SELECT id FROM facts WHERE subject_key = ? AND relation_key = ? AND deleted_at IS NULL",
                (normalize_subject(subject), normalize_subject(relation)),
            ).fetchone()
            if live is not None:
                raise DuplicateFact(
                    f"live fact {live['id']} already has subject {subject!r} and relation {relation!r}"
                )
            t = self._tick(db)
            fact = _add_fact(db, subject, relation, object, shard_for(subject, self._num_shards), t)
            self._queue(db, fact.shard_id, JobKind.WARM, t)
            return fact

    def update_fact(self, fact_id: int, object: str) -> Fact:
        object = _text(object, "object")
        with self._write() as db:
            t = self._tick(db)
            old = _end_fact(db, fact_id, t)
            new = _add_fact(db, old.subject, old.relation, object, old.shard_id, t)
            db.execute("UPDATE facts SET replaced_by = ? WHERE id = ?", (new.id, old.id))
            self._queue(db, old.shard_id, JobKind.WARM, t)
            return new

    def delete_fact(self, fact_id: int) -> Fact:
        with self._write() as db:
            t = self._tick(db)
            ended = _end_fact(db, fact_id, t)
            db.execute(
                """UPDATE jobs SET state = 'discarded', error = ? WHERE id IN (
                    SELECT v.job_id FROM shards AS s JOIN versions AS v
                    ON v.base_model = s.base_model AND v.shard_id = s.shard_id AND v.version = s.ready_version
                    WHERE s.shard_id = ?
                )""",
                ("a fact in this shard was deleted before the version went live", ended.shard_id),
            )
            db.execute(
                "UPDATE shards SET quarantined = 1, last_delete_at = ?, ready_version = NULL"
                " WHERE shard_id = ?",
                (t, ended.shard_id),
            )
            self._queue(db, ended.shard_id, JobKind.COLD, t)
            return ended

    # Reads

    def get_fact(self, fact_id: int) -> Fact | None:
        if not _storable(fact_id):
            return None
        rows = self._read("SELECT * FROM facts WHERE id = ?", (fact_id,))
        return _fact(rows[0]) if rows else None

    def facts_as_of(
        self,
        t: float | None = None,
        *,
        shard_id: int | None = None,
        subject: str | None = None,
        relation: str | None = None,
    ) -> list[Fact]:
        match = {
            "shard_id": shard_id,
            "subject_key": None if subject is None else normalize_subject(subject),
            "relation_key": None if relation is None else normalize_subject(relation),
        }
        match = {column: value for column, value in match.items() if value is not None}
        sql = (
            "SELECT * FROM facts WHERE created_at <= :t AND (deleted_at IS NULL OR :t < deleted_at)"
            + "".join(f" AND {column} = :{column}" for column in match)
            + " ORDER BY id"
        )
        if t is not None:
            return [_fact(row) for row in self._read(sql, {"t": t, **match})]
        with self._write() as db:
            return [_fact(row) for row in db.execute(sql, {"t": self._tick(db), **match})]

    def facts_changed_after(self, t: float) -> list[Fact]:
        rows = self._read(_CHANGED_AFTER, {"t": t})
        return sorted((_fact(row) for row in rows), key=lambda f: f.id)

    def fact_history(self, subject: str, relation: str) -> list[Fact]:
        rows = self._read(
            "SELECT * FROM facts WHERE subject_key = ? AND relation_key = ? ORDER BY id",
            (normalize_subject(subject), normalize_subject(relation)),
        )
        return [_fact(row) for row in rows]

    # Shards

    @contextmanager
    def snapshot(self) -> Iterator[None]:
        with self._write():
            yield

    def shard_state(self, base_model: str, shard_id: int) -> ShardState:
        model, shard_id = self._key(base_model, shard_id)
        [row] = self._read(_STATES, {"model": model, "shard": shard_id})
        return _state(row)

    def shard_states(self, base_model: str) -> list[ShardState]:
        model, _ = self._key(base_model, 0)
        return [_state(row) for row in self._read(_STATES, {"model": model, "shard": None})]

    def versions(self, base_model: str, shard_id: int) -> list[ShardVersion]:
        key = self._key(base_model, shard_id)
        rows = self._read(
            "SELECT * FROM versions WHERE base_model = ? AND shard_id = ? ORDER BY version", key
        )
        return [_version(row) for row in rows]

    def swap_in(self, base_model: str, shard_id: int, version: int) -> bool:
        key = self._key(base_model, shard_id)
        with self._write() as db:
            shard = _shard(db, *key)
            if version != shard["ready_version"]:
                return False
            t = self._tick(db)
            [swapped] = db.execute(
                "UPDATE versions SET live_at = ? WHERE base_model = ? AND shard_id = ? AND version = ?"
                " RETURNING snapshot_at, kind",
                (t, *key, version),
            ).fetchall()
            db.execute(
                "UPDATE shards SET live_version = ?, live_snapshot_at = ?, ready_version = NULL,"
                " quarantined = ? WHERE base_model = ? AND shard_id = ?",
                (
                    version,
                    swapped["snapshot_at"],
                    shard["quarantined"] and swapped["kind"] != JobKind.COLD,
                    *key,
                ),
            )
            return True

    def queue_rebuild(self, base_model: str, shard_id: int, *, quarantine: bool = False) -> Job:
        key = self._key(base_model, shard_id)
        with self._write() as db:
            t = self._tick(db)
            if quarantine:
                db.execute(
                    "UPDATE jobs SET state = 'discarded', finished_at = coalesce(finished_at, ?),"
                    " lease_expires_at = NULL, error = ?"
                    " WHERE base_model = ? AND shard_id = ? AND (state = 'running' OR target_version = ?)",
                    (
                        t,
                        "the shard was quarantined for a rebuild before the version went live",
                        *key,
                        _shard(db, *key)["ready_version"],
                    ),
                )
                db.execute(
                    "UPDATE shards SET quarantined = 1, ready_version = NULL"
                    " WHERE base_model = ? AND shard_id = ?",
                    key,
                )
            [row] = db.execute(
                "INSERT INTO jobs (base_model, shard_id, kind, state, created_at)"
                " VALUES (?, ?, 'cold', 'pending', ?)"
                " ON CONFLICT (base_model, shard_id) WHERE state = 'pending'"
                " DO UPDATE SET kind = 'cold', retry_at = NULL RETURNING *",
                (*key, t),
            ).fetchall()
            return _job(row)

    # Jobs

    def claim_job(
        self, worker_id: str, *, base_model: str | None = None, lease_s: float = 60.0
    ) -> Job | None:
        if base_model is not None:
            self._key(base_model, 0)
        with self._write() as db:
            t = self._tick(db)
            self._expire_leases(db, t)
            row = db.execute(
                _NEXT_JOB,
                {
                    "model": base_model,
                    "t": t,
                    "last_kind": _last_kind(base_model),
                    "warm_wait_s": self._warm_wait_s,
                },
            ).fetchone()
            if row is None:
                return None
            job = _job(row)
            [shard] = db.execute(
                "UPDATE shards SET last_version = last_version + 1 WHERE base_model = ? AND shard_id = ?"
                " RETURNING last_version",
                (job.base_model, job.shard_id),
            ).fetchall()
            [row] = db.execute(
                """UPDATE jobs SET state = 'running', worker_id = ?, started_at = ?, lease_expires_at = ?,
                    base_version = ?, target_version = ?, attempts = attempts + 1, error = NULL,
                    retry_at = NULL
                WHERE id = ? RETURNING *""",
                (
                    worker_id,
                    t,
                    t + lease_s,
                    _start(db, job) if job.kind is JobKind.WARM else None,
                    shard["last_version"],
                    job.id,
                ),
            ).fetchall()
            db.executemany(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                [(_last_kind(model), job.kind) for model in (None, job.base_model)],
            )
            return _job(row)

    def renew_lease(self, job: Job, *, lease_s: float = 60.0) -> bool:
        with self._write() as db:
            t = self._tick(db)
            self._expire_leases(db, t)
            held = _held(db, job)
            if held is None:
                return False
            if _refuse(db, held, t) is not None:
                # The rebuild takes over the claim count, less the claim that is stopped here.
                db.execute(
                    "UPDATE jobs SET attempts = max(attempts, ?)"
                    " WHERE state = 'pending' AND base_model = ? AND shard_id = ?",
                    (held.attempts - 1, held.base_model, held.shard_id),
                )
                return False
            db.execute("UPDATE jobs SET lease_expires_at = ? WHERE id = ?", (t + lease_s, held.id))
            return True

    def start_fresh(self, job: Job) -> Job:
        with self._write() as db:
            self._expire_leases(db, self._tick(db))
            held = _held(db, job)
            if held is not None:
                [row] = db.execute(
                    "UPDATE jobs SET base_version = NULL WHERE id = ? RETURNING *", (held.id,)
                ).fetchall()
                return _job(row)
        raise _lease_lost(job)

    def record_version(self, job: Job) -> RecordResult:
        with self._write() as db:
            t = self._tick(db)
            self._expire_leases(db, t)
            held = _held(db, job)
            if held is not None:
                return _record(db, held, t)
        raise _lease_lost(job)

    def fail_job(self, job: Job, error: str) -> None:
        with self._write() as db:
            t = self._tick(db)
            self._expire_leases(db, t)
            held = _held(db, job)
            if held is not None:
                self._retry(db, held, t, error, t + retry_delay(held.attempts, *self._retry_s))
                return
        raise _lease_lost(job)

    def jobs(self, *, base_model: str | None = None, state: JobState | None = None) -> list[Job]:
        state = None if state is None else JobState(state)
        rows = self._read(
            "SELECT * FROM jobs WHERE (:model IS NULL OR base_model = :model)"
            " AND (:state IS NULL OR state = :state) ORDER BY id",
            {"model": base_model, "state": state},
        )
        return [_job(row) for row in rows]

    def recent_jobs(self, *, finished: int) -> list[Job]:
        rows = self._read(
            """SELECT * FROM jobs WHERE finished_at IS NULL OR id IN (
                SELECT id FROM jobs WHERE finished_at IS NOT NULL ORDER BY finished_at DESC, id DESC LIMIT ?
            ) ORDER BY id""",
            (max(finished, 0),),  # a negative LIMIT is no limit
        )
        return [_job(row) for row in rows]

    # Internals

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """One write transaction. Holding SQLite's write lock from the start keeps other
        ledgers on the file out until it commits. Inside a snapshot() it is a savepoint in the
        snapshot's transaction."""
        with self._lock:
            last = self._timestamps.last  # goes back with a rollback, as the timestamp in the file does
            if self._db.in_transaction:
                self._db.execute("SAVEPOINT write")
                try:
                    yield self._db
                except BaseException:
                    self._db.execute("ROLLBACK TO write")
                    self._timestamps.last = last
                    raise
                finally:
                    self._db.execute("RELEASE write")
                return
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
                self._db.execute("COMMIT")
            except BaseException:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                self._timestamps.last = last
                raise

    def _read(self, sql: str, params: Sequence[Any] | dict[str, Any]) -> list[sqlite3.Row]:
        """One statement, so it reads one consistent snapshot."""
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    def _tick(self, db: sqlite3.Connection) -> float:
        [(last_t,)] = db.execute("SELECT value FROM meta WHERE key = 'last_t'").fetchall()
        t = self._timestamps.after(last_t)
        db.execute("UPDATE meta SET value = ? WHERE key = 'last_t'", (t,))
        return t

    def _key(self, base_model: str, shard_id: int) -> tuple[str, int]:
        if base_model not in self._models:
            raise ValueError(f"unknown base model {base_model!r}; active: {', '.join(self._models)}")
        if not 0 <= shard_id < self._num_shards:
            raise ValueError(f"shard_id must be in [0, {self._num_shards}), got {shard_id}")
        return base_model, shard_id

    def _queue(self, db: sqlite3.Connection, shard_id: int, kind: JobKind, t: float) -> None:
        """Make sure every active model has a job of at least `kind` waiting for this shard."""
        db.execute("UPDATE shards SET last_write_at = ? WHERE shard_id = ?", (t, shard_id))
        for model in self._models:
            needed = JobKind.COLD if _shard(db, model, shard_id)["quarantined"] else kind
            pending = _pending(db, model, shard_id)
            if pending is None:
                db.execute(
                    "INSERT INTO jobs (base_model, shard_id, kind, state, created_at)"
                    " VALUES (?, ?, ?, 'pending', ?)",
                    (model, shard_id, needed, t),
                )
            elif needed is JobKind.COLD and pending.kind is JobKind.WARM:
                db.execute("UPDATE jobs SET kind = 'cold', retry_at = NULL WHERE id = ?", (pending.id,))

    def _expire_leases(self, db: sqlite3.Connection, t: float) -> None:
        # No ORDER BY: with one, SQLite scans every job in id order, and not only the running ones.
        # Any order will do, because there is at most one running job per (model, shard).
        expired = db.execute(
            "SELECT * FROM jobs WHERE state = 'running' AND lease_expires_at <= ?", (t,)
        ).fetchall()
        for row in expired:
            job = _job(row)
            retry_at = None if job.attempts == 1 else t + retry_delay(job.attempts, *self._retry_s)
            self._retry(db, job, t, "lease expired", retry_at)

    def _retry(
        self, db: sqlite3.Connection, job: Job, t: float, error: str, retry_at: float | None
    ) -> None:
        """Put a running job back in the queue, not to be claimed before `retry_at`. If a
        newer job is waiting, merge into it: it takes the later retry_at and the claim count.
        A rebuild that waits behind a warm job takes only the claim count."""
        kind = JobKind.COLD if _shard(db, job.base_model, job.shard_id)["quarantined"] else job.kind
        pending = _pending(db, job.base_model, job.shard_id)
        if pending is not None:
            kind = JobKind.COLD if kind is JobKind.COLD else pending.kind
            if kind is not job.kind:  # a rebuild behind a warm job
                retry_at = None
            db.execute(
                "UPDATE jobs SET kind = ?, attempts = ?, retry_at = ?, error = ? WHERE id = ?",
                (
                    kind,
                    max(pending.attempts, job.attempts),
                    _later(pending.retry_at, retry_at),
                    error,
                    pending.id,
                ),
            )
            _finish(db, job.id, JobState.FAILED, t, f"{error}; merged into job {pending.id}")
        else:
            db.execute(
                """UPDATE jobs SET state = 'pending', kind = ?, worker_id = NULL, started_at = NULL,
                    lease_expires_at = NULL, base_version = NULL, target_version = NULL, error = ?,
                    retry_at = ?
                WHERE id = ?""",
                (kind, error, retry_at, job.id),
            )

    def _reserve_existing_versions(self, db: sqlite3.Connection, root: Path) -> None:
        for model in self._models:
            for path in (root / model).glob("shard_*_v*.safetensors"):
                try:
                    _, shard_id, version = parse_shard_path(path)
                except ValueError:
                    continue
                db.execute(
                    "UPDATE shards SET last_version = max(last_version, ?)"
                    " WHERE base_model = ? AND shard_id = ?",
                    (version, model, shard_id),
                )

    def _check_file(self, path: str) -> None:
        """Refuse a file without settings, and a damaged one before a query comes upon the damage."""
        try:
            self._check_settings(path)
            # quick_check would be faster, but it can overlook an index that does not match its table.
            # The ledger finds a shard's facts and the newest deletes through indexes.
            [(found,)] = self._read("PRAGMA integrity_check(1)", ())
        except sqlite3.OperationalError:
            raise  # a lock, say, which tells nothing about the file
        except (sqlite3.DatabaseError, UnicodeDecodeError) as e:  # SQLite's text can quote the damage
            found = str(e).splitlines()[0]
        if found != "ok":
            problem = found.splitlines()[-1]  # SQLite can put a heading above it
            raise ValueError(
                f"{path} is damaged: {problem}. Stop the server and the trainer. If this is a backup that "
                "was put beside an old -wal file, move that file and the -shm file away and start again. If "
                "not, move the ledger away, with the -wal and -shm files beside it, and restore a backup"
            )

    def _check_settings(self, path: str) -> None:
        """Refuse a file that is not empty but holds no settings, before _config() takes it for a new
        one. Changes nothing in the file, except that SQLite rolls back a transaction that another
        program was stopped in."""
        [(pages,)] = self._read("PRAGMA page_count", ())
        if pages == 0:
            return  # new, or empty
        for _ in range(10):
            with self._write() as db:  # waits for another process that is storing the settings right now
                names = {name for (name,) in db.execute("SELECT name FROM sqlite_schema")}
                # Another program can have a table `meta` too, with columns of its own.
                if "meta" in names and "num_shards" in {row[0] for row in db.execute("SELECT * FROM meta")}:
                    return
            if names:
                raise ValueError(
                    f"{path} is another program's database, or a ledger that has lost its settings. "
                    "Choose another file, or restore a backup"
                )
            time.sleep(0.1)  # another process may have made the file just now, and store the settings next
        raise ValueError(
            f"{path} holds neither settings nor facts. If it is a copy, the -wal file beside the original "
            "was left out: copy the ledger again, with the server and the trainer stopped and with the -wal "
            "file if there still is one, or use SQLite's backup function. If a first start failed or was "
            "stopped before it had stored the settings, stop the server and the trainer, delete this file "
            "and start again"
        )


_MOUNTS = Path("/proc/self/mountinfo")
# The types of file systems, as listed there, that other machines may share.
_SHARED = {"9p", "afs", "beegfs", "ceph", "cifs", "drvfs", "fuse", "gpfs", "lustre", "nfs", "nfs4", "smb3",
           "vboxsf", "virtiofs"}
_warned: set[str] = set()


def _warn_if_shared(path: str) -> None:
    """Log a warning if other machines may share the file system of `path`, once in each process,
    because a program may open its ledger more than once. Where its type cannot be found out, say
    nothing."""
    full = os.path.abspath(path)
    if full in _warned:
        return
    try:
        device = os.stat(path).st_dev
        mounts = _MOUNTS.read_text(errors="replace")
    except OSError:
        return
    mount = re.search(rf"^\d+ \d+ {os.major(device)}:{os.minor(device)} .* - (\S+)", mounts, re.MULTILINE)
    if mount and mount[1].split(".")[0] in _SHARED:  # a FUSE type can name its program: fuse.sshfs
        _warned.add(full)
        logging.getLogger(__name__).warning(
            "%s is on a file system that other machines may share (%s). The server and the trainer must run "
            "on one machine, or writes can be lost without an error. Keep the ledger on a local disk",
            path,
            mount[1],
        )


def _config(
    db: sqlite3.Connection, path: str, num_shards: int | None, models: tuple[str, ...] | None
) -> tuple[int, tuple[str, ...]]:
    """The stored (num_shards, active_models), after checking the given ones against them.
    A new file stores the given ones, or the defaults."""
    stored = dict(db.execute("SELECT key, value FROM meta").fetchall())
    if not stored:
        num_shards = 10 if num_shards is None else num_shards
        models = ("qwen3-1.7b",) if models is None else models
        db.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [
                ("schema_version", _SCHEMA_VERSION),
                ("num_shards", num_shards),
                ("active_models", json.dumps(models)),
                ("last_t", float("-inf")),
            ],
        )
        db.executemany(
            "INSERT INTO shards (base_model, shard_id) VALUES (?, ?)",
            [(m, s) for m in models for s in range(num_shards)],
        )
        return num_shards, models
    if stored["schema_version"] == 1:
        db.execute("ALTER TABLE jobs ADD COLUMN retry_at REAL")
        db.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (_SCHEMA_VERSION,))
        stored["schema_version"] = _SCHEMA_VERSION
    if stored["schema_version"] != _SCHEMA_VERSION:
        raise ValueError(
            f"{path} has ledger schema version {stored['schema_version']}, not {_SCHEMA_VERSION}"
        )
    have = stored["num_shards"], tuple(json.loads(stored["active_models"]))
    for name, given, kept in zip(("num_shards", "active_models"), (num_shards, models), have):
        if given is not None and given != kept:
            [(facts,)] = db.execute("SELECT EXISTS (SELECT 1 FROM facts)")
            raise ValueError(
                f"{path} was created with {name}={kept!r}, not {given!r}. That cannot be changed: leave it out, or "
                "name a new file" + ("" if facts else ". This one has never held a fact, so you can also stop the "
                "server and the trainer that use it, delete it and start both again")
            )
    return have


def _add_fact(
    db: sqlite3.Connection, subject: str, relation: str, object: str, shard_id: int, t: float
) -> Fact:
    cursor = db.execute(
        "INSERT INTO facts (subject, relation, object, subject_key, relation_key, shard_id, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (subject, relation, object, normalize_subject(subject), normalize_subject(relation), shard_id, t),
    )
    assert cursor.lastrowid is not None
    return Fact(cursor.lastrowid, subject, relation, object, shard_id, t)


def _end_fact(db: sqlite3.Connection, fact_id: int, t: float) -> Fact:
    """End live fact `fact_id` at `t`. Returns the ended row."""
    if not _storable(fact_id):
        raise FactNotFound(f"no live fact with id {fact_id}")
    rows = db.execute(
        "UPDATE facts SET deleted_at = ? WHERE id = ? AND deleted_at IS NULL RETURNING *", (t, fact_id)
    ).fetchall()
    if not rows:

        def get(fact_id: int) -> Fact | None:
            row = db.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
            return None if row is None else _fact(row)

        raise no_live_fact(fact_id, get)
    return _fact(rows[0])


def _storable(n: int) -> bool:
    """Whether `n` fits in an SQLite INTEGER. No row has an id that does not."""
    return -(2**63) <= n < 2**63


def _shard(db: sqlite3.Connection, base_model: str, shard_id: int) -> sqlite3.Row:
    [row] = db.execute(
        "SELECT * FROM shards WHERE base_model = ? AND shard_id = ?", (base_model, shard_id)
    ).fetchall()
    return row


def _last_kind(base_model: str | None) -> str:
    """The key in meta for the kind of the last job handed out: for this model, or for any."""
    return "last_kind" if base_model is None else f"last_kind {base_model}"


def _start(db: sqlite3.Connection, job: Job) -> int | None:
    """The version a warm job claimed now starts from. None is a fresh LoRA."""
    fresh = db.execute(
        "SELECT v.version, v.snapshot_at FROM versions AS v JOIN jobs AS j ON j.id = v.job_id"
        " WHERE v.base_model = ? AND v.shard_id = ? AND j.base_version IS NULL"
        " ORDER BY v.version DESC LIMIT 1",
        (job.base_model, job.shard_id),
    ).fetchone()
    if fresh is None:
        return None
    [live] = db.execute(
        "SELECT count(*) AS facts, coalesce(sum(created_at <= ?), 0) AS held FROM facts"
        " WHERE shard_id = ? AND deleted_at IS NULL",
        (fresh["snapshot_at"], job.shard_id),
    ).fetchall()
    return fresh["version"] if enough_held(live["held"], live["facts"]) else None


def _pending(db: sqlite3.Connection, base_model: str, shard_id: int) -> Job | None:
    row = db.execute(
        "SELECT * FROM jobs WHERE state = 'pending' AND base_model = ? AND shard_id = ?",
        (base_model, shard_id),
    ).fetchone()
    return None if row is None else _job(row)


def _held(db: sqlite3.Connection, claimed: Job) -> Job | None:
    """The job as stored, if the attempt `claimed` came from still holds the lease."""
    row = db.execute(
        "SELECT * FROM jobs WHERE id = ? AND state = 'running' AND worker_id = ? AND attempts = ?",
        (claimed.id, claimed.worker_id, claimed.attempts),
    ).fetchone()
    return None if row is None else _job(row)


def _lease_lost(claimed: Job) -> LeaseLost:
    return LeaseLost(
        f"attempt {claimed.attempts} of job {claimed.id} by worker {claimed.worker_id!r} "
        "no longer holds the lease"
    )


def _refuse(db: sqlite3.Connection, job: Job, t: float) -> str | None:
    """Discard the running job if its version must never go live. Returns why, or None."""
    assert job.started_at is not None
    shard = _shard(db, job.base_model, job.shard_id)
    if shard["last_delete_at"] is not None and job.started_at <= shard["last_delete_at"]:
        reason = "a fact in this shard was deleted after the job started"
    elif shard["quarantined"] and job.kind is JobKind.WARM:
        reason = "the shard is quarantined, and only a cold rebuild can lift that"
    else:
        return None
    _finish(db, job.id, JobState.DISCARDED, t, reason)
    return reason


def _record(db: sqlite3.Connection, job: Job, t: float) -> RecordResult:
    """Make the running job's version the shard's ready version, or discard it."""
    assert job.started_at is not None and job.target_version is not None
    reason = _refuse(db, job, t)
    if reason is not None:
        return RecordResult(job.id, job.target_version, accepted=False, reason=reason)

    db.execute(
        "INSERT INTO versions (base_model, shard_id, version, job_id, kind, snapshot_at, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (job.base_model, job.shard_id, job.target_version, job.id, job.kind, job.started_at, t),
    )
    db.execute(
        "UPDATE shards SET ready_version = ? WHERE base_model = ? AND shard_id = ?",
        (job.target_version, job.base_model, job.shard_id),
    )
    _finish(db, job.id, JobState.DONE, t, job.error)
    return RecordResult(job.id, job.target_version, accepted=True)


def _later(a: float | None, b: float | None) -> float | None:
    return max((x for x in (a, b) if x is not None), default=None)


def _finish(db: sqlite3.Connection, job_id: int, state: JobState, t: float, error: str | None) -> None:
    db.execute(
        "UPDATE jobs SET state = ?, finished_at = ?, lease_expires_at = NULL, error = ? WHERE id = ?",
        (state, t, error, job_id),
    )


def _columns(row: sqlite3.Row, record: type) -> dict[str, Any]:
    """The row's values for the dataclass `record`, whose fields are named like the columns."""
    return {f.name: row[f.name] for f in fields(record)}


def _fact(row: sqlite3.Row) -> Fact:
    return Fact(**_columns(row, Fact))


def _job(row: sqlite3.Row) -> Job:
    return Job(**_columns(row, Job) | {"kind": JobKind(row["kind"]), "state": JobState(row["state"])})


def _version(row: sqlite3.Row) -> ShardVersion:
    return ShardVersion(**_columns(row, ShardVersion) | {"kind": JobKind(row["kind"])})


def _state(row: sqlite3.Row) -> ShardState:
    pending = None if row["pending"] is None else JobKind(row["pending"])
    return ShardState(
        **_columns(row, ShardState) | {"quarantined": bool(row["quarantined"]), "pending": pending}
    )


def _text(value: str, name: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError(f"{name} must not be empty")
    if len(value) > MAX_LENGTH[name]:
        raise ValueError(f"{name} must have at most {MAX_LENGTH[name]} characters, not {len(value)}")
    return value
