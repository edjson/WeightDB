"""The trainer worker's loop body: claim one job, train it while renewing the lease, record it.

The order matters for provable deletes. The facts are read as of the job's started_at, so
the ledger can tell from the claim time alone whether a delete could have reached them.
"""

from __future__ import annotations

import logging
import time
from contextlib import suppress
from pathlib import Path

from safetensors import SafetensorError

from weightdb.ledger import LeaseLost, Ledger
from weightdb.shards import DEFAULT_ROOT, other_facts, read_shard_metadata, shard_path
from weightdb.train import TrainingAborted, TrainResult, TrainShard, UnusableStart, train_shard
from weightdb.types import Job, JobState, RecordResult

log = logging.getLogger(__name__)

RECORD_TRIES = 3  # how often run_once tries to record a finished training


def run_once(
    ledger: Ledger,
    worker_id: str,
    *,
    train: TrainShard = train_shard,
    base_model: str | None = None,
    root: Path = DEFAULT_ROOT,
    lease_s: float = 60.0,
) -> RecordResult | None:
    """Run the next job. None if there was nothing to run, if the lease was lost, at any
    point, or if a delete stopped the job while it trained. If training fails, its own error
    is raised, after the job is requeued.

    It logs how each training went: nothing else keeps its loss or its speed. A job that a delete
    stopped is logged too, and a lost lease as a warning: the return value tells neither from an
    empty queue.

    If the ledger does not record the version in the end, its file is removed. Every attempt has a
    version number of its own, so no other attempt on this ledger needs that file.

    A job whose starting version cannot be used, for example because its file is lost, trains from
    a fresh LoRA instead, and a warning says why. Otherwise it would fail at every try, and the
    shard would learn no new fact. But if root has no file of a version that ever went live, the
    job does fail: root is most likely the wrong folder then, or its drive is not mounted.

    If the ledger raises an error when a finished training is recorded, run_once tries again, RECORD_TRIES
    times in all, before it raises that error. It does not pause in between: a lock makes each try wait 30
    seconds, but an error that comes at once, such as a full disk, uses them all up."""
    job = ledger.claim_job(worker_id, base_model=base_model, lease_s=lease_s)
    if job is None:
        return None
    start = time.monotonic()
    assert job.started_at is not None and job.target_version is not None
    facts = ledger.facts_as_of(job.started_at, shard_id=job.shard_id)
    init_from = (
        None
        if job.base_version is None
        else shard_path(job.base_model, job.shard_id, job.base_version, root).absolute()
    )

    def train_from(init_from: Path | None) -> TrainResult:
        return train(
            job.base_model,
            job.shard_id,
            facts,
            job.kind,
            version=job.target_version,
            init_from=init_from,
            root=root,
            heartbeat=lambda: ledger.renew_lease(job, lease_s=lease_s),
        )

    try:
        try:
            if init_from is not None:
                _check_start(init_from, ledger)
            trained = train_from(init_from)
        except UnusableStart as e:
            went_live = [
                shard_path(model, v.shard_id, v.version, root)
                for model in ledger.active_models for s in ledger.shard_states(model)
                for v in ledger.versions(model, s.shard_id) if v.live_at is not None
            ]
            if went_live and not any(path.exists() and not other_facts(path, ledger) for path in went_live):
                raise UnusableStart(
                    f"{e}, and the folder has no file of a version that ever went live "
                    "(is this the right --shards-root?)"
                ) from e
            log.warning(
                "job %d cannot start from version %d of %s shard %d, so it trains from scratch: %s",
                job.id, job.base_version, job.base_model, job.shard_id, e,
            )
            ledger.start_fresh(job)
            trained = train_from(None)
    except (TrainingAborted, LeaseLost):  # start_fresh raises LeaseLost
        _log_early_end(ledger, job, lease_s, time.monotonic() - start)
        return None
    except Exception as e:
        try:
            ledger.fail_job(job, f"{type(e).__name__}: {e}")
        except LeaseLost:  # the ledger has ended the attempt already
            with suppress(Exception):  # an error of the ledger must not hide the training's own
                _log_early_end(ledger, job, lease_s, time.monotonic() - start)
        raise
    recorded = None
    try:
        with suppress(LeaseLost):
            recorded = _record(ledger, job, lease_s)
    finally:
        if recorded is None or not recorded.accepted:
            _remove_unrecorded(ledger, job, trained.path)
    # Only now: nothing renews the lease here, and a paused terminal can hold up a line for long.
    log.info(
        "job %d trained %s shard %d version %d: %s",
        job.id, job.base_model, job.shard_id, job.target_version, trained,
    )
    if recorded is None:
        _log_early_end(ledger, job, lease_s, time.monotonic() - start)
    return recorded


def _check_start(path: Path, ledger: Ledger) -> None:
    """UnusableStart if the file that a job is to start from belongs to another database, or if it cannot be
    read to tell. The trainer reads it once more, and the error can be over by then."""
    try:
        why = other_facts(path, ledger, read_shard_metadata(path))
    except FileNotFoundError:
        return  # the trainer says so
    except (OSError, ValueError, SafetensorError) as e:
        why = f"{path} cannot be read: {getattr(e, 'strerror', None) or e}"
    if why:
        raise UnusableStart(why)


def _record(ledger: Ledger, job: Job, lease_s: float) -> RecordResult:
    """record_version, tried again if it raises anything but LeaseLost. SQLite, for one, raises
    "database is locked" once another process has held the write lock for 30 seconds."""
    assert job.target_version is not None
    tries = 1
    while True:
        try:
            return ledger.record_version(job)
        except Exception as e:
            # The error can come after the commit. The job is over then, and one more try would
            # look like a lost lease.
            with suppress(Exception):  # if this fails too, the next try tells how it ends
                if any(v.version == job.target_version for v in ledger.versions(job.base_model, job.shard_id)):
                    return RecordResult(job.id, job.target_version, accepted=True)
            if isinstance(e, LeaseLost) or tries == RECORD_TRIES:
                raise
            log.warning(
                "job %d: version %d is trained but not recorded, trying again after %s: %s",
                job.id, job.target_version, type(e).__name__, e,
            )
        tries += 1
        with suppress(Exception):  # if this fails too, the next try tells how it ends
            ledger.renew_lease(job, lease_s=lease_s)


def _remove_unrecorded(ledger: Ledger, job: Job, path: Path) -> None:
    """Remove the file that the attempt has saved, unless its version is recorded after all. If that
    fails, a warning says so."""
    try:
        if not any(v.version == job.target_version for v in ledger.versions(job.base_model, job.shard_id)):
            path.unlink(missing_ok=True)
    except Exception as e:  # of the ledger too: then the version may be recorded, and the file stays
        log.warning("job %d: the file of version %d could not be removed: %s", job.id, job.target_version, e)


def _log_early_end(ledger: Ledger, job: Job, lease_s: float, ran_s: float) -> None:
    """Say why the attempt no longer holds its job: a delete stopped it, or its lease ran out."""
    for ended in ledger.jobs(base_model=job.base_model, state=JobState.DISCARDED):
        if ended.id == job.id and ended.attempts == job.attempts:
            log.info(
                "job %d on %s shard %d was stopped after %.1f s and discarded: %s",
                job.id, job.base_model, job.shard_id, ran_s, ended.error,
            )
            return
    log.warning(
        "job %d lost its lease of %g s: attempt %d on %s shard %d ran for %.1f s and was too long without a "
        "heartbeat. Its work is dropped, and the shard is trained again. If this repeats, start the "
        "trainer with a longer --lease-s",
        job.id, lease_s, job.attempts, job.base_model, job.shard_id, ran_s,
    )
