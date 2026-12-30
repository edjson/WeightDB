"""The trainer worker's loop body: claim one job, train it while renewing the lease, record it.

The order matters for provable deletes. The facts are read as of the job's started_at, so
the ledger can tell from the claim time alone whether a delete could have reached them.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from weightdb.ledger import LeaseLost, Ledger
from weightdb.shards import DEFAULT_ROOT, shard_path
from weightdb.train import TrainingAborted, TrainShard, train_shard
from weightdb.types import Job, RecordResult

log = logging.getLogger(__name__)


def run_once(
    ledger: Ledger,
    worker_id: str,
    *,
    train: TrainShard = train_shard,
    base_model: str | None = None,
    root: Path = DEFAULT_ROOT,
    lease_s: float = 60.0,
) -> RecordResult | None:
    """Run the next job. None if there was nothing to run or the lease was lost, at any
    point. If training fails, its own error is raised, after the job is requeued.

    It logs how each training went: nothing else keeps its loss or its speed. A lost lease is
    logged as a warning: the return value does not tell it from an empty queue."""
    job = ledger.claim_job(worker_id, base_model=base_model, lease_s=lease_s)
    if job is None:
        return None
    start = time.monotonic()
    assert job.started_at is not None and job.target_version is not None
    facts = ledger.facts_as_of(job.started_at, shard_id=job.shard_id)
    init_from = (
        None
        if job.base_version is None
        else shard_path(job.base_model, job.shard_id, job.base_version, root)
    )
    try:
        trained = train(
            job.base_model,
            job.shard_id,
            facts,
            job.kind,
            version=job.target_version,
            init_from=init_from,
            root=root,
            heartbeat=lambda: ledger.renew_lease(job, lease_s=lease_s),
        )
    except TrainingAborted:
        _warn_lease_lost(job, lease_s, time.monotonic() - start)
        return None
    except Exception as e:
        try:
            ledger.fail_job(job, f"{type(e).__name__}: {e}")
        except LeaseLost:  # the expired lease already requeued the job
            _warn_lease_lost(job, lease_s, time.monotonic() - start)
        raise
    try:
        recorded = ledger.record_version(job)
    except LeaseLost:
        recorded = None
    # Only now: nothing renews the lease here, and a paused terminal can hold up a line for long.
    log.info(
        "job %d trained %s shard %d version %d: %s",
        job.id, job.base_model, job.shard_id, job.target_version, trained,
    )
    if recorded is None:
        _warn_lease_lost(job, lease_s, time.monotonic() - start)
    return recorded


def _warn_lease_lost(job: Job, lease_s: float, ran_s: float) -> None:
    log.warning(
        "job %d lost its lease of %g s: attempt %d on %s shard %d ran for %.1f s and was too long without a "
        "heartbeat. Its work is dropped, and the shard is trained again. If this repeats, start the "
        "trainer with a longer --lease-s",
        job.id, lease_s, job.attempts, job.base_model, job.shard_id, ran_s,
    )
