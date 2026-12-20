"""The trainer worker: a long-running process that turns the ledger's jobs into shard versions.

    py -m weightdb.train.worker --db weightdb.sqlite --shards-root shards --model qwen3-1.7b

It loops run_once (weightdb.train.runner) for one base model: claim a job, train it while the
heartbeat renews the lease, record the version as ready. The API's swap watcher makes it live.
It loads the base model once, before it claims a job, and train_shard reuses it for the life
of the process: loading inside the first job would run out that job's lease before its first
heartbeat. With no job waiting it sleeps --poll-s seconds.

Stopping. SIGTERM or SIGINT lets the job in hand finish and be recorded, then exits 0. A
worker killed any harder records nothing: its lease runs out, the job goes back in the queue
for the next worker, and the shard keeps serving its live version. Shard files are written
atomically under a version number no other attempt gets, and only recorded versions are ever
served, so a killed attempt leaves nothing that could be.

--trainer fake trains with weightdb.train.fake, taking --fake-seconds a job, for tests on a CPU.
"""

from __future__ import annotations

import argparse
import functools
import logging
import os
import signal
import threading
from pathlib import Path

from weightdb.ledger import Ledger
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.train import TrainShard, load_base_model, train_shard
from weightdb.train.fake import fake_train_shard
from weightdb.train.runner import run_once

log = logging.getLogger(__name__)


def serve_jobs(
    ledger: Ledger,
    worker_id: str,
    stop: threading.Event,
    *,
    train: TrainShard = train_shard,
    base_model: str | None = None,
    root: Path,
    lease_s: float = 60.0,
    poll_s: float = 1.0,
) -> None:
    """Run jobs until `stop` is set. A job that is running when it is set still finishes."""
    while not stop.is_set():
        try:
            result = run_once(
                ledger, worker_id, train=train, base_model=base_model, root=root, lease_s=lease_s
            )
        except Exception:
            log.exception("a job failed; the ledger requeued it")
            stop.wait(poll_s)
            continue
        if result is None:
            stop.wait(poll_s)
        elif result.accepted:
            log.info("job %d recorded version %d", result.job_id, result.version)
        else:
            log.info("job %d discarded: %s", result.job_id, result.reason)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", required=True, help="SQLite ledger file")
    p.add_argument("--shards-root", default="shards")
    p.add_argument("--model", help="base model slug to train for (default: the ledger's first)")
    p.add_argument("--worker-id", default=f"trainer-{os.getpid()}")
    p.add_argument("--lease-s", type=float, default=60.0)
    p.add_argument("--poll-s", type=float, default=1.0)
    p.add_argument("--trainer", choices=("real", "fake"), default="real")
    p.add_argument("--fake-seconds", type=float, default=0.0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    train: TrainShard = (
        train_shard
        if args.trainer == "real"
        else functools.partial(fake_train_shard, seconds=args.fake_seconds)
    )
    root = Path(args.shards_root)
    with SQLiteLedger(args.db, shard_root=root) as ledger:
        model = args.model or ledger.active_models[0]
        if args.trainer == "real":
            log.info("loading %s", model)
            load_base_model(model)
        log.info("worker %s training %s from %s", args.worker_id, model, args.db)
        serve_jobs(
            ledger,
            args.worker_id,
            stop,
            train=train,
            base_model=model,
            root=root,
            lease_s=args.lease_s,
            poll_s=args.poll_s,
        )
    log.info("worker %s stopped", args.worker_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
