"""The trainer worker: a long-running process that turns the ledger's jobs into shard versions.

    python -m weightdb.train.worker --db weightdb.sqlite --shards-root shards --model qwen3-1.7b

It loops run_once (weightdb.train.runner) for one base model: claim a job, train it while the
heartbeat renews the lease, record the version as ready. The API's swap watcher makes it live.
It loads the base model once, before it claims a job, and train_shard reuses it for the life
of the process: loading inside the first job would run out that job's lease before its first
heartbeat. With no job waiting it sleeps --poll-s seconds. A job that fails goes back in the
queue, and the ledger holds it back a little longer after each failure (weightdb.ledger).

It refuses to start, exiting 2, if --db does not exist or is empty, if SQLiteLedger refuses the
file, or if --model is not one of the ledger's active models.

It refuses too if --shards-root has files of another database under the names of the versions
that it or the server would use (weightdb.shards).

Stopping. SIGTERM or SIGINT lets the job in hand finish and be recorded, then exits 0, even
while the worker is still starting. A worker killed any harder records nothing: its lease
runs out, the job goes back in the queue for the next worker, and the shard keeps serving its
live version. Shard files are written atomically under a version number no other attempt
gets, and only recorded versions are ever served, so a killed attempt leaves nothing that
could be.

--trainer fake trains with weightdb.train.fake, taking --fake-seconds a job, for tests on a CPU.
"""

from __future__ import annotations

import os
import signal

_stop_requested = False


def _request_stop(signum: int, frame: object) -> None:
    """Only set a flag: code that takes a lock, as Event.set does, can deadlock against the
    thread the signal interrupted."""
    global _stop_requested
    if not _stop_requested:
        os.write(2, b"stopping once the job in hand is done. kill -9 ends it now, and the job is trained again\n")
    _stop_requested = True


if __name__ == "__main__":
    # Before the other imports, so a signal while they load is a clean stop.
    for _sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(_sig, _request_stop)

import argparse  # noqa: E402
import functools  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402

from weightdb.ledger import Ledger  # noqa: E402
from weightdb.ledger.sqlite import SQLiteLedger  # noqa: E402
from weightdb.models import no_gpu  # noqa: E402
from weightdb.options import duration, lease, seconds  # noqa: E402
from weightdb.shards import wrong_root  # noqa: E402
from weightdb.train import TrainShard, load_base_model, train_shard  # noqa: E402
from weightdb.train.fake import fake_train_shard  # noqa: E402
from weightdb.train.runner import run_once  # noqa: E402

log = logging.getLogger(__name__)


def serve_jobs(
    ledger: Ledger,
    worker_id: str,
    stopping: Callable[[], bool],
    *,
    train: TrainShard = train_shard,
    base_model: str | None = None,
    root: Path,
    lease_s: float = 60.0,
    poll_s: float = 1.0,
) -> None:
    """Run jobs until stopping() is true. A job that is running when it turns true still
    finishes. It never waits on a lock, so a signal handler may flip what stopping() reads."""
    while not stopping():
        try:
            result = run_once(
                ledger, worker_id, train=train, base_model=base_model, root=root, lease_s=lease_s
            )
        except Exception:
            log.exception("a job attempt raised; any job it claimed goes back in the queue")
            time.sleep(poll_s)
            continue
        if result is None:
            time.sleep(poll_s)
        elif result.accepted:
            log.info("job %d recorded version %d", result.job_id, result.version)
        else:
            log.info("job %d discarded: %s", result.job_id, result.reason)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", required=True, help="SQLite ledger file. The API server makes it, once its models have loaded")
    p.add_argument("--shards-root", default="shards")
    p.add_argument("--model", help="base model slug to train for (default: the ledger's first)")
    p.add_argument("--worker-id", default=f"trainer-{os.getpid()}")
    p.add_argument("--lease-s", type=lease, default=60.0,
                   help="how long a job stays claimed after a heartbeat (default: 60). There is one before "
                   "each batch of the base model's answers, each training step and the save. Give more "
                   "seconds than the slowest of these takes, or the lease runs out and the job starts over")
    p.add_argument("--poll-s", type=seconds, default=1.0)
    p.add_argument("--trainer", choices=("real", "fake"), default="real")
    p.add_argument("--fake-seconds", type=duration, default=0.0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    # An empty file would become a ledger with the default settings. The server's flags decide on them.
    if not Path(args.db).is_file() or os.path.getsize(args.db) == 0:
        p.error(
            f"no ledger at {args.db}. Start the API server on it first, and wait until it says that it is running: "
            f"python -m weightdb.api.server --db {args.db} --num-shards N"
        )
    train: TrainShard = (
        train_shard
        if args.trainer == "real"
        else functools.partial(fake_train_shard, seconds=args.fake_seconds)
    )
    root = Path(args.shards_root)
    try:
        ledger = SQLiteLedger(args.db, shard_root=root)
    except ValueError as e:
        p.error(str(e))
    with ledger:
        model = args.model or ledger.active_models[0]
        if model not in ledger.active_models:
            p.error(f"--model {model} is not active in {args.db}: {', '.join(ledger.active_models)}")
        if why := wrong_root(root, ledger):
            p.error(why)
        if args.trainer == "real":
            if why := no_gpu():
                log.warning(why)
            log.info("loading %s", model)
            load_base_model(model)
        log.info("worker %s training %s from %s", args.worker_id, model, args.db)
        log.info("shard files go to %s. The server has to read this folder", root.absolute())
        serve_jobs(
            ledger,
            args.worker_id,
            lambda: _stop_requested,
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
