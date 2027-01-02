"""GET /health: whether something keeps the server from its work, for a monitor to ask.

200 if it finds nothing. 503 if it does, and `problems` says what: the ledger cannot be read, its
file is no longer the one that the server opened, its disk takes no writes, the folder of the shards
cannot be found, a trained version's file is not in it, the thread that makes new versions live has
ended, or a disk is nearly full. On a
full disk every write fails, and so does every question, because it stores a clock tick in the
ledger. So a disk counts as a problem while there is still some room.

The route itself stores nothing in the ledger, so it answers even then. It looks on a thread of its
own and gives up after LOOK_S seconds, so neither the questions in line nor a locked ledger hold it
up. It says nothing about any fact. GET /state shows the jobs that keep failing. A version that
is there and cannot be loaded is no problem here either: the log says why it cannot.
"""

# No `from __future__ import annotations`: FastAPI reads the endpoint's annotations.

import asyncio
import os
import shutil
import tempfile
import threading
from concurrent.futures import Future
from pathlib import Path

from fastapi import FastAPI, Response

from weightdb.api.schemas import HealthOut
from weightdb.ledger import Ledger
from weightdb.serve.swap import SwapWatcher

LOOK_S = 5.0


def add_health(
    app: FastAPI, ledger: Ledger, db: Path, shards_root: Path, watcher: SwapWatcher, *, min_free_mib: int = 512
) -> None:
    """Serve GET /health on a server that has `db` open as its ledger and `shards_root` as its shards.

    min_free_mib: less free space than this is a problem. A shard file has up to 107 MiB."""
    opened = _file_id(db)
    looking: Future[HealthOut] | None = None

    def look() -> HealthOut:
        problems, free = [], {}
        try:  # by a read that stores nothing
            live = any(s.live_version is not None for m in ledger.active_models for s in ledger.shard_states(m))
        except Exception as e:
            problems.append(f"the ledger cannot be read ({type(e).__name__})")
        else:
            if live and not os.path.isdir(shards_root):
                problems.append("the folder of the shards cannot be found")
        if _file_id(db) != opened:
            problems.append("the ledger's file was moved, deleted or replaced, so new writes can be lost")
        try:
            tempfile.TemporaryFile(dir=db.resolve().parent).close()  # what a disk that turned read-only refuses
        except OSError as e:
            problems.append(f"the disk of the ledger takes no writes ({e.strerror})")
        if not watcher.running:
            problems.append("the swap watcher has stopped, so no new shard version goes live")
        if watcher.missing:
            problems.append(
                f"{len(watcher.missing)} trained shard versions cannot go live, because their files are not in "
                "the server's shard folder. The trainer may write to another one"
            )
        for name, path in (("ledger", db), ("shards", shards_root)):
            try:
                free[name] = _free_mib(path)
            except OSError as e:
                problems.append(f"the disk of the {name} cannot be read ({type(e).__name__})")
            else:
                if free[name] < min_free_mib:
                    problems.append(f"the disk of the {name} has only {free[name]} MiB left")
        return HealthOut(ok=not problems, problems=problems, free_mib=free)

    def report(looking: Future[HealthOut]) -> None:
        try:
            looking.set_result(look())
        except Exception as e:
            looking.set_exception(e)

    @app.get("/health")
    async def health(response: Response) -> HealthOut:
        nonlocal looking
        if looking is None or looking.done():  # else wait for the look that is under way
            new: Future[HealthOut] = Future()
            # A daemon: a look can hang on a dead disk, and the end of the program must not wait for it.
            threading.Thread(target=report, args=(new,), name="health", daemon=True).start()
            looking = new  # only now: if no thread could start, the next request tries again
        found = asyncio.wrap_future(looking)
        await asyncio.wait((found,), timeout=LOOK_S)
        if found.done():
            out = found.result()
        else:
            problem = f"the ledger or a disk gave no answer in {LOOK_S:g} seconds"
            out = HealthOut(ok=False, problems=[problem], free_mib={})
        response.status_code = 200 if out.ok else 503
        return out


def _file_id(path: Path) -> tuple[int, int] | None:
    try:
        found = path.stat()
    except OSError:
        return None
    return found.st_dev, found.st_ino


def _free_mib(path: Path) -> int:
    """Free space on the disk of `path`, or of its closest folder that exists."""
    try:
        return shutil.disk_usage(path).free // 2**20
    except FileNotFoundError:
        if path == path.parent:
            raise
        return _free_mib(path.parent)
