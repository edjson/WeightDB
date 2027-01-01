"""Copy the facts of a ledger into a new one, with another number of shards or other base models.

    python -m weightdb.ledger.copy --db facts.sqlite --to facts8.sqlite --num-shards 8

A ledger keeps the number of shards and the models that it was made with. But a training goes through
every fact of its shard, so writes get slower as the facts grow, and only a new ledger can have more
shards. What is not given stays as it is in the old one.

The copy has every fact, live or ended, with its id and times. So an id still names the same fact, a
listing as of an earlier time has the same facts, and no new fact gets an id that was used before.
Shard versions and jobs are not copied. Every shard with a live fact is quarantined and waits for a
cold job, as after a delete: until the version from that job is live, questions are answered from the
facts in the ledger. Version numbers go on behind those of the old ledger. So no version that the old
ledger had trained by then ever answers, not even if the server is started on its shards folder by
mistake.

The old ledger is only read, as it is at one moment, so its server can go on running. What is written
to it later is not in the copy, and a fact that is deleted there later is still live in the copy. So
if the copy is to replace the old ledger, stop the server before you copy.

Start the server and the trainers on the copy with one new folder, the same for all, as --shards-root.
Never let both ledgers use one folder at the same time. From the copy on they hand out the same version
numbers, and so do two copies of one ledger. So trainings fail and start over, now and then the file of
one replaces the other's. The server and the trainers refuse a file that was trained on other facts than
their ledger lists for it (weightdb.shards), but not one that an older WeightDB has trained on facts with
the same ids.

--live-only leaves out the facts that were deleted or replaced by an update, so a listing as of an
earlier time lacks them. It is the one way to get their text out of a database. The old file still has
it, and so do the -wal file beside it and the shard versions that were trained on it, so delete those
files once the copy is in use. If the newest fact is one of them, a row without text keeps its id from
being used again.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
from collections.abc import Sequence
from pathlib import Path

from weightdb.ledger.sqlite import _SCHEMA_VERSION, SQLiteLedger
from weightdb.models import load_model_config
from weightdb.shards import shard_for
from weightdb.types import JobKind


def copy_ledger(
    old: str | os.PathLike[str],
    new: str | os.PathLike[str],
    *,
    num_shards: int | None = None,
    active_models: Sequence[str] | None = None,
    live_only: bool = False,
) -> None:
    """Write the facts of the ledger file `old` into a new ledger file, `new`. num_shards and
    active_models are those of `old` unless given. The file gets its name last, so a copy that was
    stopped never looks like a ledger without facts."""
    new = Path(new)
    source = sqlite3.connect(f"{Path(old).resolve().as_uri()}?mode=ro", uri=True)
    source.row_factory = sqlite3.Row
    # A name of its own, so that what a killed copy has left is never added to.
    fd, name = tempfile.mkstemp(prefix=f".{new.name}.", suffix=".tmp", dir=new.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        source.execute("BEGIN")  # the settings, the clock and the facts of one moment
        # The copy of a damaged file would look sound, and a deleted fact could be live again in it.
        [(found,)] = source.execute("PRAGMA integrity_check(1)").fetchall()
        if found != "ok":
            raise ValueError(f"{old} is damaged: {found.splitlines()[-1]}. Restore a backup, and copy that")
        if not source.execute("SELECT 1 FROM sqlite_schema WHERE name = 'meta'").fetchall():
            raise ValueError(f"{old} is no ledger, or its -wal file was left out when it was copied")
        meta = dict(source.execute("SELECT key, value FROM meta").fetchall())
        version = meta.get("schema_version")
        if version not in range(1, _SCHEMA_VERSION + 1):  # they all have the same facts table
            raise ValueError(f"{old} has ledger schema version {version}, not {_SCHEMA_VERSION}")
        with SQLiteLedger(
            tmp,
            num_shards=meta["num_shards"] if num_shards is None else num_shards,
            active_models=json.loads(meta["active_models"]) if active_models is None else active_models,
        ) as ledger:
            # replaced_by names a row that is copied later, and the old ledger has checked it. To defer
            # the check instead, SQLite would read all copied rows again at every insert.
            ledger._db.execute("PRAGMA foreign_keys = OFF")
            with ledger._write() as db:
                _copy_facts(source, db, ledger.num_shards, live_only)
                db.execute("UPDATE meta SET value = ? WHERE key = 'last_t'", (meta["last_t"],))
                # A shard file is found by its name alone. So no version gets the name of an old one.
                [(last,)] = source.execute("SELECT max(last_version) FROM shards").fetchall()
                db.execute("UPDATE shards SET last_version = ?", (last,))
                t = ledger._tick(db)  # later than every time in the old ledger
                used = db.execute("SELECT shard_id FROM facts WHERE deleted_at IS NULL GROUP BY shard_id")
                for (shard_id,) in used.fetchall():
                    db.execute("UPDATE shards SET quarantined = 1 WHERE shard_id = ?", (shard_id,))
                    ledger._queue(db, shard_id, JobKind.COLD, t)
            # Closing does this too, but says nothing if the disk is full.
            ledger._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        # SQLite would read an old -wal or -journal file into the copy.
        for taken in (new, Path(f"{new}-wal"), Path(f"{new}-journal")):
            if taken.exists():
                raise FileExistsError(f"{taken} exists already. Choose another name for the copy")
        tmp.chmod(Path(old).stat().st_mode & 0o777 | 0o200)  # those of the old file, and writable
        tmp.rename(new)
    finally:
        source.close()
        for suffix in ("", "-wal", "-shm"):
            Path(f"{tmp}{suffix}").unlink(missing_ok=True)


def _copy_facts(source: sqlite3.Connection, db: sqlite3.Connection, num_shards: int, live_only: bool) -> None:
    # The next fact gets the highest id plus 1, so the newest row always comes along.
    which = "deleted_at IS NULL OR id = (SELECT max(id) FROM facts)" if live_only else "TRUE"
    for row in source.execute(f"SELECT * FROM facts WHERE {which} ORDER BY id"):
        fact = dict(row)
        if live_only and fact["deleted_at"] is not None:  # keep its id alone, live at no time
            fact |= dict.fromkeys(("subject", "relation", "object", "subject_key", "relation_key"), "")
            fact["created_at"] = fact["deleted_at"]
        fact["shard_id"] = shard_for(fact["subject"], num_shards)
        db.execute(f"INSERT INTO facts ({', '.join(fact)}) VALUES (:{', :'.join(fact)})", fact)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", required=True,
                   help="SQLite ledger file to copy. It is only read and may be in use, but what is written "
                   "to it later is not in the copy: stop its server first if the copy is to replace it")
    p.add_argument("--to", required=True, help="the new ledger file; it must not exist yet")
    p.add_argument("--num-shards", type=int, help="shards per model (default: as in --db)")
    p.add_argument("--model", action="append",
                   help="active model slug; repeat for more, and name those to keep (default: as in --db)")
    p.add_argument("--live-only", action="store_true",
                   help="leave out the facts that were deleted or replaced. This is the one way to get their "
                   "text out of a database. The old files still have it, so delete them afterwards")
    args = p.parse_args(argv)
    for slug in args.model or ():
        try:
            load_model_config(slug)
        except (OSError, ValueError, KeyError) as e:
            p.error(f"--model {slug}: {e}")
        if args.model.count(slug) > 1:
            p.error(f"--model {slug} is given more than once, give each model once")
    if not Path(args.db).is_file():
        p.error(f"no ledger at {args.db}. Name the file that the server was started with")
    if not Path(args.to).parent.is_dir():
        p.error(f"--to {args.to}: there is no folder {Path(args.to).parent}")
    try:
        copy_ledger(
            args.db, args.to, num_shards=args.num_shards, active_models=args.model, live_only=args.live_only
        )
    except (OSError, ValueError, sqlite3.Error) as e:
        p.error(f"cannot copy {args.db} to {args.to}: {e}")
    with SQLiteLedger(args.to) as ledger:
        live, models = len(ledger.facts_as_of()), ", ".join(ledger.active_models)
        print(f"{args.to} has {live} live facts in {ledger.num_shards} shards for {models}.")
    print(
        f"Start the server and one trainer per model with --db {args.to} and one new folder, the same\n"
        "for all of them, as --shards-root.\n"
        "Until a shard is trained, its questions are answered from the facts in the ledger.\n"
        f"What was written to {args.db} after the copy began, a delete too, is not in the copy. If the copy\n"
        "is to replace it and its server was still running, stop that server and copy again."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
