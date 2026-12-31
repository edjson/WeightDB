"""Remove the shard files that a ledger does not need any more.

    python -m weightdb.train.prune --db facts.sqlite
    python -m weightdb.train.prune --db facts.sqlite --delete

Every version is a file, of 43 to 107 MiB for the four models that come with WeightDB, and nothing
else removes one that the ledger has recorded. Without --delete this command only lists what it would
remove. It can run beside the server and the trainers, for example every hour. It writes nothing to
the ledger, so it works on a full disk too, as long as the server or a trainer is running: SQLite
needs a little room to open a ledger that no other process has open.

For each model and shard it keeps

- the live version, and the one that is ready to go live,
- the newest one that was trained from scratch, because the next warm job starts from it,
- the one that a running job has saved but not recorded yet, and
- every version that was replaced less than --older-than-s ago, because a question that waits for
  its turn can still ask for it. If the file is gone, that question has to start over.

After a delete, the versions that were trained on the fact go once the rebuilt one has been live for
that long. The delete guarantee does not depend on it: the ledger never lets a version from before
the delete answer again, whether its file is there or not.

Several databases can use one folder, and a file's name does not say whose it is. So a file is only
removed if its digest (weightdb.shards.FACTS_DIGEST) and its kind, warm or cold, are those of the
training that this ledger lists for its version. A file that the ledger does not need but that does
not prove this is listed with the reason why it stays. No file from before the trainers wrote a digest
can prove it. If no other database uses the folder, remove the listed files by hand, and only those:
an old file that is still needed is not on the list.

A ledger and a copy of it hold the same facts under the same ids, so their files prove the same. Give
the copy a folder of its own, and an older backup of the ledger the files of its own time. In a shared
folder, this command can remove a file that only the other ledger still needs. That one then answers
for the shard from its facts. If no file of a version that was ever live there is left, its trainer
also refuses every insert and update of that shard, until one of the shard's facts is deleted. For the
same reason, do not run this command while a backup copies the ledger and the files.

A trainer that was killed during a save leaves a file whose name begins with a dot. This command does
not list it: once no trainer is running, you can remove it by hand. If it was killed just after the
save, the file has a normal name. The ledger forgets that version when the job is tried again, so the
file is only listed, although it can hold a fact that has been deleted since.

It exits 1 if it may not read or remove a file. It exits 2 and removes nothing if --db is no ledger,
or if the folder is most likely the wrong one, because it belongs to another database or has the file
of no live version.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path

from safetensors import SafetensorError

from weightdb.ledger import Ledger
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.shards import (
    FACTS_DIGEST, facts_digest, parse_shard_path, read_shard_metadata, shard_path, wrong_root,
)
from weightdb.types import Fact, Job


def unneeded(ledger: Ledger, base_model: str, root: Path, before: float) -> Iterator[tuple[Path, str | None]]:
    """The model's shard files that the ledger does not need, each with the reason why it has to stay
    all the same, or None if it can go. A version that was replaced after `before` counts as needed.

    What is not needed once never will be again: a version only goes live as the newest one, and warm
    jobs only move on to a newer start."""
    files = {}
    for path in (root / base_model).glob("shard_*_v*.safetensors"):
        with suppress(ValueError):  # not a shard file after all
            files[parse_shard_path(path)[1:]] = path
    # Only now, so that the ledger knows the attempt that saved each of them.
    with ledger.snapshot():
        recorded = [ledger.versions(base_model, shard_id) for shard_id in range(ledger.num_shards)]
        jobs = ledger.jobs(base_model=base_model)
    trained_by = {(job.shard_id, job.target_version): job for job in jobs}
    needed = {(job.shard_id, job.target_version) for job in jobs if job.finished_at is None}
    from_scratch = {job.id for job in jobs if job.base_version is None}
    for versions in recorded:
        keep = [v for v in versions if v.job_id in from_scratch][-1:]  # a running warm job's start, too
        # One that went live is replaced when a newer one goes live, any other when one is recorded.
        next_live = next_recorded = math.inf
        for v in reversed(versions):
            if (next_recorded if v.live_at is None else next_live) > before:
                keep.append(v)
            next_live = next_live if v.live_at is None else v.live_at
            next_recorded = v.created_at
        needed.update((v.shard_id, v.version) for v in keep)

    for (shard_id, version), path in sorted(files.items()):
        if (shard_id, version) in needed:
            continue
        job = trained_by.get((shard_id, version))
        if job is None:
            yield path, "the ledger knows no such version (another database's, or one never recorded)"
        else:
            yield path, unproven(path, job, ledger.facts_as_of(job.started_at, shard_id=shard_id))


def unproven(path: Path, job: Job, facts: list[Fact]) -> str | None:
    """Why the file does not prove that this job trained it on these facts, or None if it does. If there are
    no facts, another database's file can prove it just as well. Without that file, the other ledger answers
    for the shard, and no answer gets worse."""
    try:
        meta = read_shard_metadata(path)
    except (OSError, ValueError, SafetensorError) as e:
        return f"they cannot be read ({e})"
    if FACTS_DIGEST not in meta:
        return "they do not prove which facts they were trained on (older trainers wrote down only the ids)"
    if (meta[FACTS_DIGEST], meta["kind"]) != (facts_digest(facts), job.kind):
        return "they were trained on other facts than the ledger lists for their versions, or by another kind of job"
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", required=True, help="SQLite ledger file; it must exist")
    p.add_argument("--shards-root", default="shards",
                   help="the folder that the server and the trainers use. A copy of the ledger needs another "
                   "one: this command cannot tell the files of the two apart")
    p.add_argument("--model", help="base model slug (default: every active model)")
    p.add_argument("--older-than-s", type=float, default=600.0,
                   help="keep a version for this long after a newer one has replaced it (default 600)")
    p.add_argument("--delete", action="store_true", help="remove the files; without it they are only listed")
    args = p.parse_args()

    # An empty file would become a ledger with the default settings.
    if not Path(args.db).is_file() or Path(args.db).stat().st_size == 0:
        p.error(f"no ledger at {args.db}. Name the file that the server was started with")
    root = Path(args.shards_root)
    if not args.older_than_s >= 0:  # nan too
        p.error(f"--older-than-s must be 0 or more, got {args.older_than_s}")
    try:
        ledger = SQLiteLedger(args.db)
    except ValueError as e:
        p.error(str(e))
    with ledger:
        if args.model is not None and args.model not in ledger.active_models:
            p.error(f"--model {args.model} is not active in {args.db}: {', '.join(ledger.active_models)}")
        models = ledger.active_models if args.model is None else (args.model,)
        if why := wrong_root(root, ledger):  # the server and the trainer refuse such a folder too
            p.error(why)
        live = [(m, s.shard_id, s.live_version) for m in models for s in ledger.shard_states(m) if s.live_version]
        if live and not any(os.path.exists(shard_path(*v, root)) for v in live):
            p.error(f"found no file of a live version in {root.absolute()}. Name the server's with --shards-root")
        # Not ledger.now(), which is a write. The ledger's clock is never behind this one.
        before = time.time() - args.older_than_s
        total, stay, failed = 0.0, {}, False
        for model in models:
            for path, why in unneeded(ledger, model, root, before):
                try:
                    size = path.stat().st_size / 2**20
                    path.open("rb").close()  # whoever may not read a file cannot tell whether it can go
                    if why is None and args.delete:
                        path.unlink()
                except FileNotFoundError:  # its trainer or another run of this command was faster
                    continue
                except OSError as e:
                    print(f"could not {'remove' if args.delete else 'read'} {path}: {e.strerror}")
                    failed = True
                    continue
                if why is None:
                    print(f"{'removed' if args.delete else 'would remove'} {path} ({size:.1f} MiB)")
                    total += size
                else:
                    stay.setdefault(why, []).append(f"  {path} ({size:.1f} MiB)")
    for why, lines in stay.items():
        print(f"These stay, because {why}:", *lines, sep="\n")
    if stay:
        print(f"If {args.db} is the only database that uses this folder, you can remove them by hand.")
    print(f"{root.absolute()}: {total:.1f} MiB {'removed' if args.delete else 'to remove with --delete'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
