"""Have shards trained from scratch again, from the facts in the ledger.

    python -m weightdb.train.rebuild --db facts.sqlite --lost
    python -m weightdb.train.rebuild --db facts.sqlite --all
    python -m weightdb.train.rebuild --db facts.sqlite --shard 2 --quarantine

A write queues the training it needs. This command is for a shard that needs a new version
though no fact changed: its file was lost or damaged, the ledger was restored without the shard
files, the [train] settings are new, or its version answers badly.

It only queues the jobs (Ledger.queue_rebuild), and can do that while the server and the trainers
run. A trainer for the model does them, now or once it is started, in the order that
weightdb.ledger describes. After --all, a later write may have to wait for all of them. If its shard
still waits for its own rebuild, it is trained with that one.

After a change of the settings, restart the trainer first: it reads them when it starts. Every
job uses the same seed, so the same facts and settings give the same weights again on the same
kind of card. If a version that was trained from scratch answers badly, a rebuild alone does not
help.

It exits 2 and queues nothing if --db does not exist or is empty, if the ledger has no such model
or shard, if --shard or --all finds that no fact was ever written there, so that there is nothing
to train, or if --lost finds no readable file with the name of any version in the ledger, and so
was most likely given the wrong folder. A file of another database counts as lost. A shard whose
facts were all deleted can be rebuilt, because the server still loads its live version.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from weightdb.ledger import Ledger, enough_held
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.shards import other_facts, read_shard_metadata, shard_path
from weightdb.types import ShardVersion


def needed_versions(ledger: Ledger, base_model: str) -> list[ShardVersion]:
    """The versions whose files the model's shards still need: the live ones, those that are ready
    to go live, and those that the next warm jobs would start from. A quarantined shard answers
    nothing and is trained from scratch in any case, so it needs only the one that is ready."""
    states = ledger.shard_states(base_model)
    recorded = [ledger.versions(base_model, state.shard_id) for state in states]
    # Read after the versions, so that the job of each is there.
    from_scratch = {job.id for job in ledger.jobs(base_model=base_model) if job.base_version is None}
    needed = []
    for state, versions in zip(states, recorded):
        if state.quarantined:
            needed += [v for v in versions if v.version == state.ready_version]
            continue
        start = next((v for v in reversed(versions) if v.job_id in from_scratch), None)
        if start is not None:
            facts = ledger.facts_as_of(shard_id=state.shard_id)
            if not enough_held(sum(f.created_at <= start.snapshot_at for f in facts), len(facts)):
                start = None  # the next warm job starts from a fresh LoRA
        in_service = state.live_version, state.ready_version
        needed += [v for v in versions if v.version in in_service or v is start]
    return needed


def unreadable(version: ShardVersion, root: Path, ledger: Ledger) -> str | None:
    """The version's file and why its header cannot be read, names another version or belongs to
    another database, or None."""
    path = shard_path(version.base_model, version.shard_id, version.version, root)
    try:
        path.open("rb").close()  # safetensors would call a file missing that it may not open
        meta = read_shard_metadata(path)
    except Exception as e:
        return f"{path}: {getattr(e, 'strerror', None) or e}"
    if any(meta.get(key) != str(getattr(version, key)) for key in ("base_model", "shard_id", "version")):
        return f"{path}: it is the file of another version"
    return other_facts(path, ledger, meta)


def holds_any_version(root: Path, ledger: Ledger) -> bool:
    """Whether `root` has a readable file of any version that the ledger ever recorded."""
    return any(
        unreadable(version, root, ledger) is None
        for model in ledger.active_models
        for shard_id in range(ledger.num_shards)
        for version in ledger.versions(model, shard_id)
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", required=True, help="SQLite ledger file; it must exist")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--shard", type=int, action="append", metavar="N", help="this shard; repeat for more")
    which.add_argument("--lost", action="store_true",
                       help="every shard that needs a file which is missing in --shards-root or cannot be "
                       "read. Only the start of a file is read, so damaged weights are not found: name "
                       "such a shard with --shard")
    which.add_argument("--all", action="store_true", help="every shard that a fact was ever written to")
    p.add_argument("--model", help="base model slug (default: every active model)")
    p.add_argument("--shards-root", default="shards", help="where --lost looks for the files")
    p.add_argument("--quarantine", action="store_true",
                   help="take the shard out of service until its rebuild is live, as a delete does: "
                   "questions are then answered from the facts in the ledger. For a version that answers "
                   "badly or cannot be loaded. If a training of the shard is running, it is thrown away")
    args = p.parse_args()

    # An empty file would become a ledger with the default settings.
    if not Path(args.db).is_file() or Path(args.db).stat().st_size == 0:
        p.error(f"no ledger at {args.db}. Name the file that the server was started with")
    try:
        ledger = SQLiteLedger(args.db)
    except ValueError as e:
        p.error(str(e))
    with ledger:
        if args.model is not None and args.model not in ledger.active_models:
            p.error(f"--model {args.model} is not active in {args.db}: {', '.join(ledger.active_models)}")
        models = ledger.active_models if args.model is None else (args.model,)
        written = [s.shard_id for s in ledger.shard_states(models[0]) if s.last_write_at is not None]
        if args.lost:
            root = Path(args.shards_root).resolve()
            needed = [v for model in models for v in needed_versions(ledger, model)]
            lost = {v: why for v in needed if (why := unreadable(v, root, ledger)) is not None}
            if lost and not holds_any_version(root, ledger):
                p.error(
                    f"{root} has no readable file of any version in {args.db}. That is most likely the wrong "
                    "folder, so nothing was queued. Name the right one with --shards-root, or use --all if "
                    f"the files are gone. The first that is needed: {next(iter(lost.values()))}"
                )
            print(*lost.values(), f"{root}: {len(lost)} of {len(needed)} needed files are lost", sep="\n")
            states = [state for model in models for state in ledger.shard_states(model)]
            if waiting := sum(state.quarantined for state in states):  # needed_versions leaves theirs out
                print(f"{waiting} of {len(states)} shards are out of service until their rebuild is live")
            chosen = [(v.base_model, v.shard_id) for v in lost]
        elif args.all:
            if not written:
                p.error(f"no fact was ever written to {args.db}, so nothing can be trained")
            chosen = [(model, shard_id) for model in models for shard_id in written]
        else:
            for shard_id in args.shard:
                if not 0 <= shard_id < ledger.num_shards:
                    p.error(f"--shard {shard_id}: {args.db} has shards 0 to {ledger.num_shards - 1}")
                if shard_id not in written:
                    p.error(f"--shard {shard_id}: no fact was ever written to it, so nothing can be trained")
            chosen = [(model, shard_id) for model in models for shard_id in args.shard]

        for model, shard_id in sorted(set(chosen)):
            ledger.queue_rebuild(model, shard_id, quarantine=args.quarantine)
            print(f"{model} shard {shard_id}: {'quarantined, ' if args.quarantine else ''}rebuild queued")
    if chosen:
        print("A trainer for each model has to run to do them (python -m weightdb.train.worker)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
