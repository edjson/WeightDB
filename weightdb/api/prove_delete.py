"""Proves a delete in a database that exists: the live version of the fact's shard has, bit for bit, the
weights that training without the fact gives.

    python -m weightdb.api.prove_delete --db facts.sqlite --fact 2

--fact is the id of the deleted fact. Once its shard is rebuilt, the command trains the live version again,
in a temporary folder, and compares every tensor of the two files and their metadata.

(a) The order. The ledger knows the moment whose facts a version was trained on. For the live version, and
    for each one that led to it, that moment must be after the delete. So none of them was given the row
    of the fact or one with an older value of it.
(b) The weights. The live version, trained again on its rows, must be the same in every tensor, bit for bit,
    and in its metadata. If it is a warm version, the one that it started from is trained again first, and
    then the warm one on top of that. Both must be the same.
(c) The control. The comparison must be able to fail. So the last version that was trained from scratch while
    the fact was live must differ from the one that was trained from scratch without it. If there is none, or
    its file is gone, one is trained now, with the deleted row put back.

The live check compares with a second ledger that never held the fact, and has to make up a row in its place
so that the others get the same ids. That is not needed here. The trainer never sees a ledger, only the base
model, the settings, the version to start from and the rows with their ids. A second ledger could only give
it the same rows.

It changes nothing in the database or in the folder of the shards, and can run beside the server and the
trainer. The proof is of the version that is live when it starts. It trains in a temporary folder,
prove-delete-..., and removes it at the end. If it is killed, remove that folder by hand: a control in it
holds the fact.

It needs what the trainer had: the same kind of card, the same PyTorch and transformers, the same
CUBLAS_WORKSPACE_CONFIG in the environment, the same WeightDB and the same model settings. Any other can give
other weights, and then a difference proves nothing, so prove a delete before you change one of them. It
also needs the memory of a trainer. If the card has no room for a second one, stop the trainer until this is
done. Its jobs wait.

What it does not show. A fact is trained into a shard of every active model, and this looks at one of them
(--model). The deleted row stays in the ledger. Older versions, trained on the fact, stay in their folder
until somebody removes them. What the other facts imply about the deleted one stays in the weights.

The report, <out>/<trainer>-<time>.json, names facts by their ids alone, so it can be handed on.

Exits 0 only if the weights are the same and the control differs. Exits 1 if one of the checks fails, and
also if a training does, for example for lack of memory, which says nothing about the delete. Exits 2 and says
why if there is nothing to prove.
"""

from __future__ import annotations

import argparse
import os
import signal
import sqlite3
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from safetensors import SafetensorError

from weightdb.api.delete_check import signals
from weightdb.api.live_check import _differ, _tensors, commit, save_report
from weightdb.ledger import Ledger
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.models import load_model_config
from weightdb.shards import DEFAULT_ROOT, FACT_IDS, FACTS_DIGEST, normalize_subject, read_shard_metadata, shard_path
from weightdb.train import TrainShard, train_shard
from weightdb.train.fake import fake_train_shard, is_stand_in
from weightdb.types import Fact, ShardVersion

STILL_THERE = "The shard has the weights of a training on the deleted fact, so the fact is still in them."
OTHER_FACTS = (
    "A shard file lists other facts than the ledger does for its version. Either --shards-root names the "
    "folder of another database, or the trainer was given the wrong facts."
)
CANNOT_TELL = (
    "This shows neither that the fact is gone nor that it is still in the weights. Another kind of card, "
    "another PyTorch or transformers, another CUBLAS_WORKSPACE_CONFIG, another WeightDB or other model "
    "settings can give other weights too, and a shard file does not record all of that. Run this where the "
    "trainer runs, with everything as it was then."
)


@dataclass(frozen=True, slots=True)
class Trained:
    """A version of a shard: what the trainer was given for it, and the file that it made."""

    version: ShardVersion
    started_from: int | None
    """The version whose weights it went on from. None: it began from scratch."""
    facts: list[Fact]
    tensors: dict[str, Any] | None = None
    metadata: dict[str, str] | None = None

    def read(self, root: Path) -> Trained:
        """With what its file in `root` holds. ValueError says why the file cannot be compared."""
        v = self.version
        path = shard_path(v.base_model, v.shard_id, v.version, root)
        try:
            tensors, metadata = _tensors(path), read_shard_metadata(path)
        except (OSError, ValueError, SafetensorError) as e:
            raise ValueError(
                f"cannot read version {v.version} from {path}: {e}. --shards-root has to name the folder "
                "that the server uses"
            ) from e
        was = metadata.get("revision")
        if was is not None and was != (now := load_model_config(v.base_model).revision):
            raise ValueError(
                f"version {v.version} was trained on revision {was} of the base model, and {v.base_model} is "
                f"now set to {now}, which gives other weights. Set the old revision again, or restart the "
                "server and the trainer and prove the delete once the shard has been rebuilt"
            )
        return replace(self, tensors=tensors, metadata=metadata)

    def again(self, train: TrainShard, root: Path) -> Trained:
        """The same training once more, into `root`, where the version that it starts from has to be."""
        v, start = self.version, self.started_from
        init_from = None if start is None else shard_path(v.base_model, v.shard_id, start, root)
        train(v.base_model, v.shard_id, self.facts, v.kind, version=v.version, init_from=init_from, root=root)
        return self.read(root)


def look_up(ledger: Ledger, fact_id: int, model: str) -> tuple[Fact, list[Trained], Trained | None]:
    """The deleted fact, the versions that led to its shard's live one, that one last, and the last version
    that was trained from scratch while the fact was live, if there is one. ValueError says why there is
    nothing to prove."""
    fact = ledger.get_fact(fact_id)
    if fact is None:
        raise ValueError(f"there is no fact {fact_id}")
    if fact.replaced_by is not None:
        raise ValueError(
            f"fact {fact_id} was not deleted. An update replaced it with fact {fact.replaced_by}, and an "
            "update leaves the old value in the weights that were trained on it. The delete of the new one "
            "takes both out of them, if nobody stored the old value again. So prove the delete of fact "
            f"{fact.replaced_by}"
        )
    if fact.deleted_at is None:
        raise ValueError(f"fact {fact_id} is live. Delete it, and prove that once its shard is rebuilt")
    if not fact.subject:  # weightdb.ledger.copy --live-only keeps the id of the newest fact without its text
        raise ValueError(
            f"this database is a copy that left out the text of fact {fact_id}, so its delete cannot be proven "
            "here. Prove it in the database that was copied"
        )
    # One read of the state is enough. All that comes after it is history, which no write changes.
    state = ledger.shard_state(model, fact.shard_id)
    if state.live_version is None and not state.quarantined:  # as in a copy of a ledger
        raise ValueError(
            f"nothing was trained on shard {fact.shard_id} of {model} in this database, so no weights hold "
            f"fact {fact_id}"
        )
    if state.live_snapshot_at is None or state.live_snapshot_at < fact.deleted_at:
        raise ValueError(
            f"shard {fact.shard_id} of {model} has no live version yet that was trained after fact "
            f"{fact_id} was deleted. Wait until the trainer has rebuilt it and the server has loaded it"
        )
    versions = {v.version: v for v in ledger.versions(model, fact.shard_id)}
    started_from = {job.id: job.base_version for job in ledger.jobs(base_model=model)}

    def trained(v: ShardVersion) -> Trained:
        facts = ledger.facts_as_of(v.snapshot_at, shard_id=v.shard_id)
        return Trained(v, started_from[v.job_id], facts)

    lineage, version = [], state.live_version
    while version is not None:
        lineage.insert(0, trained(versions[version]))
        version = lineage[0].started_from
    knew_it = [v for v in versions.values()
               if started_from[v.job_id] is None and fact.live_at(v.snapshot_at)]
    old = trained(knew_it[-1]) if knew_it else None
    for other in (f for t in lineage for f in t.facts):
        if other.id != fact_id and _statement(other) == _statement(fact):
            raise ValueError(
                f"fact {fact_id} is stored again, as fact {other.id}, and the live version was trained on "
                f"that. Prove the delete of fact {other.id} instead"
            )
    return fact, lineage, old


def _statement(f: Fact) -> list[str]:
    return [normalize_subject(part) for part in (f.subject, f.relation, f.object)]


def prove(fact: Fact, lineage: Sequence[Trained], old: Trained | None, train: TrainShard) -> dict[str, Any]:
    """Trains the versions of `lineage` again and compares each with its file. The first of them was trained
    from scratch. It is compared with the control as well: with `old`, or one trained now if that is None."""

    def compare(a: Trained, b: Trained) -> dict[str, int]:
        names = a.tensors.keys() | b.tensors.keys()
        return {"tensors": len(names), "differ": len(_differ(a.tensors, b.tensors))}

    versions, first = [], lineage[0]
    # The control's weights hold the deleted fact, so a signal must not leave the folder behind.
    with tempfile.TemporaryDirectory(prefix="prove-delete-") as work, signals.raising():
        for t in lineage:
            print(f"training version {t.version.version} again", file=sys.stderr, flush=True)
            again = t.again(train, Path(work, "shards"))
            # An older WeightDB may have written fewer entries. One that is missing cannot hold the fact.
            other = sorted(k for k, value in t.metadata.items() if value != again.metadata.get(k))
            versions.append({
                "version": t.version.version, "started_from": t.started_from,
                "facts": [f.id for f in t.facts], **compare(t, again), "metadata_that_differs": other,
            })
        if old is not None:
            what, control = f"version {old.version.version}, trained while the fact was live", old
        else:
            what = f"version {first.version.version}, trained now with the fact put back"
            print(f"training the control: {what}", file=sys.stderr, flush=True)
            put_back = replace(first, facts=sorted([*first.facts, fact], key=lambda f: f.id))
            control = put_back.again(train, Path(work, "control"))
    return {
        "versions": versions,
        "control": {"what": what, "facts": [f.id for f in control.facts], **compare(first, control)},
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", type=Path, required=True, help="SQLite ledger file; it must exist")
    p.add_argument("--fact", type=int, required=True, help="id of the deleted fact")
    p.add_argument("--model", help="base model slug whose shard to look at (default: the ledger's first)")
    p.add_argument("--shards-root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--trainer", choices=("real", "fake"), default="real",
                   help="the one that trained the shards. fake: the stand-in, whose files hold no weights")
    p.add_argument("--out", type=Path, default=Path("runs/prove_delete"), help="folder for the report")
    args = p.parse_args(argv)
    start = time.perf_counter()
    if not args.db.is_file() or not args.db.stat().st_size:
        p.error(f"no ledger at {args.db}")
    try:
        with SQLiteLedger(args.db) as ledger:
            model = args.model or ledger.active_models[0]
            others = [slug for slug in ledger.active_models if slug != model]
            fact, lineage, old = look_up(ledger, args.fact, model)
        lineage = [t.read(args.shards_root) for t in lineage]
        if args.trainer == "real" and any(is_stand_in(t.tensors) for t in lineage):
            p.error(
                "the stand-in trainer made these shard files, and they hold no weights. Add --trainer fake to "
                "try the proof on them. Only the files of the real trainer can show that weights forgot a fact"
            )
        args.out.mkdir(parents=True, exist_ok=True)
        if not os.access(args.out, os.W_OK | os.X_OK):
            p.error(f"cannot write to {args.out}")
    except sqlite3.Error as e:
        p.error(f"{args.db}: {e}")
    except (OSError, ValueError) as e:
        p.error(str(e))
    try:
        old = old and old.read(args.shards_root)
    except ValueError:
        old = None  # its file is gone, or of another base model

    signals.listen()
    if signal.getsignal(signal.SIGHUP) is signal.SIG_DFL:  # a terminal that is closed, but not under nohup
        signal.signal(signal.SIGHUP, signals._on)
    proof = prove(fact, lineage, old, train_shard if args.trainer == "real" else fake_train_shard)
    versions, control = proof["versions"], proof["control"]
    checks = {
        "by the ledger, every training that led to the live version began after the delete":
            all(t.version.snapshot_at > fact.deleted_at for t in lineage),
        "trained again, every tensor is the same, bit for bit":
            all(v["differ"] == 0 for v in versions),
        "trained again, the metadata is the same": not any(v["metadata_that_differs"] for v in versions),
        "the control, trained on the deleted fact, is not the same, so the comparison can tell":
            control["differ"] > 0,
    }
    ok, note, environment = all(checks.values()), None, {}
    if any(v["differ"] for v in versions):
        if control["differ"] == 0:
            note = STILL_THERE
        elif any({FACT_IDS, FACTS_DIGEST} & set(v["metadata_that_differs"]) for v in versions):
            note = OTHER_FACTS
        else:
            note = CANNOT_TELL
    if args.trainer == "real":
        import transformers

        from weightdb.train.smoke import describe_environment  # loads PyTorch

        environment = {**describe_environment(), "transformers": transformers.__version__}
        environment["CUBLAS_WORKSPACE_CONFIG"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    seconds = round(time.perf_counter() - start, 1)

    print(f"fact {fact.id}, deleted from shard {fact.shard_id} of {model}")
    if others:
        print(f"not looked at: {', '.join(others)}. Run this with --model for each of them too")
    for v in versions:
        how = "from scratch" if v["started_from"] is None else f"on top of version {v['started_from']}"
        other = "".join(f", {k} in the metadata too" for k in v["metadata_that_differs"])
        print(f"version {v['version']}, trained {how} on {len(v['facts'])} facts: "
              f"{v['differ']} of {v['tensors']} tensors differ{other}")
    print(f"control, {control['what']}: {control['differ']} of {control['tensors']} tensors differ")
    if environment:
        print(f"PyTorch {environment['torch']} on {environment.get('gpu_name', 'the CPU')}")
    for name, holds in checks.items():
        print(f"{'PASS' if holds else 'FAIL'} {name}")
    if note:
        print(note)
    wrote = save_report(args.out, args.trainer, {
        "trainer": args.trainer, "model": model, "other_models": others, "commit": commit(), "ok": ok,
        "checks": checks, "note": note, "fact": fact.id, "deleted_at": fact.deleted_at,
        "shard": fact.shard_id, **proof, "environment": environment, "seconds": seconds,
    })
    passed = f"{sum(checks.values())} of {len(checks)} checks passed in {seconds} s"
    print(f"{'PASS' if ok else 'FAIL'}: {passed}, wrote {wrote}")
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
