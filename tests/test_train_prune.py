"""The prune command: which shard files go, which stay, and what it refuses."""

import json
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.serve.fake import swap_in_ready
from weightdb.shards import FACT_IDS, FACTS_DIGEST, facts_digest, read_shard_metadata, save_shard, shard_path
from weightdb.train import prune
from weightdb.train.fake import fake_train_shard, trained_fact_ids
from weightdb.train.runner import run_once
from weightdb.types import JobKind, JobState

MODEL = "model-a"
ROOT = Path("shards")
GRACE_S = 600  # the default of --older-than-s


@pytest.fixture
def ledger(tmp_path, monkeypatch, clock):
    """facts.sqlite in the current directory, with one shard. The command reads the same clock."""
    monkeypatch.chdir(tmp_path)
    # Not time.time itself: a ledger whose clock is time.time counts real seconds too (ledger.Timestamps).
    monkeypatch.setattr(prune, "time", SimpleNamespace(time=clock))
    with SQLiteLedger("facts.sqlite", num_shards=1, active_models=[MODEL], clock=clock) as ledger:
        yield ledger


@pytest.fixture
def run(monkeypatch, capsys):
    """Runs the command on facts.sqlite. Returns its exit code and the lines that it printed."""

    def run(*args, db="facts.sqlite"):
        monkeypatch.setattr(sys, "argv", ["prune", "--db", db, *args])
        try:
            code = prune.main()
        except SystemExit as e:
            code = e.code
        return code, "".join(capsys.readouterr()).splitlines()

    return run


def write(ledger, facts=1, swap=True):
    """Insert facts and train them. Returns the new version. It is trained from scratch if the last one
    that was holds less than half of the facts."""
    for _ in range(facts):
        ledger.insert_fact("Ada", f"relation {len(ledger.facts_as_of())}", "value")
    result = run_once(ledger, "w", train=fake_train_shard, root=ROOT)
    if swap:
        swap_in_ready(ledger)
    return result.version


def file(version, model=MODEL, shard=0):
    return shard_path(model, shard, version, ROOT)


def files(model=MODEL, shard=0):
    """The versions that have a file."""
    return [version for version in range(1, 100) if file(version, model, shard).exists()]


def save_again(path, meta, mib=0):
    """Put a file of this size with this metadata in the place of another one."""
    path.unlink()
    save_shard(path, {"w": np.zeros(mib * 2**20, dtype=np.uint8)}, meta)


def test_only_versions_that_nothing_needs_are_removed(ledger, run, clock):
    assert write(ledger, facts=9) == 1
    assert [write(ledger) for _ in range(4)] == [2, 3, 4, 5]
    assert write(ledger, swap=False) == 6
    ledger.insert_fact("Ada", "occupation", "mathematician")
    job = ledger.claim_job("w", lease_s=2 * GRACE_S)
    assert (job.base_version, job.target_version) == (1, 7)
    fake_train_shard(MODEL, 0, ledger.facts_as_of(), job.kind, version=7, init_from=file(1), root=ROOT)
    clock.advance(GRACE_S + 1)

    for version in 2, 3, 4:
        save_again(file(version), read_shard_metadata(file(version)), mib=version)

    assert run() == (0, [
        f"would remove {file(2)} (2.0 MiB)",
        f"would remove {file(3)} (3.0 MiB)",
        f"would remove {file(4)} (4.0 MiB)",
        f"{Path.cwd() / ROOT}: 9.0 MiB to remove with --delete",
    ])
    assert files() == [1, 2, 3, 4, 5, 6, 7]
    assert run("--delete") == (0, [
        f"removed {file(2)} (2.0 MiB)",
        f"removed {file(3)} (3.0 MiB)",
        f"removed {file(4)} (4.0 MiB)",
        f"{Path.cwd() / ROOT}: 9.0 MiB removed",
    ])
    assert files() == [1, 5, 6, 7]


@pytest.mark.parametrize("swap", [True, False], ids=["live", "only ready"])
def test_a_version_stays_for_some_time_after_a_newer_one_replaced_it(ledger, run, clock, swap):
    write(ledger, facts=9)
    write(ledger, swap=swap)
    clock.advance(5 * GRACE_S)  # version 2 is old, but in use
    write(ledger, swap=swap)
    clock.advance(GRACE_S - 1)
    assert run("--delete")[0] == 0 and files() == [1, 2, 3]
    clock.advance(2)
    assert run("--delete", "--older-than-s", str(5 * GRACE_S))[0] == 0 and files() == [1, 2, 3]
    assert run("--delete")[0] == 0 and files() == [1, 3]


def test_a_live_version_is_in_use_until_the_next_one_is_live_too(ledger, run, clock):
    write(ledger, facts=9)
    write(ledger)
    write(ledger, swap=False)
    clock.advance(GRACE_S + 1)
    swap_in_ready(ledger)
    assert run("--delete")[0] == 0 and files() == [1, 2, 3]
    clock.advance(GRACE_S + 1)
    assert run("--delete")[0] == 0 and files() == [1, 3]


def test_after_a_delete_no_file_of_the_fact_outlives_the_rebuilt_version_for_long(ledger, run, clock):
    gone = ledger.insert_fact("Ada", "birthplace", "London")
    write(ledger, facts=9)
    write(ledger)
    write(ledger, swap=False)
    ledger.delete_fact(gone.id)
    clock.advance(GRACE_S + 1)
    assert run("--delete")[0] == 0 and 2 in files()  # nothing has replaced it yet
    assert run_once(ledger, "w", train=fake_train_shard, root=ROOT).version == 4
    swap_in_ready(ledger)
    clock.advance(GRACE_S + 1)
    assert run("--delete")[0] == 0 and files() == [4]
    assert gone.id not in trained_fact_ids(file(4))


@pytest.mark.parametrize("ends", ["stopped by a delete", "merged into a newer job"])
def test_a_file_that_was_saved_but_never_recorded_goes_once_its_job_is_over(ledger, run, clock, ends):
    """The trainer was killed between the two, or it could not remove the file itself."""
    fact = ledger.insert_fact("Ada", "birthplace", "London")
    job = ledger.claim_job("w", lease_s=60)
    fake_train_shard(MODEL, 0, [fact], job.kind, version=job.target_version, root=ROOT)
    if ends == "stopped by a delete":
        ledger.delete_fact(fact.id)
        assert not ledger.renew_lease(job)
    else:
        ledger.insert_fact("Ada", "occupation", "mathematician")
        clock.advance(61)
        assert ledger.claim_job("w").target_version == 2  # puts the job of the dead trainer aside first
    [over] = [job for job in ledger.jobs() if job.finished_at is not None]
    assert over.state is (JobState.DISCARDED if ends == "stopped by a delete" else JobState.FAILED)
    assert run("--delete")[0] == 0 and files() == []


@pytest.mark.parametrize("what, why", [
    ("no digest", "they do not prove which facts they were trained on"),
    ("other facts", "they were trained on other facts than the ledger lists"),
    ("another kind of job", "they were trained on other facts than the ledger lists"),
    ("damaged", "they cannot be read"),
    ("another program's", "they cannot be read"),
    ("unknown version", "the ledger knows no such version"),
])
def test_a_file_stays_and_is_listed_apart_if_nothing_proves_whose_it_is(ledger, run, clock, what, why):
    write(ledger, facts=9)
    write(ledger)
    write(ledger)
    clock.advance(GRACE_S + 1)
    odd, meta = file(2), read_shard_metadata(file(2))
    if what == "no digest":  # as older trainers wrote it: the right ids, which another database can have too
        del meta[FACTS_DIGEST]
        save_again(odd, meta | {FACT_IDS: json.dumps(trained_fact_ids(odd))})
    elif what == "other facts":
        save_again(odd, meta | {FACTS_DIGEST: facts_digest([])})
    elif what == "another kind of job":  # as in a copy of the ledger that got the same facts by other writes
        save_again(odd, meta | {"kind": "cold"})
    elif what == "another program's":
        save_file({"w": np.zeros(2**18, dtype=np.float32)}, odd)  # 1 MiB
    elif what == "damaged":
        odd.write_bytes(b"half a file")
    else:
        odd.unlink()
        odd = fake_train_shard(MODEL, 0, [], JobKind.WARM, version=9, root=ROOT).path
    code, printed = run("--delete")
    assert code == 0 and odd.exists()
    assert printed[0].startswith(f"These stay, because {why}")
    assert printed[1:] == [
        f"  {odd} ({odd.stat().st_size / 2**20:.1f} MiB)",
        "If facts.sqlite is the only database that uses this folder, you can remove them by hand.",
        f"{Path.cwd() / ROOT}: 0.0 MiB removed",
    ]


def test_two_databases_in_one_folder_lose_no_file_that_they_need(ledger, run, clock):
    def next_free(database, facts=1):
        while True:
            try:
                return write(database, facts)
            except FileExistsError:  # the other one has this number, and the job is tried again
                clock.advance(GRACE_S)
                facts = 0

    with SQLiteLedger("other.sqlite", num_shards=1, active_models=[MODEL], clock=clock) as other:
        assert (next_free(ledger, facts=9), next_free(other, facts=2)) == (1, 2)
        assert [next_free(ledger) for _ in range(4)] == [3, 4, 5, 6]
        clock.advance(GRACE_S + 1)
        assert run("--delete")[0] == 0 and files() == [1, 2, 6]
        assert next_free(other) == 3  # a number that the first database has used, too
        for db in "facts.sqlite", "other.sqlite":
            assert run("--delete", db=db)[0] == 0 and files() == [1, 2, 3, 6]


def test_a_version_that_is_saved_while_the_command_runs_is_not_listed(ledger, run, monkeypatch):
    """If the ledger were asked before the files are listed, it would not know such a version."""
    write(ledger, facts=9)
    snapshot = SQLiteLedger.snapshot

    @contextmanager
    def between_two_trainings(asked):
        monkeypatch.setattr(SQLiteLedger, "snapshot", snapshot)
        write(ledger)
        with asked.snapshot():
            yield
        write(ledger)

    monkeypatch.setattr(SQLiteLedger, "snapshot", between_two_trainings)
    assert run() == (0, [f"{Path.cwd() / ROOT}: 0.0 MiB to remove with --delete"])
    assert files() == [1, 2, 3]


def test_other_files_in_the_folder_are_left_alone(ledger, run):
    write(ledger, facts=9)
    names = ".shard_000_v2.safetensors.123.tmp", ".tmpAbCdEf", "shard_0_v2.safetensors", "shard_000_v2.txt"
    for name in names:
        file(1).with_name(name).touch()
    assert run("--delete") == (0, [f"{Path.cwd() / ROOT}: 0.0 MiB removed"])
    assert all(file(1).with_name(name).exists() for name in names)


def test_each_shard_of_the_named_model_keeps_its_own_versions(ledger, run, clock):
    """Bob is in shard 0 and Ada in shard 1, and model-c starts to train later than model-b. So a version
    number stands for other facts in each of the four."""
    models = "model-b", "model-c"

    def left():
        return [files(model, shard) for model in models for shard in (0, 1)]

    with SQLiteLedger("four.sqlite", num_shards=2, active_models=models, clock=clock) as four:
        for n, subjects in enumerate([("Ada", "Bob") * 3, ("Ada", "Bob"), ("Ada", "Bob"), ("Ada",)]):
            for i, subject in enumerate(subjects):
                four.insert_fact(subject, f"relation {n}.{i}", "value")
            for model in models if n else models[:1]:
                while run_once(four, "w", base_model=model, train=fake_train_shard, root=ROOT):
                    swap_in_ready(four)
    clock.advance(GRACE_S + 1)
    assert left() == [[1, 2, 3], [1, 2, 3, 4], [1, 2], [1, 2, 3]]
    assert run("--delete", "--model", "model-b", db="four.sqlite")[0] == 0
    assert left() == [[1, 3], [1, 4], [1, 2], [1, 2, 3]]
    assert run("--delete", db="four.sqlite")[0] == 0
    assert left() == [[1, 3], [1, 4], [1, 2], [1, 3]]


def test_a_file_that_cannot_be_removed_does_not_keep_the_others(ledger, run, clock, monkeypatch):
    write(ledger, facts=9)
    assert [write(ledger) for _ in range(4)] == [2, 3, 4, 5]
    save_again(file(2), read_shard_metadata(file(2)), mib=2)
    clock.advance(GRACE_S + 1)
    unlink = Path.unlink

    def refuse_one(path, missing_ok=False):
        if path == file(2):
            raise PermissionError(13, "Permission denied", str(path))
        unlink(path, missing_ok)
        if path == file(3):
            unlink(file(4))  # as another run of this command would

    monkeypatch.setattr(Path, "unlink", refuse_one)
    code, printed = run("--delete")
    assert code == 1 and files() == [1, 2, 5]
    assert printed == [
        f"could not remove {file(2)}: Permission denied",
        f"removed {file(3)} (0.0 MiB)",
        f"{Path.cwd() / ROOT}: 0.0 MiB removed",
    ]


def test_a_file_that_may_not_be_read_is_a_failure(ledger, run, clock, monkeypatch):
    """Only the trainer's own user may read shard files, so another one could remove nothing."""
    write(ledger, facts=9)
    write(ledger)
    write(ledger)
    clock.advance(GRACE_S + 1)

    def refuse(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(Path, "open", refuse)
    for args, done, total in ((), "read", "to remove with --delete"), (["--delete"], "remove", "removed"):
        assert run(*args) == (
            1, [f"could not {done} {file(2)}: Permission denied", f"{Path.cwd() / ROOT}: 0.0 MiB {total}"]
        )
    assert files() == [1, 2, 3]


def test_it_writes_nothing_to_the_ledger(ledger, run, clock, monkeypatch):
    """On a full disk every write fails, and that is when this command is needed most."""
    write(ledger, facts=9)
    write(ledger)
    write(ledger)
    clock.advance(GRACE_S + 1)

    def full(ledger, db):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(SQLiteLedger, "_tick", full)
    assert run("--delete")[0] == 0 and files() == [1, 3]


@pytest.mark.parametrize("args, db, why", [
    ((), "fact.sqlite", "no ledger at fact.sqlite"),
    ((), "empty.sqlite", "no ledger at empty.sqlite"),
    ((), "newer.sqlite", "newer.sqlite has ledger schema version 3, not 2"),
    (("--shards-root", "shard"), "facts.sqlite", "found no file of a live version in "),
    (("--model", "model-b"), "facts.sqlite", "--model model-b is not active in facts.sqlite: model-a"),
    (("--older-than-s", "-1"), "facts.sqlite", "--older-than-s must be 0 or more, got -1.0"),
    (("--older-than-s", "nan"), "facts.sqlite", "--older-than-s must be 0 or more, got nan"),
])
def test_it_refuses_what_it_cannot_use(ledger, run, args, db, why):
    write(ledger)
    Path("empty.sqlite").touch()
    SQLiteLedger("newer.sqlite").close()
    with sqlite3.connect("newer.sqlite") as newer:
        newer.execute("UPDATE meta SET value = 3 WHERE key = 'schema_version'")
    code, printed = run("--delete", *args, db=db)
    assert code == 2 and why in printed[-1]
    assert not Path("fact.sqlite").exists() and Path("empty.sqlite").stat().st_size == 0


def test_it_refuses_the_folder_of_another_database(ledger, run, clock):
    write(ledger)
    with SQLiteLedger("other.sqlite", num_shards=1, active_models=[MODEL], clock=clock) as other:
        other.insert_fact("Bob", "born in", "Rome")
        run_once(other, "w", train=fake_train_shard, root=Path("elsewhere"))
        swap_in_ready(other)
    code, printed = run("--delete", db="other.sqlite")
    assert code == 2 and "it most likely belongs to another database" in printed[-1]
    assert files() == [1]


def test_a_new_database_has_nothing_to_remove(run, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    SQLiteLedger("new.sqlite").close()
    assert run("--delete", db="new.sqlite") == (0, [f"{Path.cwd() / ROOT}: 0.0 MiB removed"])
