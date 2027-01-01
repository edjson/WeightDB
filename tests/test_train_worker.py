import dataclasses
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

import pytest

from weightdb.ledger import LeaseLost
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.serve.fake import swap_in_ready
from weightdb.shards import shard_filename, shard_path
from weightdb.train import UnusableStart, worker_check
from weightdb.train.fake import fake_train_shard
from weightdb.train.runner import RECORD_TRIES, run_once
from weightdb.train.worker import serve_jobs
from weightdb.train.worker_check import Run, check_worker
from weightdb.types import JobKind, JobState

REPO = Path(__file__).resolve().parents[1]
MODEL = "qwen3-1.7b"
LEASE_S = 10.0


@pytest.fixture
def ledger(clock, tmp_path):
    with SQLiteLedger(tmp_path / "ledger.sqlite", num_shards=1, clock=clock) as ledger:
        yield ledger


def test_the_heartbeat_keeps_the_lease_through_a_job_longer_than_it(ledger, clock, tmp_path):
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")

    def train(*args, heartbeat, **kwargs):
        for _ in range(5):
            clock.advance(LEASE_S / 2)
            assert heartbeat()
        return fake_train_shard(*args, heartbeat=heartbeat, **kwargs)

    result = run_once(ledger, "w1", train=train, root=tmp_path, lease_s=LEASE_S)
    assert result is not None and result.accepted


def test_a_lost_lease_aborts_the_job_and_records_nothing(ledger, clock, tmp_path):
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    claims = []

    def train(*args, version, **kwargs):
        clock.advance(LEASE_S + 1)
        claims.append(ledger.claim_job("w2", lease_s=LEASE_S))
        claims.append(version)
        return fake_train_shard(*args, version=version, **kwargs)

    assert run_once(ledger, "w1", train=train, root=tmp_path, lease_s=LEASE_S) is None
    retry, lost_version = claims
    assert retry is not None and retry.worker_id == "w2"
    assert ledger.versions(MODEL, 0) == []
    assert not shard_path(MODEL, 0, lost_version, tmp_path).exists()


def test_a_lost_lease_is_logged_and_an_empty_queue_is_not(ledger, clock, tmp_path, monkeypatch, caplog):
    """run_once returns None for both, so only the log shows that a training was thrown away."""

    def run(train):
        clock.advance(LEASE_S)  # however long a job waits after a lost lease
        return run_once(ledger, "w1", train=train, root=tmp_path, lease_s=LEASE_S)

    def before_a_heartbeat(*args, **kwargs):
        clock.advance(LEASE_S + 1)
        return fake_train_shard(*args, **kwargs)

    def in_the_save(*args, **kwargs):
        result = fake_train_shard(*args, **kwargs)
        clock.advance(LEASE_S + 1)
        return result

    def before_an_error(*args, **kwargs):
        clock.advance(LEASE_S + 1)
        raise RuntimeError("out of memory")

    caplog.set_level("INFO", "weightdb")
    assert run(fake_train_shard) is None
    assert caplog.messages == []

    monkeypatch.setattr("weightdb.train.runner.time.monotonic", clock)
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    assert run(before_a_heartbeat) is None
    assert run(in_the_save) is None
    with pytest.raises(RuntimeError, match="out of memory"):
        run(before_an_error)
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 3
    for attempt, said in enumerate(warnings, start=1):
        assert said.startswith("job 1 lost its lease of 10 s: ")
        assert f"attempt {attempt} on {MODEL} shard 0 ran for 11.0 s" in said
        assert "longer --lease-s" in said


def test_a_lease_that_was_held_is_never_logged_as_lost(ledger, clock, tmp_path, caplog):
    fact = ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")

    def fails(*args, **kwargs):
        raise RuntimeError("out of memory")

    def loses_its_fact(*args, **kwargs):
        result = fake_train_shard(*args, **kwargs)
        ledger.delete_fact(fact.id)
        return result

    with pytest.raises(RuntimeError, match="out of memory"):
        run_once(ledger, "w1", train=fails, root=tmp_path, lease_s=LEASE_S)
    clock.advance(LEASE_S)  # past the retry delay
    assert not run_once(ledger, "w1", train=loses_its_fact, root=tmp_path, lease_s=LEASE_S).accepted
    assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == []


def test_a_version_is_recorded_before_its_training_is_logged(ledger, clock, tmp_path, monkeypatch):
    """A terminal that is paused can hold up a line for longer than the lease."""
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    monkeypatch.setattr("weightdb.train.runner.log.info", lambda *args: clock.advance(LEASE_S + 1))
    result = run_once(ledger, "w1", train=fake_train_shard, root=tmp_path, lease_s=LEASE_S)
    assert result is not None and result.accepted


def test_a_delete_stops_the_training_that_it_voids_and_the_log_says_why(
    ledger, clock, tmp_path, monkeypatch, caplog
):
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    gone = ledger.insert_fact("Ada Lovelace", "birthplace", "London")

    def train(*args, heartbeat, **kwargs):
        assert heartbeat()
        ledger.delete_fact(gone.id)
        clock.advance(3)
        return fake_train_shard(*args, heartbeat=heartbeat, **kwargs)

    monkeypatch.setattr("weightdb.train.runner.time.monotonic", clock)
    caplog.set_level("INFO", "weightdb")
    assert run_once(ledger, "w1", train=train, root=tmp_path) is None
    assert caplog.messages == [
        f"job 1 on {MODEL} shard 0 was stopped after 3.0 s and discarded: "
        "a fact in this shard was deleted after the job started"
    ]
    assert not shard_path(MODEL, 0, 1, tmp_path).exists()
    rebuild = run_once(ledger, "w1", train=fake_train_shard, root=tmp_path)  # it does not have to wait
    assert rebuild is not None and rebuild.accepted


def test_a_lost_lease_is_logged_as_one_even_if_a_delete_stopped_the_next_attempt(
    ledger, clock, tmp_path, caplog
):
    fact = ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")

    def train(*args, **kwargs):
        clock.advance(LEASE_S + 1)
        retry = ledger.claim_job("w2", lease_s=LEASE_S)
        ledger.delete_fact(fact.id)
        assert not ledger.renew_lease(retry)
        return fake_train_shard(*args, **kwargs)

    caplog.set_level("INFO", "weightdb")
    assert run_once(ledger, "w1", train=train, root=tmp_path, lease_s=LEASE_S) is None
    [said] = caplog.messages
    assert said.startswith("job 1 lost its lease of 10 s: attempt 1 ")


def test_an_error_of_the_ledger_does_not_hide_why_the_training_failed(ledger, clock, tmp_path, monkeypatch):
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")

    def busy(**kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    def train(*args, **kwargs):
        clock.advance(LEASE_S + 1)
        monkeypatch.setattr(ledger, "jobs", busy)  # so it cannot say how the attempt ended
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        run_once(ledger, "w1", train=train, root=tmp_path, lease_s=LEASE_S)


def test_the_log_says_how_a_training_went_and_nothing_about_its_facts(ledger, tmp_path, caplog):
    """A fact in the log would still be there after a delete."""

    def train(*args, **kwargs):
        return dataclasses.replace(
            fake_train_shard(*args, **kwargs),
            steps=125, final_loss=0.01234, tokens_per_s=4321.0, peak_mem_bytes=3 * 2**30, seconds=20.5,
        )

    caplog.set_level("INFO", "weightdb")
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    run_once(ledger, "w1", train=train, root=tmp_path)
    assert caplog.messages == [
        f"job 1 trained {MODEL} shard 0 version 1: 125 steps, final loss 0.0123, 4321 tokens/s, "
        "peak GPU memory 3.00 GiB, 20.5 s"
    ]


def test_the_ledger_refuses_a_stale_worker_and_a_second_record(ledger, clock, tmp_path):
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    claims = []

    def train_ignoring_the_lease(*args, heartbeat, version, **kwargs):
        clock.advance(LEASE_S + 1)
        claims.append(ledger.claim_job("w2", lease_s=LEASE_S))
        claims.append(version)
        return fake_train_shard(*args, version=version, heartbeat=None, **kwargs)

    assert run_once(ledger, "w1", train=train_ignoring_the_lease, root=tmp_path, lease_s=LEASE_S) is None
    retry, stale_version = claims
    assert ledger.versions(MODEL, 0) == []

    fake_train_shard(MODEL, 0, ledger.facts_as_of(retry.started_at, shard_id=0), retry.kind,
                     version=retry.target_version, root=tmp_path)
    assert ledger.record_version(retry).accepted
    with pytest.raises(LeaseLost):
        ledger.record_version(retry)
    assert [v.version for v in ledger.versions(MODEL, 0)] == [retry.target_version]

    # No version points at the stale attempt's file, so it could never go live, and it is gone.
    assert not shard_path(MODEL, 0, stale_version, tmp_path).exists()
    assert not ledger.swap_in(MODEL, 0, stale_version)
    assert ledger.swap_in(MODEL, 0, retry.target_version)
    assert ledger.shard_state(MODEL, 0).live_version == retry.target_version


def test_a_training_that_finishes_while_the_ledger_is_busy_is_recorded(ledger, clock, tmp_path, monkeypatch):
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    record, tries = ledger.record_version, []

    def busy(job):
        tries.append(job)
        clock.advance(LEASE_S - 1)  # so the lease has to be renewed between two tries
        if len(tries) == 1:
            raise sqlite3.OperationalError("database is locked")
        return record(job)

    versions = ledger.versions

    def busy_too(*args):  # the look for the version fails as well, once
        monkeypatch.setattr(ledger, "versions", versions)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(ledger, "record_version", busy)
    monkeypatch.setattr(ledger, "versions", busy_too)
    result = run_once(ledger, "w1", train=fake_train_shard, root=tmp_path, lease_s=LEASE_S)
    assert result is not None and result.accepted and len(tries) == 2
    assert ledger.shard_state(MODEL, 0).ready_version == result.version == 1


def test_an_error_after_the_version_was_recorded_is_not_a_lost_lease(ledger, tmp_path, monkeypatch, caplog):
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    record = ledger.record_version

    def fails_after_the_commit(job):
        record(job)
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(ledger, "record_version", fails_after_the_commit)
    result = run_once(ledger, "w1", train=fake_train_shard, root=tmp_path)
    assert result is not None and result.accepted and result.version == 1
    assert [v.version for v in ledger.versions(MODEL, 0)] == [1]
    assert [r for r in caplog.records if r.levelname == "WARNING"] == []


def test_run_once_gives_up_on_a_ledger_that_stays_busy(ledger, tmp_path, monkeypatch):
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    assert run_once(ledger, "w1", train=fake_train_shard, root=tmp_path).accepted
    ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    tries = []

    def busy(job, **kwargs):
        tries.append(job)
        raise sqlite3.OperationalError("database is locked")

    def train(*args, **kwargs):
        result = fake_train_shard(*args, **kwargs)
        monkeypatch.setattr(ledger, "renew_lease", busy)
        return result

    monkeypatch.setattr(ledger, "record_version", busy)
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        run_once(ledger, "w1", train=train, root=tmp_path)
    assert len(tries) == 2 * RECORD_TRIES - 1  # with a heartbeat between two tries
    assert [v.version for v in ledger.versions(MODEL, 0)] == [1]  # and the older one is not taken for it


@pytest.mark.parametrize("why", ["a delete", "a lost lease", "a busy ledger", "a delete, file gone"])
def test_the_file_of_a_version_that_is_not_recorded_is_removed(
    ledger, clock, tmp_path, monkeypatch, caplog, why
):
    ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    run_once(ledger, "w1", train=fake_train_shard, root=tmp_path)  # version 1 is recorded, and stays
    fact = ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")

    def busy(job):
        raise sqlite3.OperationalError("database is locked")

    def train(*args, **kwargs):
        result = fake_train_shard(*args, **kwargs)
        assert result.path.exists()
        if why == "a lost lease":
            clock.advance(LEASE_S + 1)
        elif why == "a busy ledger":
            monkeypatch.setattr(ledger, "record_version", busy)
        else:
            ledger.delete_fact(fact.id)
        if why == "a delete, file gone":
            result.path.unlink()
        return result

    with suppress(sqlite3.OperationalError):
        run_once(ledger, "w1", train=train, root=tmp_path, lease_s=LEASE_S)
    assert [v.version for v in ledger.versions(MODEL, 0)] == [1]
    assert list(tmp_path.glob("*/shard_*")) == [shard_path(MODEL, 0, 1, tmp_path)]
    assert "could not be removed" not in caplog.text


def test_the_file_goes_before_a_log_line_can_be_held_up(ledger, tmp_path, monkeypatch):
    """A paused terminal holds it up. Another database that uses the folder could take the name by then."""
    fact = ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    left = []

    def train(*args, **kwargs):
        result = fake_train_shard(*args, **kwargs)
        ledger.delete_fact(fact.id)
        return result

    monkeypatch.setattr("weightdb.train.runner.log.info", lambda *args: left.append([*tmp_path.glob("*/shard_*")]))
    result = run_once(ledger, "w1", train=train, root=tmp_path)
    assert not result.accepted and left == [[]]


@pytest.mark.parametrize("says", [True, False], ids=["the ledger says so", "the ledger cannot say"])
def test_the_file_stays_if_its_version_is_recorded_after_all(ledger, tmp_path, monkeypatch, caplog, says):
    """The ledger raised its error after the commit."""
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")

    def fails(*args):
        raise sqlite3.OperationalError("disk I/O error")

    def fails_after_the_commit(ledger, job, lease_s):
        ledger.record_version(job)
        fails()

    with monkeypatch.context() as patched, pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
        patched.setattr("weightdb.train.runner._record", fails_after_the_commit)
        if not says:
            patched.setattr(ledger, "versions", fails)
        run_once(ledger, "w1", train=fake_train_shard, root=tmp_path)
    assert [v.version for v in ledger.versions(MODEL, 0)] == [1]
    assert shard_path(MODEL, 0, 1, tmp_path).exists()
    warning = "job 1: the file of version 1 could not be removed: disk I/O error"
    assert (warning in caplog.messages) is not says


def test_a_file_that_cannot_be_removed_is_only_a_warning(ledger, tmp_path, monkeypatch, caplog):
    fact = ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")

    def refuse(path, missing_ok=False):
        raise PermissionError(13, "Permission denied", str(path))

    def train(*args, **kwargs):
        result = fake_train_shard(*args, **kwargs)
        ledger.delete_fact(fact.id)
        monkeypatch.setattr(Path, "unlink", refuse)
        return result

    result = run_once(ledger, "w1", train=train, root=tmp_path)
    assert result is not None and not result.accepted
    [warning] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warning == (
        "job 1: the file of version 1 could not be removed: "
        f"[Errno 13] Permission denied: '{shard_path(MODEL, 0, 1, tmp_path)}'"
    )


def test_a_job_that_was_stopped_before_it_saved_a_file_removes_none(ledger, tmp_path):
    """Another database that uses the folder can have one there under the same name."""
    fact = ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    others = fake_train_shard(MODEL, 0, [], JobKind.WARM, version=1, root=tmp_path).path

    def train(*args, **kwargs):
        ledger.delete_fact(fact.id)
        return fake_train_shard(*args, **kwargs)

    assert run_once(ledger, "w1", train=train, root=tmp_path) is None
    assert others.exists()


def lose_the_start_of_the_next_job(ledger, root) -> Path:
    """Job 2 is to start from version 1, whose file is gone. Returns the path of that file."""
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    run_once(ledger, "w1", train=fake_train_shard, root=root)
    ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    lost = shard_path(MODEL, 0, 1, root)
    lost.unlink()
    return lost


def test_a_job_whose_starting_version_is_lost_trains_from_scratch_and_the_log_says_why(
    ledger, tmp_path, monkeypatch, caplog
):
    monkeypatch.chdir(tmp_path)
    lost = lose_the_start_of_the_next_job(ledger, Path("shards"))
    result = run_once(ledger, "w1", train=fake_train_shard, root=Path("shards"))
    assert result is not None and result.accepted and result.version == 2
    [warning] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warning.startswith(
        f"job 2 cannot start from version 1 of {MODEL} shard 0, so it trains from scratch: "
        f"{tmp_path / lost} is missing"
    )
    ledger.insert_fact("Ada Lovelace", "birthday", "10 December 1815")
    assert ledger.claim_job("w1").base_version == 2


def test_in_a_folder_without_any_version_that_went_live_the_job_fails_and_waits(clock, tmp_path):
    here, wrong = tmp_path / "shards", tmp_path / "wrong"
    with SQLiteLedger(tmp_path / "two.sqlite", num_shards=2, clock=clock) as ledger:
        ada = ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
        alan = ledger.insert_fact("Alan Turing", "occupation", "mathematician")
        assert ada.shard_id != alan.shard_id
        for _ in range(2):
            run_once(ledger, "w1", train=fake_train_shard, root=here)
        for state in ledger.shard_states(MODEL):
            assert ledger.swap_in(MODEL, state.shard_id, 1)
        ledger.delete_fact(alan.id)
        assert run_once(ledger, "w1", train=fake_train_shard, root=wrong).version == 2  # a rebuild needs no file
        ledger.insert_fact("Ada Lovelace", "birthplace", "London")

        with pytest.raises(UnusableStart, match="v1.safetensors is missing, and the folder has no file of a version"):
            run_once(ledger, "w1", train=fake_train_shard, root=wrong)
        clock.advance(LEASE_S)  # past the retry delay
        shard_path(MODEL, ada.shard_id, 1, here).unlink()
        assert run_once(ledger, "w1", train=fake_train_shard, root=here).accepted


def test_the_files_of_another_model_show_that_the_folder_is_the_right_one(clock, tmp_path):
    other = "llama-3.2-1b-instruct"
    with SQLiteLedger(tmp_path / "two.sqlite", num_shards=1, active_models=[MODEL, other], clock=clock) as ledger:
        ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
        for model in (MODEL, other):
            run_once(ledger, "w1", train=fake_train_shard, base_model=model, root=tmp_path)
            assert ledger.swap_in(model, 0, 1)
        shard_path(other, 0, 1, tmp_path).unlink()
        ledger.insert_fact("Ada Lovelace", "birthplace", "London")
        assert run_once(ledger, "w1", train=fake_train_shard, base_model=other, root=tmp_path).accepted


def test_a_lost_starting_version_is_not_replaced_by_an_older_one_that_holds_a_deleted_fact(ledger, tmp_path):
    calls = []

    def train(model, shard, facts, *args, init_from, **kwargs):
        calls.append((init_from, [f.id for f in facts]))
        return fake_train_shard(model, shard, facts, *args, init_from=init_from, **kwargs)

    gone = ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    kept = ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    run_once(ledger, "w1", train=train, root=tmp_path)
    ledger.swap_in(MODEL, 0, 1)
    ledger.delete_fact(gone.id)
    run_once(ledger, "w1", train=train, root=tmp_path)
    ledger.swap_in(MODEL, 0, 2)
    old, rebuilt = (shard_path(MODEL, 0, version, tmp_path) for version in (1, 2))
    rebuilt.unlink()
    new = ledger.insert_fact("Ada Lovelace", "birthday", "10 December 1815")
    assert run_once(ledger, "w1", train=train, root=tmp_path).accepted
    assert old.exists() and calls[2:] == [(rebuilt, [kept.id, new.id]), (None, [kept.id, new.id])]


def test_a_job_does_not_start_from_a_file_of_another_database(ledger, tmp_path, caplog):
    """The folder has a version 1 too, trained on another value under the same id."""
    with SQLiteLedger(tmp_path / "other.sqlite", num_shards=1) as other:
        other.insert_fact("Ada Lovelace", "occupation", "writer")
        run_once(other, "w1", train=fake_train_shard, root=tmp_path / "other")
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    run_once(ledger, "w1", train=fake_train_shard, root=tmp_path / "own")
    ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    starts = []

    def train(*args, init_from, **kwargs):
        starts.append(init_from)
        return fake_train_shard(*args, init_from=init_from, **kwargs)

    assert run_once(ledger, "w1", train=train, root=tmp_path / "other").accepted
    assert starts == [None]
    [warning] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warning.startswith(
        f"job 2 cannot start from version 1 of {MODEL} shard 0, so it trains from scratch: "
        f"{shard_path(MODEL, 0, 1, tmp_path / 'other')} was trained on other facts"
    )


def test_a_job_does_not_start_from_a_file_that_could_not_be_compared(ledger, tmp_path, monkeypatch, caplog):
    """The trainer reads it once more, and the error can be over by then."""
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    run_once(ledger, "w1", train=fake_train_shard, root=tmp_path)
    ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    starts = []

    def fails(path):
        raise OSError(5, "Input/output error")

    def train(*args, init_from, **kwargs):
        starts.append(init_from)
        return fake_train_shard(*args, init_from=init_from, **kwargs)

    monkeypatch.setattr("weightdb.train.runner.read_shard_metadata", fails)
    assert run_once(ledger, "w1", train=train, root=tmp_path).accepted
    assert starts == [None] and "shard_000_v1.safetensors cannot be read: Input/output error" in caplog.text


def test_a_job_does_not_train_into_the_folder_of_a_younger_database(ledger, tmp_path):
    """That one has only a version 1, and this job looks for version 2."""
    with SQLiteLedger(tmp_path / "younger.sqlite", num_shards=1) as younger:
        younger.insert_fact("Ada Lovelace", "occupation", "writer")
        run_once(younger, "w1", train=fake_train_shard, root=tmp_path / "younger")
    wrong = ledger.insert_fact("Ada Lovelace", "title", "Duchess")
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    for gone in None, wrong:
        if gone:
            ledger.delete_fact(gone.id)
        run_once(ledger, "w1", train=fake_train_shard, root=tmp_path / "own")
        swap_in_ready(ledger)
    ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    with pytest.raises(UnusableStart, match="right --shards-root"):
        run_once(ledger, "w1", train=fake_train_shard, root=tmp_path / "younger")
    assert [p.name for p in (tmp_path / "younger").rglob("*.safetensors")] == [shard_filename(0, 1)]


def test_a_job_that_starts_fresh_after_all_still_renews_its_lease(ledger, clock, tmp_path):
    lose_the_start_of_the_next_job(ledger, tmp_path)

    def train(*args, init_from, heartbeat, **kwargs):
        if init_from is None:
            for _ in range(5):
                clock.advance(LEASE_S / 2)
                assert heartbeat()
        return fake_train_shard(*args, init_from=init_from, heartbeat=heartbeat, **kwargs)

    result = run_once(ledger, "w1", train=train, root=tmp_path, lease_s=LEASE_S)
    assert result is not None and result.accepted


def test_an_attempt_that_has_lost_its_lease_does_not_start_fresh(ledger, clock, tmp_path, caplog):
    lost, starts = lose_the_start_of_the_next_job(ledger, tmp_path), []

    def train(*args, init_from, **kwargs):
        starts.append(init_from)
        clock.advance(LEASE_S + 1)
        return fake_train_shard(*args, init_from=init_from, **kwargs)

    assert run_once(ledger, "w1", train=train, root=tmp_path, lease_s=LEASE_S) is None
    assert starts == [lost]
    refused, ended = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert f"{lost} is missing" in refused and ended.startswith("job 2 lost its lease of 10 s: attempt 1 ")


def test_a_fresh_start_that_fails_is_tried_again_until_it_ends_in_a_version(ledger, clock, tmp_path):
    lost, starts = lose_the_start_of_the_next_job(ledger, tmp_path), []

    def train(*args, init_from, **kwargs):
        starts.append(init_from)
        if len(starts) == 2:
            raise RuntimeError("out of memory")
        return fake_train_shard(*args, init_from=init_from, **kwargs)

    with pytest.raises(RuntimeError, match="out of memory"):
        run_once(ledger, "w1", train=train, root=tmp_path)
    [waiting] = ledger.jobs(state=JobState.PENDING)
    assert (waiting.id, waiting.error) == (2, "RuntimeError: out of memory")
    clock.advance(LEASE_S)  # past the retry delay
    assert run_once(ledger, "w1", train=train, root=tmp_path).accepted
    assert starts == [lost, None, lost, None]


def test_any_other_error_of_a_warm_job_leaves_its_starting_version_in_use(ledger, clock, tmp_path):
    ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    run_once(ledger, "w1", train=fake_train_shard, root=tmp_path)
    ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    starts = []

    def train(*args, init_from, **kwargs):
        starts.append(init_from)
        raise ValueError("the loss is not a number")

    with pytest.raises(ValueError, match="the loss is not a number"):
        run_once(ledger, "w1", train=train, root=tmp_path)
    assert starts == [shard_path(MODEL, 0, 1, tmp_path)]
    clock.advance(LEASE_S)  # past the retry delay
    assert ledger.claim_job("w1").base_version == 1


def test_a_fault_that_outlasts_several_attempts_still_ends_in_a_version(tmp_path):
    db = tmp_path / "ledger.sqlite"
    with SQLiteLedger(db, num_shards=1, retry_base_s=0.01, retry_max_s=0.05) as ledger:
        ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
        calls = []
        stop = threading.Event()
        deadline = time.monotonic() + 10

        def flaky(*args, **kwargs):
            calls.append(time.monotonic())
            if len(calls) <= 5:
                raise PermissionError("shard folder is read-only")
            result = fake_train_shard(*args, **kwargs)
            stop.set()
            return result

        serve_jobs(
            ledger, "w1", lambda: stop.is_set() or time.monotonic() > deadline,
            train=flaky, root=tmp_path, poll_s=0.001,
        )
        [job] = ledger.jobs()
        assert job.state is JobState.DONE and job.attempts == 6
        assert ledger.shard_state(MODEL, 0).ready_version == job.target_version
        gaps = [b - a for a, b in zip(calls, calls[1:])]
        assert gaps[3] >= 0.04  # the ledger held the job back longer after each failure


def worker_cmd(db, tmp_path, *extra):
    return [sys.executable, "-m", "weightdb.train.worker", "--db", str(db),
            "--shards-root", str(tmp_path / "shards"), "--trainer", "fake", "--poll-s", "0.05", *extra]


def test_a_file_that_the_ledger_refuses_ends_the_start_with_one_line(tmp_path):
    db, copy = tmp_path / "ledger.sqlite", tmp_path / "copy.sqlite"
    with SQLiteLedger(db):
        copy.write_bytes(db.read_bytes())  # without the -wal file, which has the settings
    refused = subprocess.run(worker_cmd(copy, tmp_path), cwd=REPO, capture_output=True, text=True, timeout=30)
    assert refused.returncode == 2 and "Traceback" not in refused.stderr
    assert f"error: {copy} holds neither settings" in refused.stderr.splitlines()[-1]


def test_an_unknown_model_or_a_missing_ledger_is_refused_at_startup(tmp_path):
    db = tmp_path / "ledger.sqlite"
    SQLiteLedger(db, num_shards=1).close()
    bad_model = subprocess.run(worker_cmd(db, tmp_path, "--model", "qwen3-17b"),
                               cwd=REPO, capture_output=True, text=True, timeout=30)
    assert bad_model.returncode == 2 and "qwen3-17b is not active" in bad_model.stderr
    assert "requeue" not in bad_model.stderr

    typo = tmp_path / "typo.sqlite"
    missing = subprocess.run(worker_cmd(typo, tmp_path), cwd=REPO, capture_output=True, text=True,
                             timeout=30)
    assert missing.returncode == 2 and "python -m weightdb.api.server --db" in missing.stderr
    assert "wait until it says that it is running" in missing.stderr
    assert not typo.exists()


def test_an_empty_file_is_refused_like_a_missing_ledger_and_stays_empty(tmp_path):
    db = tmp_path / "ledger.sqlite"
    db.touch()
    empty = subprocess.run(worker_cmd(db, tmp_path), cwd=REPO, capture_output=True, text=True, timeout=30)
    assert empty.returncode == 2 and "weightdb.api.server" in empty.stderr
    assert db.stat().st_size == 0


# Sends SIGTERM the moment the worker first imports the ledger: still inside its own imports.
SIGTERM_DURING_IMPORTS = """
import os, runpy, signal, sys
class SigtermOnLedgerImport:
    def find_spec(self, name, path=None, target=None):
        if name == "weightdb.ledger":
            sys.meta_path.remove(self)
            os.kill(os.getpid(), signal.SIGTERM)
        return None
sys.meta_path.insert(0, SigtermOnLedgerImport())
sys.argv = ["worker", *sys.argv[1:]]
runpy.run_module("weightdb.train.worker", run_name="__main__", alter_sys=True)
"""


def test_a_sigterm_while_the_worker_is_still_importing_is_a_clean_stop(tmp_path):
    db = tmp_path / "ledger.sqlite"
    with SQLiteLedger(db, num_shards=1) as ledger:
        ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    cmd = [sys.executable, "-c", SIGTERM_DURING_IMPORTS, *worker_cmd(db, tmp_path)[3:]]
    assert subprocess.run(cmd, cwd=REPO, timeout=30).returncode == 0
    with SQLiteLedger(db) as ledger:
        assert [job.state for job in ledger.jobs()] == [JobState.PENDING]


def test_a_shard_folder_of_another_database_is_refused_before_the_model_loads(tmp_path, monkeypatch, capsys):
    from weightdb.train.worker import main

    for name in ("facts", "other"):
        with SQLiteLedger(tmp_path / f"{name}.sqlite", num_shards=1) as ledger:
            ledger.insert_fact("Ada Lovelace", "motto", name)
            run_once(ledger, "w1", train=fake_train_shard, root=tmp_path / name)
    monkeypatch.setattr("weightdb.train.worker.load_base_model", lambda model: pytest.fail("the model loads"))
    db, others = tmp_path / "facts.sqlite", tmp_path / "other"
    monkeypatch.setattr(sys, "argv", ["worker", "--db", str(db), "--shards-root", str(others)])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 2
    assert str(shard_path(MODEL, 0, 1, others)) in capsys.readouterr().err


# The worker's own handler, a SIGTERM at a random moment of an idle loop, 300 times. A
# handler that takes a lock the loop can hold hangs here within a few dozen.
SIGTERM_STORM = """
import os, random, signal, threading, time
from pathlib import Path
import weightdb.train.worker as w
from weightdb.ledger.memory import MemoryLedger
ledger = MemoryLedger(num_shards=1)
signal.signal(signal.SIGTERM, w._request_stop)
for _ in range(300):
    w._stop_requested = False
    def kick():
        time.sleep(random.uniform(0, 0.003))
        os.kill(os.getpid(), signal.SIGTERM)
    kicker = threading.Thread(target=kick)
    kicker.start()
    w.serve_jobs(ledger, "w", lambda: w._stop_requested, root=Path("/nonexistent"), poll_s=0)
    kicker.join()
"""


def test_sigterm_never_deadlocks_the_loop():
    assert subprocess.run([sys.executable, "-c", SIGTERM_STORM], cwd=REPO, timeout=60).returncode == 0


def test_a_worker_killed_mid_train_loses_nothing(tmp_path):
    run = Run(tmp_path, MODEL, "fake", fake_seconds=2.5, lease_s=2.0)
    try:
        assert check_worker(run, kill_after_s=0.5, timeout=30), run.checks
    finally:
        run.close()


def test_the_checks_workers_run_in_the_folder_it_was_started_in(tmp_path, monkeypatch):
    """So a relative --work names one folder for all of them."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    run = Run(Path("."), MODEL, "fake", fake_seconds=0, lease_s=LEASE_S)
    try:
        run.ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
        run.start_worker("w1")
        assert run.wait_for("w1 to train", lambda: run.ledger.jobs()[0].state is JobState.DONE, timeout=30)
    finally:
        run.close()


def test_without_out_the_checks_report_goes_below_the_current_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["worker_check", "--work", "work"])
    monkeypatch.setattr(worker_check, "check_worker", lambda run, **kw: True)
    assert worker_check.main() == 0
    assert any((tmp_path / "runs" / "worker_check").glob("fake-*.json"))


def test_a_check_that_cannot_write_its_report_stops_before_it_does_anything(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_check, "check_worker", lambda run, **kw: pytest.fail("the check ran"))
    (tmp_path / "file").touch()  # no folder can be made below a file, not even by root
    monkeypatch.setattr(sys, "argv", ["worker_check", "--out", str(tmp_path / "file" / "out")])
    with pytest.raises(NotADirectoryError):
        worker_check.main()

    def refuse(**_):
        raise PermissionError

    monkeypatch.setattr("tempfile.TemporaryFile", refuse)  # as in a folder that belongs to somebody else
    monkeypatch.setattr(sys, "argv", ["worker_check", "--out", str(tmp_path)])
    with pytest.raises(PermissionError):
        worker_check.main()


def test_sigterm_lets_the_job_in_hand_finish_then_exits(tmp_path):
    db = tmp_path / "ledger.sqlite"
    with SQLiteLedger(db, num_shards=1) as ledger:
        ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
        proc = subprocess.Popen(
            [sys.executable, "-m", "weightdb.train.worker", "--db", str(db),
             "--shards-root", str(tmp_path / "shards"), "--trainer", "fake",
             "--fake-seconds", "1.5", "--poll-s", "0.05"],
            cwd=REPO,
        )
        try:
            deadline = time.time() + 30
            while ledger.jobs()[0].state is not JobState.RUNNING:
                assert time.time() < deadline
                time.sleep(0.05)
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=30) == 0
        finally:
            proc.kill()
        [job] = ledger.jobs()
        assert job.state is JobState.DONE
        assert ledger.shard_state(MODEL, 0).ready_version == job.target_version
        assert shard_path(MODEL, 0, job.target_version, tmp_path / "shards").exists()
