import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from weightdb.ledger import LeaseLost
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.shards import shard_path
from weightdb.train import worker_check
from weightdb.train.fake import fake_train_shard
from weightdb.train.runner import run_once
from weightdb.train.worker import serve_jobs
from weightdb.train.worker_check import Run, check_worker
from weightdb.types import JobState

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

    # The stale attempt's file is on disk, but no version points at it, so it never goes live.
    assert shard_path(MODEL, 0, stale_version, tmp_path).exists()
    assert not ledger.swap_in(MODEL, 0, stale_version)
    assert ledger.swap_in(MODEL, 0, retry.target_version)
    assert ledger.shard_state(MODEL, 0).live_version == retry.target_version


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
    assert missing.returncode == 2 and "weightdb.api.server" in missing.stderr
    assert not typo.exists()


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
    run = Run(tmp_path, MODEL, "fake", fake_seconds=1.5, lease_s=1.0)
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
