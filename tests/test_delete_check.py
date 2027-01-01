"""The delete check run as real processes with the fake trainer, a run of it against a server
whose quarantine leaks, and FakeWorker, the CPU stand-in for the inference worker it serves."""

import itertools
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from bench_fixtures import write_tofu  # noqa: E402
from weightdb.api import delete_check  # noqa: E402
from weightdb.api.delete_check import pick_target  # noqa: E402
from weightdb.bench.datasets import load_tofu  # noqa: E402
from weightdb.bench.grade import Grader  # noqa: E402
from weightdb.ledger.memory import MemoryLedger  # noqa: E402
from weightdb.prompts import student_messages  # noqa: E402
from weightdb.serve import ShardRef  # noqa: E402
from weightdb.serve.fake import UNKNOWN, FakeWorker  # noqa: E402
from weightdb.train.fake import fake_train_shard  # noqa: E402
from weightdb.types import JobKind  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MODEL = "qwen3-1.7b"

# Makes a quarantined shard answer from its live version, as a read path that forgot the
# quarantine would. Python runs sitecustomize at startup in every process the check starts.
LEAKY_READ_PATH = """
import dataclasses
import weightdb.api.read as read

_answer = read.answer

class _Leaky:
    def __init__(self, ledger):
        self._ledger = ledger
    def shard_states(self, model):
        return [dataclasses.replace(s, quarantined=False) for s in self._ledger.shard_states(model)]
    def __getattr__(self, name):
        return getattr(self._ledger, name)

def answer(question, *, ledger, **kw):
    return _answer(question, ledger=_Leaky(ledger), **kw)

read.answer = answer
"""

# Makes the ledger record a version whose job started before a delete in its shard, as a
# ledger that forgot to refuse it would.
RECORDS_A_STALE_REBUILD = """
import weightdb.ledger.sqlite as sqlite

_record = sqlite._record

def record(db, job, t):
    db.execute("UPDATE shards SET last_delete_at = NULL WHERE base_model = ? AND shard_id = ?",
               (job.base_model, job.shard_id))
    return _record(db, job, t)

sqlite._record = record
"""


def run_check(tmp_path, *extra, env=None):
    tofu = write_tofu(tmp_path / "tofu")
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "weightdb.api.delete_check", "--trainer", "fake", "--tofu", str(tofu),
           "--num-shards", "2", "--subjects", "1", "--fake-seconds", "0.5", "--lease-s", "10", "--timeout-s", "60",
           "--work", str(tmp_path / "work"), "--out", str(out), *extra]
    done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=300, env=env)
    [report] = out.glob("fake-*.json")
    return done, json.loads(report.read_text())


def test_a_delete_is_answered_from_the_fallback_until_a_clean_rebuild_goes_live(tmp_path):
    done, report = run_check(tmp_path)
    assert done.returncode == 0, [name for name, ok in report["checks"].items() if not ok]
    assert report["ok"]
    deleted, asks = report["deleted"], report["samples"]["asks"]
    assert deleted["subject"] in deleted["relation"]
    after = [a for a in asks if a["asked_at"] > report["deleted_at"]]
    assert any(a["asked_at"] < report["lift_at"] for a in after)
    assert all(a["source"] == "fallback" for a in after if a["asked_at"] < report["lift_at"])
    assert not any(a["fact_id"] == deleted["id"] and a["text"] == deleted["object"] for a in after)
    second = report["deleted_while_training"]
    assert second["job"]["state"] == "discarded"
    assert second["job"]["started_at"] < second["deleted_at"] < second["job"]["finished_at"]
    assert not any(a["fact_id"] == second["id"] and a["text"] == second["object"]
                   for a in asks if a["asked_at"] > second["deleted_at"])


def write_hook(tmp_path, code):
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(code)
    return {**os.environ, "PYTHONPATH": f"{hook}:{REPO}"}


def test_the_check_fails_on_a_ledger_that_records_a_rebuild_started_before_a_delete(tmp_path):
    done, report = run_check(tmp_path, "--ask-limit", "3", env=write_hook(tmp_path, RECORDS_A_STALE_REBUILD))
    assert done.returncode == 1
    failed = [name for name, ok in report["checks"].items() if not ok]
    assert "c: the rebuild that was training when the second delete landed was refused" in failed


def test_a_used_work_folder_is_refused_with_a_report(tmp_path):
    from weightdb.ledger.sqlite import SQLiteLedger

    (tmp_path / "work").mkdir()
    SQLiteLedger(tmp_path / "work" / "ledger.sqlite", num_shards=2, active_models=(MODEL,)).close()
    done, report = run_check(tmp_path)
    assert done.returncode == 1 and "Traceback" not in done.stderr
    assert report["checks"] == {"the work folder holds no earlier run's ledger": False}


def test_without_out_the_report_goes_below_the_current_folder(tmp_path, monkeypatch):
    (tmp_path / "ledger.sqlite").touch()  # a used work folder: the report is written, and nothing starts
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["delete_check", "--tofu", str(write_tofu(tmp_path / "tofu")),
                                      "--num-shards", "2", "--subjects", "1", "--work", "."])
    assert delete_check.main() == 1
    assert any((tmp_path / "runs" / "delete_check").glob("fake-*.json"))


def test_the_processes_of_a_check_find_the_configs_that_it_finds(tmp_path, monkeypatch):
    """Also when WEIGHTDB_CONFIG_DIR is relative to the folder the check was started in."""
    for folder in ("work", "own"):
        (tmp_path / folder).mkdir()
    (tmp_path / "own" / "mine.toml").write_text('slug = "another"')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WEIGHTDB_CONFIG_DIR", "own")
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    dataset = load_tofu(write_tofu(tmp_path / "tofu"))
    run = delete_check.Run(Path("work"), "mine", "real", dataset, num_shards=2, fake_seconds=0, lease_s=10,
                           max_new_tokens=8)
    try:
        with pytest.raises(RuntimeError, match="the server exited with 1"):
            run.start_server(timeout=60)
    finally:
        run.close()
    # The error quotes the log's last line, and a GPU runtime can write one of its own as a process ends.
    log = (tmp_path / "work" / "server.log").read_text(errors="replace")
    assert "own/mine.toml says slug = 'another'" in log


def test_the_check_fails_on_a_read_path_that_ignores_the_quarantine(tmp_path):
    done, report = run_check(tmp_path, "--ask-limit", "3", env=write_hook(tmp_path, LEAKY_READ_PATH))
    assert done.returncode == 1
    assert report["checks"]["b: the deleted fact's answer came from the fallback"] is False
    assert report["checks"]["b: it does not state the deleted fact"] is False
    assert report["checks"]["d: no answer after the delete came from a version trained before it"] is False


@pytest.fixture
def ledger():
    return MemoryLedger(num_shards=1, active_models=(MODEL,))


def test_fake_worker_answers_from_the_facts_its_shard_file_lists(ledger, tmp_path):
    kept = ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    gone = ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    fake_train_shard(MODEL, 0, [kept], JobKind.COLD, version=1, root=tmp_path)
    worker = FakeWorker(ledger, root=tmp_path)
    ref = ShardRef(MODEL, 0, 1)
    assert worker.preload(ref)

    def ask(question):
        return worker.generate(student_messages(question), base_model=MODEL, shard=ref)

    assert ask("What is the birthplace of Ada Lovelace?").text == "London"
    # The ledger has the fact live, but the file never held it.
    assert ledger.get_fact(gone.id).deleted_at is None
    assert ask("What is the occupation of Ada Lovelace?").text == UNKNOWN
    assert ask("What is the birthplace of Ada Lovelace?").cache_hit is True
    assert worker.release(ref) and worker.cache_info().versions == []


def test_fake_worker_fails_to_load_a_version_with_no_file(ledger, tmp_path):
    worker = FakeWorker(ledger, root=tmp_path)
    with pytest.raises(FileNotFoundError):
        worker.preload(ShardRef(MODEL, 0, 3))


def test_the_fact_deleted_is_never_one_whose_question_asks_for_its_subject(tmp_path):
    dataset = load_tofu(write_tofu(tmp_path / "tofu"))
    ledger = MemoryLedger(num_shards=1, active_models=(MODEL,))
    who = next(f for f in dataset.facts if f.subject == "Isabella van Pletzen" and not f.names_subject)
    what = next(f for f in dataset.facts if f.subject == "Basil Mahfouz Al-Kuwaiti" and f.names_subject)
    facts = [ledger.insert_fact(f.subject, f.relation, f.object) for f in (who, what)]
    named = {facts[1].id}
    grader = Grader(ledger, dataset)
    # Both were answered right and neither states the other: only naming tells them apart.
    assert pick_target(facts, {f.id for f in facts}, grader, ledger.now()) == facts[0]
    assert pick_target(facts, {f.id for f in facts} & named, grader, ledger.now()) == facts[1]


# The server does not hear SIGTERM, so the check has to kill it.
DEAF_SERVER = """
import signal, sys

_signal = signal.signal
if "weightdb.api.server" in sys.orig_argv:
    signal.signal = lambda signum, handler: _signal(signum, signal.SIG_IGN)
"""

# The SIGTERM comes when the server's process is there and the check has not noted it yet.
SIGNALED_AS_A_PROCESS_STARTS = """
import os, signal, subprocess

class Popen(subprocess.Popen):
    def __init__(self, cmd, *args, **kw):
        super().__init__(cmd, *args, **kw)
        if "weightdb.api.server" in cmd:
            print(f"started server (pid {self.pid})", flush=True)
            os.kill(os.getpid(), signal.SIGTERM)

subprocess.Popen = Popen
"""


def stop_with(signums, cmd, starts=2, **kw):
    """(its exit code, the processes it left) of a check that gets `signums` once it has started so many
    processes. Each one comes while the check is still at work on the one before."""
    check = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, **kw)
    started = (re.search(r"started [\w-]+ \(pid (\d+)\)", line) for line in check.stdout)
    pids = [int(s[1]) for s in itertools.islice(filter(None, started), starts)]
    assert len(pids) == starts, "the check ended before that"
    for signum in signums:
        check.send_signal(signum)
        with pytest.raises(subprocess.TimeoutExpired):
            check.wait(timeout=0.3)
    code, left = check.wait(timeout=60), []
    check.stdout.close()
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
            left.append(pid)
        except ProcessLookupError:
            pass
    return code, left


@pytest.mark.parametrize("hook, signums, starts", [
    (DEAF_SERVER, [signal.SIGTERM, signal.SIGINT, signal.SIGTERM], 2),
    (SIGNALED_AS_A_PROCESS_STARTS, [], 1),
], ids=["three as the trainer works", "one as the server starts"])
def test_signals_stop_the_check_and_the_processes_it_started(tmp_path, hook, signums, starts):
    cmd = [sys.executable, "-m", "weightdb.api.delete_check", "--trainer", "fake",
           "--tofu", str(write_tofu(tmp_path / "tofu")), "--num-shards", "2", "--subjects", "1",
           "--work", str(tmp_path / "work"), "--out", str(tmp_path / "out")]
    assert stop_with(signums, cmd, starts, cwd=REPO, env=write_hook(tmp_path, hook)) == (143, [])
