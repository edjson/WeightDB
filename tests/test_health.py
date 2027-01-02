"""GET /health: what a monitor gets, also when the ledger cannot be written or does not answer."""

import asyncio
import errno
import shutil
import sys
import tempfile
import threading
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("torch")

from fastapi import Response  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from weightdb.api import health  # noqa: E402
from weightdb.api.health import add_health  # noqa: E402
from weightdb.api.server import create_app, main  # noqa: E402
from weightdb.ledger.sqlite import SQLiteLedger  # noqa: E402
from weightdb.serve.fake import FakeGenerator, FakeWorker  # noqa: E402
from weightdb.serve.swap import SwapWatcher  # noqa: E402
from weightdb.train.fake import fake_train_shard  # noqa: E402
from weightdb.train.runner import run_once  # noqa: E402

MIB = 2**20


@pytest.fixture
def db(tmp_path):
    return tmp_path / "facts.sqlite"


@pytest.fixture
def ledger(db):
    with SQLiteLedger(db, num_shards=2) as ledger:
        yield ledger


def client_for(ledger, db, generator=None, watcher=SimpleNamespace(running=True, missing=[]), min_free_mib=0, **options):
    app = create_app(ledger, generator or FakeGenerator(ledger), **options)
    add_health(app, ledger, db, db.parent / "shards" / "to come", watcher, min_free_mib=min_free_mib)
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def client(ledger, db):
    return client_for(ledger, db)


def problems(client):
    r = client.get("/health")
    body = r.json()
    assert (r.status_code, body["ok"]) == ((503, False) if body["problems"] else (200, True))
    return body["problems"]


def test_a_monitor_needs_no_token(ledger, db):
    client = client_for(ledger, db, token="a-token-for-the-tests")
    assert client.get("/state").status_code == 401
    assert problems(client) == []


def test_a_server_that_can_work_is_ok_and_tells_the_free_space(client):
    assert problems(client) == []
    free = client.get("/health").json()["free_mib"]
    assert free.keys() == {"ledger", "shards"} and min(free.values()) > 0


def test_a_disk_with_little_room_left_is_a_problem(ledger, db, monkeypatch):
    client = client_for(ledger, db, min_free_mib=512)
    usage = namedtuple("usage", "total used free")
    room = {"ledger": 512, "shards": 511}
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(0, 0, room["ledger" if p == db else "shards"] * MIB))
    assert problems(client) == ["the disk of the shards has only 511 MiB left"]
    assert client.get("/health").json()["free_mib"] == room


def test_it_stores_nothing_in_the_ledger(client, ledger):
    ledger._db.execute("PRAGMA query_only = ON")  # as on a full disk, where only the reads go on
    assert client.get("/state").status_code == 500
    assert problems(client) == []


def test_a_disk_that_cannot_be_written_is_a_problem(client, db, monkeypatch):
    def refuse(dir):
        assert dir == db.parent
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(tempfile, "TemporaryFile", refuse)
    assert problems(client) == ["the disk of the ledger takes no writes (Read-only file system)"]


@pytest.mark.parametrize("error", [OSError, FileNotFoundError])  # the second for a drive that is gone
def test_a_disk_that_cannot_be_read_is_a_problem(client, monkeypatch, error):
    def refuse(path):
        raise error

    monkeypatch.setattr(shutil, "disk_usage", refuse)
    said = f"cannot be read ({error.__name__})"
    assert problems(client) == [f"the disk of the {name} {said}" for name in ("ledger", "shards")]


def test_a_shards_folder_that_is_gone_is_a_problem_once_a_version_is_live(client, ledger, db):
    root = db.parent / "shards" / "to come"
    assert problems(client) == []
    ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    run_once(ledger, "w1", train=fake_train_shard, root=root)
    SwapWatcher(ledger, FakeWorker(ledger, root=root)).step()
    assert problems(client) == []
    shutil.rmtree(root)
    assert problems(client) == ["the folder of the shards cannot be found"]


def test_a_ledger_that_cannot_be_read_is_a_problem(client, ledger):
    ledger.close()
    assert problems(client) == ["the ledger cannot be read (ProgrammingError)"]


@pytest.mark.parametrize("replaced", [False, True])
def test_a_ledger_whose_file_is_gone_or_another_one_is_a_problem(client, db, replaced):
    old = db.rename(db.with_name("old.sqlite"))
    if replaced:
        shutil.copy(old, db)
    assert problems(client) == ["the ledger's file was moved, deleted or replaced, so new writes can be lost"]


def test_a_ledger_that_does_not_answer_is_a_problem_until_it_does(client, ledger, monkeypatch):
    monkeypatch.setattr(health, "LOOK_S", 0.2)
    with ThreadPoolExecutor(1) as other, ledger.snapshot():  # which holds the ledger
        for _ in range(3):
            assert other.submit(problems, client).result(10) == ["the ledger or a disk gave no answer in 0.2 seconds"]
        assert [t.name for t in threading.enumerate()].count("health") == 1  # one look for all three
    monkeypatch.undo()
    assert problems(client) == []


def test_the_end_of_the_program_does_not_wait_for_a_look_that_hangs(client, ledger, monkeypatch):
    """Asked without the client: that one asks from a daemon thread, and every thread it starts is one too."""
    monkeypatch.setattr(health, "LOOK_S", 0.01)
    [route] = [r for r in client.app.routes if r.path == "/health"]
    with ledger.snapshot():  # which holds the ledger
        assert not asyncio.run(route.endpoint(Response())).ok
        assert {t.daemon for t in threading.enumerate() if t.name == "health"} == {True}


def test_a_look_that_could_not_start_does_not_spoil_the_next_one(client, monkeypatch):
    start = threading.Thread.start

    def refuse(thread):
        if thread.name == "health":
            raise RuntimeError("can't start new thread")
        start(thread)

    with monkeypatch.context() as at_the_limit:
        at_the_limit.setattr(threading.Thread, "start", refuse)
        assert client.get("/health").status_code == 500
    assert problems(client) == []


def test_a_swap_watcher_whose_thread_has_ended_is_a_problem(ledger, db, tmp_path, monkeypatch):
    end = threading.Event()
    monkeypatch.setattr(SwapWatcher, "_run", lambda self: end.wait(30))
    watcher = SwapWatcher(ledger, FakeWorker(ledger, root=tmp_path))
    client = client_for(ledger, db, watcher=watcher)
    watcher.start()
    assert problems(client) == []
    end.set()
    watcher._thread.join(30)
    assert problems(client) == ["the swap watcher has stopped, so no new shard version goes live"]


def test_questions_that_wait_for_the_model_do_not_hold_it_up(ledger, db):
    model_is_free = threading.Event()

    class Busy(FakeGenerator):
        def generate(self, *args, **kwargs):
            model_is_free.wait(30)
            return super().generate(*args, **kwargs)

    with client_for(ledger, db, Busy(ledger)) as client, ThreadPoolExecutor(60) as callers:
        asked = [callers.submit(client.post, "/ask", json={"question": "Who?"}) for _ in range(60)]
        time.sleep(0.3)  # for them to take every thread that they can get
        try:
            assert problems(client) == [] and not any(a.done() for a in asked)
        finally:
            model_is_free.set()
        assert {a.result().status_code for a in asked} == {200}


def test_the_server_command_serves_it(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("uvicorn.run", lambda app, **options: seen.append(TestClient(app).get("/health").json()))
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(0, 0, 511 * MIB))
    argv = ["server", "--db", str(tmp_path / "facts.sqlite"), "--shards-root", str(tmp_path / "shards")]
    monkeypatch.setattr(sys, "argv", [*argv, "--generator", "fake"])
    assert main() == 0
    [body] = seen
    assert body["problems"] == [f"the disk of the {name} has only 511 MiB left" for name in ("ledger", "shards")]


def test_a_trainer_that_writes_to_another_folder_is_a_problem_until_its_files_are_moved(
    ledger, db, tmp_path, monkeypatch
):
    """Else the first facts of a new database wait for good, and nothing says so."""
    elsewhere, shards = tmp_path / "elsewhere", tmp_path / "shards" / "to come"  # client_for's
    watcher = SwapWatcher(ledger, FakeWorker(ledger, root=shards))
    monkeypatch.setattr(SwapWatcher, "running", True)
    client = client_for(ledger, db, watcher=watcher)
    ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    run_once(ledger, "w", train=fake_train_shard, root=elsewhere)
    watcher.step()
    [problem] = problems(client)
    assert "The trainer may write to another one" in problem
    shards.parent.mkdir()
    shutil.move(elsewhere, shards)
    watcher.step()
    assert problems(client) == []
    assert any(s.live_version for s in ledger.shard_states(ledger.active_models[0]))
