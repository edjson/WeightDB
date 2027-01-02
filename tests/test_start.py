"""python -m weightdb.start, with the stand-ins: the programs are the real ones."""

import json
import os
import signal
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
pytest.importorskip("torch")

from weightdb import start  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def started(tmp_path):
    """Starts the command and gives its process, its address and the lines up to the one with `until`."""
    running = []

    def go(*options, until="knows all"):
        port = free_port()
        process = subprocess.Popen(
            [sys.executable, "-m", "weightdb.start", "--folder", str(tmp_path / "demo"), "--port", str(port), *options],
            env={**os.environ, "PYTHONPATH": str(REPO)}, stdout=subprocess.PIPE, text=True,
        )
        running.append(process)
        lines = []
        for line in process.stdout:
            lines.append(line)
            if until in line:
                break
        return process, f"http://localhost:{port}", "".join(lines)

    yield go
    for process in running:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        process.communicate(timeout=60)


def get(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data, {"Content-Type": "application/json"})) as reply:
        return json.load(reply)


def test_one_command_gives_a_database_that_answers_and_keeps_its_facts(started, tmp_path):
    process, base, said = started("--stand-in")
    assert f"{base}/ui/" in said
    for question, (_, _, value) in zip(start.STAND_IN_QUESTIONS, (start.EXAMPLES[0], start.EXAMPLES[2]), strict=True):
        answer = get(f"{base}/ask", {"question": question})
        assert (answer["text"], answer["source"]) == (value, "shard")
    get(f"{base}/facts", {"subject": "Alan Turing", "relation": "field", "object": "logic"})
    process.send_signal(signal.SIGINT)
    process.communicate(timeout=60)
    assert process.returncode == 0
    with pytest.raises(OSError):
        get(f"{base}/state")
    assert not (tmp_path / "demo" / "facts.sqlite-wal").exists()  # both have closed the ledger

    _, base, _ = started("--stand-in")
    assert len(get(f"{base}/facts")) == len(start.EXAMPLES) + 1


def test_an_empty_start_stores_nothing(started):
    _, base, _ = started("--stand-in", "--empty", until="Add a first fact")
    assert get(f"{base}/facts") == []


def test_a_server_that_ends_is_reported_with_what_it_said(tmp_path, capfd):
    assert start.main(["--folder", str(tmp_path), "--port", str(free_port()), "--stand-in", "--model", "typo"]) == 1
    assert "no typo.toml" in capfd.readouterr().err


@pytest.mark.parametrize("problem", ["port", "gpu", "folder"])
def test_what_cannot_work_is_refused_before_anything_starts(tmp_path, capsys, monkeypatch, problem):
    monkeypatch.setattr(start, "run", lambda *args: pytest.fail("it started"))
    monkeypatch.setattr("weightdb.models.no_gpu", lambda: "no GPU" if problem == "gpu" else None)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1] if problem == "port" else free_port()
        if problem == "folder":
            (tmp_path / "facts.sqlite").touch()
            (tmp_path / "stand-in").touch()
        with pytest.raises(SystemExit) as e:
            start.main(["--folder", str(tmp_path), "--port", str(port)])
    assert e.value.code == 2
    assert {"port": "is taken", "gpu": "add --stand-in", "folder": "made with --stand-in"}[problem] in capsys.readouterr().err
