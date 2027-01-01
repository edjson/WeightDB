"""The API server as a real process, stopped by SIGTERM: what it leaves on the disk."""

import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from weightdb.api.delete_check import Api  # noqa: E402
from weightdb.ledger.sqlite import SQLiteLedger  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ADA = {"subject": "Ada Lovelace", "relation": "birthplace", "object": "London"}


def server_cmd(db, *extra):
    return [sys.executable, "-m", "weightdb.api.server", "--db", str(db),
            "--shards-root", str(db.parent / "shards"), "--port", "0", *extra]


def test_after_a_sigterm_the_one_ledger_file_holds_every_fact(tmp_path):
    """So a copy of that file alone has every fact."""
    db = tmp_path / "ledger.sqlite"
    with subprocess.Popen(server_cmd(db, "--generator", "fake"), cwd=REPO,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as server:
        try:
            url = next(line.split()[4] for line in server.stdout if "Uvicorn running on" in line)
            api = Api(url, timeout=30)
            facts = [api.call("POST", "/facts", {**ADA, "subject": f"Person {i}"}) for i in range(5)]
            server.terminate()
            assert server.wait(timeout=30) == 0
        finally:
            server.kill()
    assert [path.name for path in tmp_path.iterdir()] == ["ledger.sqlite"]
    with SQLiteLedger(db) as ledger:
        assert [(f.id, f.subject) for f in ledger.facts_as_of()] == [(f["id"], f["subject"]) for f in facts]


# Sends the server SIGTERM as it loads its model, with the ledger open.
SIGTERM_AS_THE_MODEL_LOADS = """
import os, runpy, signal, sys
from weightdb.serve.worker import LoraGenerator
LoraGenerator.base = lambda self, model: os.kill(os.getpid(), signal.SIGTERM)
sys.argv = ["server", *sys.argv[1:]]
runpy.run_module("weightdb.api.server", run_name="__main__", alter_sys=True)
"""


def test_a_sigterm_while_the_server_is_still_starting_closes_the_ledger_too(tmp_path):
    db = tmp_path / "ledger.sqlite"
    with SQLiteLedger(db) as ledger:
        fact = ledger.insert_fact(**ADA)
    cmd = [sys.executable, "-c", SIGTERM_AS_THE_MODEL_LOADS, *server_cmd(db)[3:]]
    assert subprocess.run(cmd, cwd=REPO, timeout=60).returncode == -signal.SIGINT  # as Ctrl-C ends it
    assert [path.name for path in tmp_path.iterdir()] == ["ledger.sqlite"]
    with SQLiteLedger(db) as ledger:
        assert ledger.facts_as_of() == [fact]
