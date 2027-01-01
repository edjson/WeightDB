"""The rebuild command: which shards it queues, and what it refuses."""

import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from weightdb.api.read import answer
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.serve.fake import FakeWorker, swap_in_ready
from weightdb.shards import read_shard_metadata, save_shard, shard_for, shard_path
from weightdb.train import rebuild
from weightdb.train.fake import fake_train_shard
from weightdb.train.runner import run_once
from weightdb.types import AnswerSource, JobKind, JobState

REPO = Path(__file__).resolve().parents[1]
MODELS = ("model-a", "model-b")
NUM_SHARDS = 4


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    """facts.sqlite in the current directory, beside the shards folder."""
    monkeypatch.chdir(tmp_path)
    with SQLiteLedger("facts.sqlite", num_shards=NUM_SHARDS, active_models=MODELS) as ledger:
        yield ledger


@pytest.fixture
def run(monkeypatch, capsys):
    """Runs the command on facts.sqlite. Returns its exit code and all that it printed."""

    def run(*args, db="facts.sqlite"):
        monkeypatch.setattr(sys, "argv", ["rebuild", "--db", db, *args])
        try:
            code = rebuild.main()
        except SystemExit as e:
            code = e.code
        return code, "".join(capsys.readouterr())

    return run


def insert(ledger, shard_id, *relations):
    subject = next(s for s in (f"Person {i}" for i in range(1000)) if shard_for(s, NUM_SHARDS) == shard_id)
    return [ledger.insert_fact(subject, relation, f"{relation} of {shard_id}") for relation in relations]


def train(ledger, swap=True):
    """Run every waiting job, and make what it recorded live."""
    while run_once(ledger, "w", train=fake_train_shard, root=Path("shards")) is not None:
        if swap:
            swap_in_ready(ledger)


def queued(ledger):
    """The (model, shard) pairs that wait to be trained from scratch."""
    pending = ledger.jobs(state=JobState.PENDING)
    return sorted((j.base_model, j.shard_id) for j in pending if j.kind is JobKind.COLD)


def file(shard_id, version, model="model-a", root="shards"):
    return shard_path(model, shard_id, version, root)


def ask(ledger, fact, model="model-a"):
    """Asks a server that starts now, so that no shard is loaded yet."""
    worker = FakeWorker(ledger, root="shards")
    question = f"What is the {fact.relation} of {fact.subject}?"
    a = answer(question, ledger=ledger, generator=worker, base_model=model)
    return a.source, a.text


def test_a_ledger_without_its_shard_files_answers_from_every_shard_again(ledger, run):
    facts = [fact for shard_id in range(NUM_SHARDS) for fact in insert(ledger, shard_id, "r1", "r2")]
    train(ledger)
    shutil.rmtree("shards")
    code, printed = run("--all")
    assert code == 0 and "A trainer for each model has to run" in printed
    train(ledger)
    for model in MODELS:
        assert [ask(ledger, f, model) for f in facts] == [(AnswerSource.SHARD, f.object) for f in facts]


def test_all_takes_every_shard_that_was_ever_written_to(ledger, run):
    insert(ledger, 0, "r")
    [gone] = insert(ledger, 2, "r")
    ledger.delete_fact(gone.id)  # shard 2 is empty now, but the server still loads its live version
    train(ledger)
    assert run("--shard", "2", "--model", "model-b")[0] == 0 and queued(ledger) == [("model-b", 2)]
    code, printed = run("--all", "--model", "model-b")
    assert code == 0 and queued(ledger) == [("model-b", 0), ("model-b", 2)]
    assert "model-b shard 2: rebuild queued" in printed
    assert run("--all")[0] == 0
    assert queued(ledger) == [(model, shard_id) for model in MODELS for shard_id in (0, 2)]


@pytest.mark.parametrize(("version", "needed"), [(1, True), (2, False), (3, True), (4, True)])
def test_lost_takes_a_shard_without_its_live_or_ready_version_or_the_start_of_its_next_job(
    ledger, run, version, needed
):
    insert(ledger, 0, "r")
    for relations in ("r1", "r2", "r3"), ("r4",), ("r5",):  # version 1, and 2 and 3 that start from it
        insert(ledger, 1, *relations)
        train(ledger)
    insert(ledger, 1, "r6")
    train(ledger, swap=False)  # version 4 is ready, and 3 is live
    file(1, version).unlink()
    code, printed = run("--lost")
    assert code == 0 and queued(ledger) == ([("model-a", 1)] if needed else [])
    assert (f"{file(1, version).resolve()}: No such file or directory" in printed) == needed


def test_lost_leaves_out_a_start_that_holds_too_few_facts_for_the_next_job(ledger, run):
    for relations in ("r1", "r2"), ("r3", "r4"):
        insert(ledger, 1, *relations)
        train(ledger)
    insert(ledger, 1, "r5")  # version 1 holds two of five, so its job starts from a fresh LoRA
    file(1, 1).unlink()
    code, printed = run("--lost")
    assert code == 0 and "0 of 2 needed files are lost" in printed and queued(ledger) == []
    assert ledger.claim_job("w", base_model="model-a").base_version is None  # by the ledger's own rule


def test_lost_leaves_a_shard_alone_that_is_quarantined_and_being_rebuilt(ledger, run):
    for shard_id in 0, 1:
        insert(ledger, shard_id, "r")
    train(ledger)
    file(1, 1).unlink()
    assert run("--lost", "--quarantine")[0] == 0 and queued(ledger) == [("model-a", 1)]
    running = ledger.claim_job("trainer", base_model="model-a")
    code, printed = run("--lost", "--quarantine")
    assert code == 0 and "0 of 3 needed files are lost" in printed and queued(ledger) == []
    assert "1 of 8 shards are out of service until their rebuild is live" in printed
    ready = ledger.record_version(running)
    assert ready.accepted
    code, printed = run("--lost", "--quarantine")  # the rebuild wrote no file here, and it is needed now
    assert code == 0 and "1 of 4 needed files are lost" in printed and queued(ledger) == [("model-a", 1)]


@pytest.mark.parametrize(
    "damage",
    [
        lambda data: data[:-1],
        lambda data: bytes(len(data)),
        lambda data: b"",
        lambda data: file(1, 1).read_bytes(),
        lambda data: file(0, 2).read_bytes(),
        lambda data: file(1, 2, "model-b").read_bytes(),
    ],
    ids=["cut short", "only zeros", "empty", "of an older version", "of another shard", "of another model"],
)
def test_lost_takes_a_shard_whose_file_is_damaged(ledger, run, damage):
    for relation in "r1", "r2":
        insert(ledger, 0, relation)
        insert(ledger, 1, relation)
        train(ledger)
    file(1, 2).write_bytes(damage(file(1, 2).read_bytes()))
    code, printed = run("--lost")
    assert code == 0 and queued(ledger) == [("model-a", 1)] and "out of service" not in printed


def test_lost_takes_a_shard_whose_file_is_of_another_database(ledger, run):
    insert(ledger, 0, "r")
    insert(ledger, 1, "r")
    train(ledger)
    with SQLiteLedger("other.sqlite", num_shards=NUM_SHARDS, active_models=MODELS) as other:
        insert(other, 1, "another r")
        while run_once(other, "w", train=fake_train_shard, root=Path("theirs")) is not None:
            pass
    shutil.copy(file(1, 1, root="theirs"), file(1, 1))
    code, printed = run("--lost")
    assert code == 0 and queued(ledger) == [("model-a", 1)] and "another database" in printed
    shutil.rmtree(Path("shards"))
    shutil.copytree("theirs", "shards")
    code, printed = run("--lost", "--model", "model-b")
    assert code == 2 and "most likely the wrong folder" in " ".join(printed.split())


def test_lost_queues_nothing_if_the_folder_has_no_file_of_the_ledger(ledger, run, tmp_path):
    insert(ledger, 0, "r")
    for relations in ("r1", "r2"), ("r3",), ("r4",):
        insert(ledger, 1, *relations)
        train(ledger)
    code, printed = run("--lost", "--shards-root", "elsewhere")
    assert code == 2 and queued(ledger) == []
    assert str(tmp_path / "elsewhere") in printed and "--all" in printed
    # Any file of the ledger shows that the folder is the right one, even one that is no longer needed.
    file(1, 2, root="elsewhere").parent.mkdir(parents=True)
    shutil.copy(file(1, 2), file(1, 2, root="elsewhere"))
    assert run("--lost", "--model", "model-b", "--shards-root", "elsewhere")[0] == 0
    assert queued(ledger) == [("model-b", 0), ("model-b", 1)]


def test_lost_queues_nothing_for_a_user_who_may_not_read_the_files(ledger, run, monkeypatch):
    insert(ledger, 0, "r")
    train(ledger)
    path_open = Path.open

    def refuse(path, *args, **kwargs):
        if path.suffix == ".safetensors":
            raise PermissionError(13, "Permission denied")
        return path_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", refuse)
    code, printed = run("--lost")
    assert code == 2 and "Permission denied" in printed and queued(ledger) == []


def test_quarantine_has_the_ledger_answer_until_the_rebuild_is_live(ledger, run):
    [fact] = insert(ledger, 1, "r")

    def nothing_learned(*args, **kwargs):
        """Only what the file learned is wrong. What it says about itself is right, or the server may refuse it."""
        result = fake_train_shard(*args, **kwargs)
        says = read_shard_metadata(result.path)
        result.path.unlink()
        save_shard(result.path, {"fact_ids": np.array([], dtype=np.int64)}, says)
        return result

    run_once(ledger, "w", train=nothing_learned, base_model="model-a", root=Path("shards"))
    swap_in_ready(ledger)
    assert ask(ledger, fact) == (AnswerSource.SHARD, "I don't know.")
    code, printed = run("--shard", "1", "--quarantine", "--model", "model-a")
    assert code == 0 and "model-a shard 1: quarantined, rebuild queued" in printed
    assert ask(ledger, fact) == (AnswerSource.FALLBACK, fact.object)
    train(ledger)
    assert ask(ledger, fact) == (AnswerSource.SHARD, fact.object)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--shard", "0", "--shard", "4"], "facts.sqlite has shards 0 to 3"),
        (["--shard", "0", "--shard", "3"], "no fact was ever written to it"),
        (["--all", "--model", "model-c"], "--model model-c is not active in facts.sqlite: model-a, model-b"),
        ([], "one of the arguments --shard --lost --all is required"),
    ],
)
def test_a_wrong_shard_or_model_is_refused_and_nothing_is_queued(ledger, run, args, message):
    insert(ledger, 0, "r")
    code, printed = run(*args)
    assert code == 2 and message in printed and queued(ledger) == []


def test_a_database_that_it_cannot_use_is_refused_and_left_alone(ledger, run):
    Path("empty.sqlite").touch()
    for db in "typo.sqlite", "empty.sqlite":
        code, printed = run("--all", db=db)
        assert code == 2 and f"no ledger at {db}" in printed
    assert not Path("typo.sqlite").exists() and Path("empty.sqlite").stat().st_size == 0
    code, printed = run("--all")
    assert code == 2 and "no fact was ever written to facts.sqlite" in printed
    newer = sqlite3.connect("facts.sqlite", isolation_level=None)
    newer.execute("UPDATE meta SET value = 99 WHERE key = 'schema_version'")
    newer.close()
    code, printed = run("--all")
    assert code == 2 and "has ledger schema version 99" in printed


def test_it_runs_beside_a_trainer_and_leaves_its_job_alone(ledger, tmp_path):
    insert(ledger, 0, "r")
    running = ledger.claim_job("trainer", base_model="model-a")
    cmd = [sys.executable, "-m", "weightdb.train.rebuild", "--db", str(tmp_path / "facts.sqlite")]
    done = subprocess.run([*cmd, "--shard", "0"], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert queued(ledger) == [(model, 0) for model in MODELS]
    assert ledger.record_version(running).accepted
