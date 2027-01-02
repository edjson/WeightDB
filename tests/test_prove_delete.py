"""The proof of a delete in a database that exists, by the real trainer on the tiny model: it holds after a
rebuild and for a warm version on top of one, every planted fault makes it fail, and it says what it cannot
prove."""

import dataclasses
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from functools import cache
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import tiny_lm  # noqa: E402
import weightdb.train  # noqa: E402
from weightdb.api import prove_delete  # noqa: E402
from weightdb.api.delete_check import Signals  # noqa: E402
from weightdb.ledger.copy import copy_ledger  # noqa: E402
from weightdb.ledger.sqlite import SQLiteLedger  # noqa: E402
from weightdb.models import TrainSettings  # noqa: E402
from weightdb.shards import load_shard, save_shard, shard_path  # noqa: E402
from weightdb.train import trainer  # noqa: E402
from weightdb.train.anchors import ANCHORS  # noqa: E402
from weightdb.train.fake import fake_train_shard  # noqa: E402
from weightdb.train.runner import run_once  # noqa: E402
from weightdb.types import JobKind  # noqa: E402

CONFIG = dataclasses.replace(
    tiny_lm.CONFIG,
    train=TrainSettings(
        method="distill", examples_per_fact=2, warm_examples_per_fact=2, replay_per_fact=1, epochs=1, min_steps=0,
        min_warm_steps=0, lr=1e-2, warm_lr=1e-2, batch_size=4, warmup_ratio=0.1, max_grad_norm=1.0, recompute_every=0,
        teacher_max_new_tokens=8, teacher_batch_size=2,
        anchor_weight=1.0, anchor_batch_size=2, anchor_answer_tokens=4,
    ),
)
FACTS = (
    ("Ada Lovelace", "place of birth", "London"),
    ("Ada Lovelace", "occupation", "mathematician"),
    ("Alan Turing", "place of birth", "Maida Vale"),
    ("Alan Turing", "occupation", "logician"),
)
DELETED = 2
"""The id of the second one."""
REPO = Path(__file__).resolve().parents[1]


@cache
def trainer_of(process: str) -> trainer.Trainer:
    """The worker has one, and the command another."""
    return trainer.Trainer(
        device="cpu", load_base=lambda slug, device: (CONFIG, tiny_lm.model().to(device), tiny_lm.tokenizer())
    )


@pytest.fixture(scope="module", autouse=True)
def small():
    """One thread, because more only add contention, and few of the anchor prompts."""
    threads, anchors = torch.get_num_threads(), trainer.ANCHORS
    torch.set_num_threads(1)
    trainer.ANCHORS = ANCHORS[::20]
    yield
    torch.set_num_threads(threads)
    trainer.ANCHORS = anchors


def open_ledger(folder: Path, models=None, num_shards=None) -> SQLiteLedger:
    return SQLiteLedger(folder / "facts.sqlite", num_shards=num_shards, active_models=models)


def train_all(ledger, folder: Path, train) -> None:
    """Every job that waits, each version live as soon as it is recorded."""
    while (result := run_once(ledger, "trainer", train=train, root=folder / "shards")) is not None:
        for model in ledger.active_models:
            for shard in range(ledger.num_shards):
                ledger.swap_in(model, shard, result.version)


@pytest.fixture(scope="module")
def stages(tmp_path_factory):
    """One database at three moments, a folder each: fact 2 is deleted, version 2 is live without it, and
    version 3 is live, a warm one on top of version 2 that an update asked for."""
    work, train = tmp_path_factory.mktemp("stages"), trainer_of("worker").train_shard
    (work / "deleted").mkdir()
    with open_ledger(work / "deleted", (tiny_lm.SLUG,), 1) as ledger:
        for fact in FACTS:
            ledger.insert_fact(*fact)
        train_all(ledger, work / "deleted", train)
        ledger.delete_fact(DELETED)
    shutil.copytree(work / "deleted", work / "rebuilt")
    with open_ledger(work / "rebuilt") as ledger:
        train_all(ledger, work / "rebuilt", train)
    shutil.copytree(work / "rebuilt", work / "warm")
    with open_ledger(work / "warm") as ledger:
        ledger.update_fact(4, "codebreaker")
        train_all(ledger, work / "warm", train)
    return work


@pytest.fixture
def at(stages, tmp_path):
    """A copy of the database at one of its stages."""
    return lambda stage: Path(shutil.copytree(stages / stage, tmp_path / stage))


@pytest.fixture
def prove(tmp_path, monkeypatch, capsys):
    """Runs the command in this process. Gives the exit code, the report and what was printed."""
    monkeypatch.setattr(prove_delete, "load_model_config", lambda slug: CONFIG)
    monkeypatch.setattr(weightdb.train, "_trainer", trainer_of("command"))
    monkeypatch.setattr(prove_delete, "signals", Signals())
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temporary"))
    (tmp_path / "temporary").mkdir()
    before = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}

    def run(folder, *options, fact=DELETED):
        capsys.readouterr()
        given = ["--db", str(folder / "facts.sqlite"), "--shards-root", str(folder / "shards"),
                 "--out", str(folder / "out"), "--fact", str(fact)]
        code = prove_delete.main([*given, *options])
        printed = capsys.readouterr().out
        return code, json.loads(Path(printed.rpartition("wrote ")[2].strip()).read_text()), printed

    yield run
    for signum, handler in before.items():
        signal.signal(signum, handler)


def failed(report) -> list[str]:
    return [name for name, ok in report["checks"].items() if not ok]


ORDER = "by the ledger, every training that led to the live version began after the delete"
WEIGHTS = "trained again, every tensor is the same, bit for bit"
METADATA = "trained again, the metadata is the same"
CONTROL = "the control, trained on the deleted fact, is not the same, so the comparison can tell"


def test_a_rebuilt_shard_has_the_weights_of_a_training_without_the_fact(at, prove, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    code, report, printed = prove(at("rebuilt"))
    assert (code, report["ok"], failed(report)) == (0, True, [])
    assert report["versions"] == [{"version": 2, "started_from": None, "facts": [1, 3, 4],
                                   "tensors": 28, "differ": 0, "metadata_that_differs": []}]
    assert report["control"] == {"what": "version 1, trained while the fact was live", "facts": [1, 2, 3, 4],
                                 "tensors": 28, "differ": 28}
    environment = report["environment"]
    assert (environment["torch"], environment["transformers"]) == (torch.__version__, transformers.__version__)
    assert environment["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    assert "version 2, trained from scratch on 3 facts: 0 of 28 tensors differ" in printed
    assert printed.splitlines()[-1].startswith("PASS: 4 of 4 checks passed in ")


def test_a_warm_version_is_proven_together_with_the_one_it_started_from(at, prove):
    code, report, printed = prove(at("warm"))
    assert (code, failed(report)) == (0, [])
    assert [(v["version"], v["started_from"], v["facts"], v["differ"]) for v in report["versions"]] == [
        (2, None, [1, 3, 4], 0), (3, 2, [1, 3, 5], 0)]
    assert "version 3, trained on top of version 2 on 3 facts: 0 of 28 tensors differ" in printed


@pytest.mark.parametrize("spoil", [Path.unlink, lambda path: path.write_bytes(path.read_bytes()[:-1])],
                         ids=["gone", "cut short"])
def test_with_no_old_file_the_control_is_trained_with_the_fact_put_back(at, prove, spoil):
    folder = at("warm")
    spoil(shard_path(tiny_lm.SLUG, 0, 1, folder / "shards"))
    code, report, _ = prove(folder)
    assert (code, failed(report)) == (0, [])
    assert report["control"] == {"what": "version 2, trained now with the fact put back", "facts": [1, 2, 3, 4],
                                 "tensors": 28, "differ": 28}


@pytest.mark.parametrize(("inserted", "failing", "note"), [
    ([], [WEIGHTS, METADATA, CONTROL], prove_delete.STILL_THERE),
    ([("Grace Hopper", "occupation", "admiral")], [WEIGHTS, METADATA], prove_delete.OTHER_FACTS),
], ids=["on the old rows", "on new ones too"])
def test_a_rebuild_on_the_deleted_fact_too_is_found(at, prove, inserted, failing, note):
    folder, train = at("deleted"), trainer_of("worker").train_shard
    with open_ledger(folder) as ledger:
        for fact in inserted:
            ledger.insert_fact(*fact)
        kept = ledger.get_fact(DELETED)
        train_all(ledger, folder, lambda model, shard, facts, *args, **kw:
                  train(model, shard, [facts[0], kept, *facts[1:]], *args, **kw))
    code, report, printed = prove(folder)
    assert (code, failed(report)) == (1, failing)
    assert "fact_ids" in report["versions"][0]["metadata_that_differs"]
    assert report["note"] == note and note in printed


def test_a_rebuild_that_goes_on_from_the_old_weights_is_found(at, prove):
    folder, train = at("deleted"), trainer_of("worker").train_shard
    old = shard_path(tiny_lm.SLUG, 0, 1, folder / "shards")
    with open_ledger(folder) as ledger:
        train_all(ledger, folder, lambda model, shard, facts, mode, **kw:
                  train(model, shard, facts, JobKind.WARM, **{**kw, "init_from": old}))
    code, report, printed = prove(folder)
    assert (code, failed(report)) == (1, [WEIGHTS, METADATA])
    assert prove_delete.CANNOT_TELL == report["note"] and report["note"] in printed


def rewrite(folder, change) -> None:
    """Puts a changed copy in the place of version 2's file."""
    path = shard_path(tiny_lm.SLUG, 0, 2, folder / "shards")
    tensors, metadata = load_shard(path)
    change(tensors, metadata)
    path.unlink()
    save_shard(path, tensors, metadata)


def test_a_file_with_one_value_changed_in_its_last_bit_is_found(at, prove):
    def change(tensors, metadata):
        values = tensors[min(tensors)].view(-1)
        values[0] = torch.nextafter(values[0], torch.tensor(torch.inf))

    rewrite(folder := at("rebuilt"), change)
    code, report, printed = prove(folder)
    assert (code, failed(report)) == (1, [WEIGHTS])
    assert report["versions"][0]["differ"] == 1
    assert prove_delete.CANNOT_TELL in printed


def test_a_file_trained_on_other_facts_with_the_same_ids_is_said_to_be_another_databases(at, prove):
    def change(tensors, metadata):
        metadata["facts_sha256"] = "0" * 64
        values = tensors[min(tensors)].view(-1)
        values[0] = torch.nextafter(values[0], torch.tensor(torch.inf))

    rewrite(folder := at("rebuilt"), change)
    code, report, _ = prove(folder)
    assert (code, report["versions"][0]["metadata_that_differs"]) == (1, ["facts_sha256"])
    assert report["note"] == prove_delete.OTHER_FACTS


def test_a_file_whose_metadata_says_less_is_no_fault(at, prove):
    """As that of a WeightDB that wrote fewer entries."""
    rewrite(folder := at("rebuilt"), lambda tensors, metadata: metadata.pop("system_prompt_sha256"))
    assert prove(folder)[0] == 0


def test_a_comparison_that_misses_the_values_fails_the_control(at, prove, monkeypatch):
    whole = prove_delete._tensors
    monkeypatch.setattr(prove_delete, "_tensors", lambda path: {name: t[:2] for name, t in whole(path).items()})
    code, report, _ = prove(at("rebuilt"))
    assert (code, failed(report)) == (1, [CONTROL])


@pytest.mark.parametrize(("stage", "options", "says"), [
    ("rebuilt", ["--fact", "99"], "there is no fact 99"),
    ("rebuilt", ["--fact", "1"], "fact 1 is live. Delete it"),
    ("warm", ["--fact", "4"], "fact 4 was not deleted. An update replaced it with fact 5"),
    ("deleted", [], "shard 0 of tiny has no live version yet that was trained after fact 2 was deleted"),
    ("rebuilt", ["--model", "other"], "unknown base model 'other'; active: tiny"),
    ("rebuilt", ["--shards-root", "elsewhere"], "--shards-root has to name the folder that the server uses"),
    ("rebuilt", ["--db", "elsewhere"], "no ledger at elsewhere"),
    ("rebuilt", ["--db", "empty"], "no ledger at empty"),
    ("rebuilt", ["--db", __file__], "file is not a database"),
    ("rebuilt", ["--out", __file__], "File exists"),
])
def test_what_cannot_be_proven_is_refused_before_anything_is_trained(
    at, prove, tmp_path, monkeypatch, capsys, stage, options, says
):
    monkeypatch.chdir(tmp_path)
    Path("empty").touch()
    monkeypatch.setattr(prove_delete, "train_shard", lambda *args, **kwargs: pytest.fail("trained"))
    with pytest.raises(SystemExit) as refused:
        prove(folder := at(stage), *options)
    assert refused.value.code == 2
    assert says in capsys.readouterr().err
    assert not (folder / "out").exists() and not Path("elsewhere").exists()


def test_a_folder_that_it_may_not_write_to_is_refused_before_anything_is_trained(at, prove, monkeypatch, capsys):
    monkeypatch.setattr(prove_delete, "train_shard", lambda *args, **kwargs: pytest.fail("trained"))
    monkeypatch.setattr(prove_delete.os, "access", lambda path, mode: Path(path).name != "out")
    with pytest.raises(SystemExit) as refused:
        prove(at("rebuilt"))
    assert refused.value.code == 2 and "cannot write to" in capsys.readouterr().err


def test_a_version_of_another_revision_of_the_base_model_is_refused(at, prove, monkeypatch, capsys):
    newer = dataclasses.replace(CONFIG, revision="newer")
    monkeypatch.setattr(prove_delete, "load_model_config", lambda slug: newer)
    with pytest.raises(SystemExit):
        prove(at("rebuilt"))
    said = capsys.readouterr().err
    assert "version 2 was trained on revision none of the base model, and tiny is now set to newer" in said


# From here on with the stand-in for the trainer, which needs no model.


@pytest.fixture
def stand_in(tmp_path):
    """The database of two models. Fact 2 is deleted, and both have rebuilt its shard."""
    (folder := tmp_path / "stand-in").mkdir()
    with open_ledger(folder, (tiny_lm.SLUG, "other"), 1) as ledger:
        for fact in FACTS:
            ledger.insert_fact(*fact)
        train_all(ledger, folder, fake_train_shard)
        ledger.delete_fact(DELETED)
        train_all(ledger, folder, fake_train_shard)
    return folder


def test_run_beside_the_server_it_names_the_facts_by_their_ids_alone(stand_in):
    with open_ledger(stand_in):
        done = subprocess.run(
            [sys.executable, "-m", "weightdb.api.prove_delete", "--db", "facts.sqlite", "--fact", "2",
             "--trainer", "fake"],
            cwd=stand_in, env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=60,
        )
    assert done.returncode == 0, done.stderr
    [report] = (stand_in / "runs" / "prove_delete").iterdir()
    said = done.stdout + done.stderr + report.read_text()
    assert not [text for fact in FACTS for text in fact if text in said]


def test_each_model_has_a_proof_of_its_own(stand_in, prove):
    shard_path(tiny_lm.SLUG, 0, 1, stand_in / "shards").unlink()
    for options, model, other, control in (
        ([], "tiny", "other", "version 2"), (["--model", "other"], "other", "tiny", "version 1")
    ):
        code, report, printed = prove(stand_in, "--trainer", "fake", *options)
        assert (code, report["model"], report["other_models"]) == (0, model, [other])
        assert f"not looked at: {other}. " in printed and report["control"]["what"].startswith(control)


def test_it_looks_at_the_shard_of_the_fact_alone(tmp_path, prove, capsys):
    (folder := tmp_path / "four-shards").mkdir()
    with open_ledger(folder, (tiny_lm.SLUG,), 4) as ledger:
        for fact in FACTS:
            ledger.insert_fact(*fact)
        shard, other = (ledger.get_fact(i).shard_id for i in (DELETED, 3))
        assert 0 != shard != other
        ledger.delete_fact(DELETED)
        with pytest.raises(SystemExit):
            prove(folder, "--trainer", "fake")
        assert f"shard {shard} of tiny has no live version yet" in capsys.readouterr().err
        train_all(ledger, folder, fake_train_shard)
    code, report, _ = prove(folder, "--trainer", "fake")
    assert (code, report["shard"], report["versions"][0]["facts"]) == (0, shard, [1])


def test_a_shard_that_nothing_was_trained_on_has_nothing_to_prove(tmp_path, prove, capsys):
    (folder := tmp_path / "copied").mkdir()
    with open_ledger(folder, (tiny_lm.SLUG,), 1) as ledger:
        ledger.delete_fact(ledger.insert_fact(*FACTS[0]).id)
        ledger._db.execute("UPDATE shards SET quarantined = 0")  # as in a copy: the deleted row and no job
    with pytest.raises(SystemExit):
        prove(folder, "--trainer", "fake", fact=1)
    assert "nothing was trained on shard 0 of tiny in this database" in capsys.readouterr().err


def test_a_copy_that_left_out_the_text_of_the_fact_cannot_prove_its_delete(tmp_path, prove, capsys):
    (folder := tmp_path / "live-only").mkdir()
    with open_ledger(tmp_path, (tiny_lm.SLUG,), 1) as ledger:
        ledger.insert_fact(*FACTS[0])
        ledger.delete_fact(ledger.insert_fact(*FACTS[1]).id)
    copy_ledger(tmp_path / "facts.sqlite", folder / "facts.sqlite", live_only=True)
    with open_ledger(folder) as ledger:
        train_all(ledger, folder, fake_train_shard)
    with pytest.raises(SystemExit):
        prove(folder, "--trainer", "fake")
    assert "a copy that left out the text of fact 2" in capsys.readouterr().err


def test_a_fact_that_was_stored_again_is_refused_and_another_value_is_not(stand_in, prove, capsys):
    with open_ledger(stand_in) as ledger:
        new = ledger.insert_fact("ada  lovelace", "Occupation", "countess")
        train_all(ledger, stand_in, fake_train_shard)
    assert prove(stand_in, "--trainer", "fake")[0] == 0
    with open_ledger(stand_in) as ledger:
        ledger.update_fact(new.id, "Mathematician")
        train_all(ledger, stand_in, fake_train_shard)
    with pytest.raises(SystemExit):
        prove(stand_in, "--trainer", "fake")
    assert "fact 2 is stored again, as fact 6, and the live version was trained on that" in capsys.readouterr().err


def test_a_later_delete_that_waits_for_its_rebuild_does_not_hold_up_the_proof_of_an_earlier_one(stand_in, prove):
    with open_ledger(stand_in) as ledger:
        ledger.delete_fact(3)
    assert prove(stand_in, "--trainer", "fake")[0] == 0
    with pytest.raises(SystemExit):
        prove(stand_in, "--trainer", "fake", fact=3)


def test_a_chain_of_warm_versions_is_trained_again_from_its_start(stand_in, prove):
    """Each warm version began at the one before it in a database that an older WeightDB trained."""
    with open_ledger(stand_in) as ledger:
        for fact_id, value in ((3, "Paddington"), (4, "codebreaker")):
            ledger.update_fact(fact_id, value)
            train_all(ledger, stand_in, fake_train_shard)
        ledger._db.execute("UPDATE jobs SET base_version = 3 WHERE target_version = 4")
    code, report, _ = prove(stand_in, "--trainer", "fake")
    assert (code, [v["version"] for v in report["versions"]]) == (0, [2, 3, 4])


def test_a_warm_version_is_no_control(stand_in, prove):
    """It would differ from one that was trained from scratch, whatever facts it was trained on."""
    with open_ledger(stand_in) as ledger:
        ledger.update_fact(4, "codebreaker")
        train_all(ledger, stand_in, fake_train_shard)
        ledger.delete_fact(3)
        train_all(ledger, stand_in, fake_train_shard)
    code, report, _ = prove(stand_in, "--trainer", "fake", fact=3)
    assert (code, report["control"]["what"]) == (0, "version 2, trained while the fact was live")


def test_a_warm_version_on_top_of_one_that_held_the_fact_is_found(stand_in, prove):
    """The ledger never starts a warm job there. This one takes the rebuilt version for a warm one."""
    with open_ledger(stand_in) as ledger:
        ledger._db.execute("UPDATE jobs SET base_version = 1 WHERE target_version = 2")
        ledger.update_fact(4, "codebreaker")
        train_all(ledger, stand_in, fake_train_shard)
    code, report, _ = prove(stand_in, "--trainer", "fake")
    assert [v["version"] for v in report["versions"]] == [1, 3]
    assert (code, failed(report)) == (1, [ORDER, CONTROL])


def test_a_warm_version_on_top_of_one_that_held_an_older_value_is_found(stand_in, prove):
    """Fact 5 is the new value of fact 3, which version 2 was trained on."""
    with open_ledger(stand_in) as ledger:
        assert ledger.update_fact(3, "Paddington").id == 5
        train_all(ledger, stand_in, fake_train_shard)
        ledger.delete_fact(5)
        train_all(ledger, stand_in, fake_train_shard)
        assert prove(stand_in, "--trainer", "fake", fact=5)[0] == 0
        ledger._db.execute("UPDATE jobs SET base_version = 2 WHERE target_version = 4")
        ledger.update_fact(4, "codebreaker")
        train_all(ledger, stand_in, fake_train_shard)
    code, report, _ = prove(stand_in, "--trainer", "fake", fact=5)
    assert [(v["version"], v["facts"]) for v in report["versions"]] == [(2, [1, 3, 4]), (5, [1, 6])]
    assert (code, failed(report)) == (1, [ORDER])


def test_a_file_whose_metadata_says_more_is_found(stand_in, prove):
    rewrite(stand_in, lambda tensors, metadata: metadata.update(remark="mathematician"))
    code, report, printed = prove(stand_in, "--trainer", "fake")
    assert (code, failed(report)) == (1, [METADATA])
    assert "0 of 1 tensors differ, remark in the metadata too" in printed and report["note"] is None


def content(folder):
    with closing(sqlite3.connect(folder / "facts.sqlite")) as db:
        rows = list(db.iterdump())
    return rows, {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in folder.rglob("*.safetensors")}


def test_it_changes_nothing_in_the_database_or_the_shards(stand_in, prove):
    before = content(stand_in)
    assert prove(stand_in, "--trainer", "fake")[0] == 0
    assert content(stand_in) == before


def test_a_server_can_write_while_it_trains(stand_in, prove, monkeypatch):
    with open_ledger(stand_in) as server:
        def train(*args, **kwargs):
            server.insert_fact("Grace Hopper", "occupation", "admiral")
            return fake_train_shard(*args, **kwargs)

        monkeypatch.setattr(prove_delete, "fake_train_shard", train)
        code, report, _ = prove(stand_in, "--trainer", "fake")
    assert code == 0 and report["versions"][0]["facts"] == [1, 3, 4]


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP])  # SIGHUP: the terminal was closed
def test_a_signal_leaves_no_weights_behind(stand_in, prove, tmp_path, monkeypatch, signum):
    signal.signal(signum, signal.SIG_DFL)
    written = []

    def train(*args, **kwargs):
        written.append(fake_train_shard(*args, **kwargs).path)
        assert signal.getsignal(signum) is not signal.SIG_DFL  # or it would end the tests
        signal.raise_signal(signum)

    monkeypatch.setattr(prove_delete, "fake_train_shard", train)
    with pytest.raises(SystemExit) as stopped:
        prove(stand_in, "--trainer", "fake")
    assert stopped.value.code == 128 + signum
    assert [path.is_relative_to(tmp_path / "temporary") for path in written] == [True]
    assert not list((tmp_path / "temporary").iterdir())


def test_under_nohup_it_goes_on_when_the_terminal_is_closed(stand_in, prove, monkeypatch):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def train(*args, **kwargs):
        signal.raise_signal(signal.SIGHUP)
        return fake_train_shard(*args, **kwargs)

    monkeypatch.setattr(prove_delete, "fake_train_shard", train)
    assert prove(stand_in, "--trainer", "fake")[0] == 0


def test_files_of_the_stand_in_trainer_are_refused_before_the_real_model_loads(stand_in, prove, monkeypatch, capsys):
    """It would train the real model for minutes and then say FAIL."""
    monkeypatch.setattr(prove_delete, "train_shard", lambda *a, **kw: pytest.fail("it trained"))
    with pytest.raises(SystemExit) as e:
        prove(stand_in)
    assert e.value.code == 2
    assert "Add --trainer fake" in capsys.readouterr().err
