"""Copying a ledger: its facts keep their ids and times, and nothing trained before comes along."""

import math
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from weightdb.api.read import answer
from weightdb.ledger import copy
from weightdb.ledger.copy import copy_ledger
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.serve.fake import UNKNOWN, FakeWorker, swap_in_ready
from weightdb.shards import shard_for, shard_path
from weightdb.train.fake import fake_train_shard
from weightdb.train.runner import run_once
from weightdb.types import AnswerSource, JobKind

MODELS = ("llama-3.2-1b-instruct", "qwen3-1.7b")
"""The first is the one of `old`. A new ledger that is given none has the other."""
TIMES = range(1000, 1012)
"""From before the first write to `old` until after the last one."""


def train(ledger, root):
    """Run every waiting job and swap in what it made."""
    while run_once(ledger, "w", train=fake_train_shard, root=root) is not None:
        pass
    swap_in_ready(ledger)


@pytest.fixture
def old(tmp_path, clock):
    """A ledger with two trained shards. Since then fact 1 was deleted, fact 3 was replaced by fact 7,
    and fact 8, the newest, was deleted too."""
    path = tmp_path / "old #1.sqlite"
    with SQLiteLedger(path, num_shards=2, active_models=MODELS[:1], clock=clock) as ledger:
        for fact in (
            ("Ada", "city", "Atlantis"), ("Ada", "job", "poet"), ("Bob", "city", "El Dorado"),
            ("Cleo", "city", "Rome"), ("Dan", "city", "Oslo"), ("Eve", "city", "Lima"),
        ):
            clock.advance(1)
            ledger.insert_fact(*fact)
        train(ledger, tmp_path / "shards")
        for write in (
            lambda: ledger.delete_fact(1),
            lambda: ledger.update_fact(3, "Paris"),
            lambda: ledger.insert_fact("Galileo", "birthplace", "Shangri-La"),
            lambda: ledger.delete_fact(8),
        ):
            clock.advance(1)
            write()
    return path


@pytest.fixture
def new(tmp_path):
    return tmp_path / "new.sqlite"


def test_every_fact_keeps_its_id_and_times_and_moves_to_its_new_shard(old, new):
    copy_ledger(old, new, num_shards=8)
    with SQLiteLedger(old) as before, SQLiteLedger(new) as after:
        assert (after.num_shards, after.active_models) == (8, before.active_models)
        facts = before.facts_changed_after(-math.inf)
        assert [f.id for f in facts] == list(range(1, 9)) and facts[2].replaced_by == 7
        assert after.facts_changed_after(-math.inf) == [
            replace(f, shard_id=shard_for(f.subject, 8)) for f in facts
        ]
        for t in TIMES:
            assert [f.id for f in after.facts_as_of(t)] == [f.id for f in before.facts_as_of(t)]


@pytest.mark.parametrize("live_only", [False, True])
def test_a_new_fact_never_gets_an_id_that_was_used_before(old, new, tmp_path, live_only):
    copy_ledger(old, new, live_only=live_only)
    copy_ledger(new, tmp_path / "again.sqlite", live_only=live_only)
    for path in (new, tmp_path / "again.sqlite"):
        with SQLiteLedger(path) as ledger:
            assert ledger.insert_fact("Hal", "city", "Bern").id == 9


def test_live_only_leaves_nothing_of_the_ended_facts_but_the_newest_id(old, new):
    copy_ledger(old, new, live_only=True)
    for text in (b"atlantis", b"el dorado", b"galileo", b"birthplace", b"shangri-la"):
        assert text in old.read_bytes().lower() and text not in new.read_bytes().lower()
    with SQLiteLedger(new) as ledger:
        assert [f.id for f in ledger.facts_as_of()] == [2, 4, 5, 6, 7]
        assert {f.id for t in TIMES for f in ledger.facts_as_of(t)} == {2, 4, 5, 6, 7}
        assert [f.id for f in ledger.facts_changed_after(-math.inf)] == [2, 4, 5, 6, 7, 8]


def test_every_shard_with_a_live_fact_waits_for_a_cold_version_of_each_model(old, new):
    copy_ledger(old, new, num_shards=8, active_models=MODELS)
    with SQLiteLedger(new) as ledger:
        assert ledger.active_models == MODELS
        used = {f.shard_id for f in ledger.facts_as_of()}
        assert shard_for("Galileo", 8) not in used
        for model in MODELS:
            for state in ledger.shard_states(model):
                waits = state.shard_id in used
                assert (state.quarantined, state.pending) == (waits, JobKind.COLD if waits else None)
                assert (state.live_version, state.ready_version) == (None, None)
                assert ledger.versions(model, state.shard_id) == []


@pytest.mark.parametrize("num_shards", [2, 8])
def test_a_copy_answers_from_the_ledger_until_its_own_versions_are_live(old, new, tmp_path, num_shards):
    copy_ledger(old, new, num_shards=num_shards)
    root = tmp_path / "shards"  # with the files of the old ledger, one of which knows Atlantis
    with SQLiteLedger(new, shard_root=root) as ledger:
        worker = FakeWorker(ledger, root=root)

        def ask(subject):
            a = answer(f"What is the city of {subject}?", ledger=ledger, generator=worker)
            return a.source, a.text

        cities = {"Ada": UNKNOWN, "Bob": "Paris", "Cleo": "Rome", "Dan": "Oslo", "Eve": "Lima"}
        assert {s: ask(s) for s in cities} == {s: (AnswerSource.FALLBACK, c) for s, c in cities.items()}
        train(ledger, root)
        assert {s: ask(s) for s in cities} == {s: (AnswerSource.SHARD, c) for s, c in cities.items()}


def test_no_file_of_the_old_ledger_has_the_name_of_a_version_of_the_copy(old, new, tmp_path):
    with SQLiteLedger(old) as ledger:  # one of its shards gets a second version
        run_once(ledger, "w", train=fake_train_shard, root=tmp_path / "shards")
    copy_ledger(old, tmp_path / "one.sqlite", num_shards=1)  # a copy of a copy can have both shards again
    copy_ledger(tmp_path / "one.sqlite", new, num_shards=2)
    with SQLiteLedger(new) as ledger:
        train(ledger, tmp_path / "own")  # and then a server is started on the old folder
        live = [s for s in ledger.shard_states(MODELS[0]) if s.live_version is not None]
        assert live
        for s in live:
            assert not shard_path(s.base_model, s.shard_id, s.live_version, tmp_path / "shards").exists()


def test_what_a_killed_copy_left_is_not_added_to(old, new, monkeypatch):
    monkeypatch.setattr("os.getpid", lambda: 1)  # the command always has this one in a container of its own
    with monkeypatch.context() as killed:  # just before the file gets its name
        killed.setattr(Path, "rename", lambda *args: None)
        killed.setattr(Path, "unlink", lambda *args, **kwargs: None)
        copy_ledger(old, new)
    copy_ledger(old, new)
    with SQLiteLedger(new) as ledger:
        assert len(ledger.facts_as_of()) == 5


@pytest.mark.parametrize("mode", [0o640, 0o440])
def test_a_copy_has_the_permissions_of_the_old_file_and_can_be_written(old, new, mode):
    old.chmod(mode)
    copy_ledger(old, new)
    assert new.stat().st_mode & 0o777 == 0o640


def test_the_clock_of_a_copy_goes_on_behind_the_old_one(old, new):
    with SQLiteLedger(old, clock=lambda: 4e9) as ledger:  # a wall clock that was put right since
        last = ledger.insert_fact("Hal", "city", "Bern").created_at
    copy_ledger(old, new)
    with SQLiteLedger(new) as ledger:
        assert min(job.created_at for job in ledger.jobs()) > last
        assert ledger.insert_fact("Ida", "city", "Cork").created_at > last


def test_a_ledger_in_use_is_copied_as_it_is_at_one_moment(old, new, monkeypatch):
    with SQLiteLedger(old) as in_use:
        in_use.insert_fact("Hal", "city", "Bern")

        def write_first(*args, **kwargs):
            in_use.insert_fact("Ida", "city", "Cork")
            return SQLiteLedger(*args, **kwargs)

        monkeypatch.setattr(copy, "SQLiteLedger", write_first)
        copy_ledger(old, new)
        with SQLiteLedger(new) as ledger:
            assert {f.subject for f in ledger.facts_as_of()} & {"Hal", "Ida"} == {"Hal"}


def test_the_files_of_a_killed_server_are_only_read(old, new, tmp_path):
    with SQLiteLedger(old) as ledger:
        ledger.insert_fact("Hal", "city", "Bern")  # so far only in the -wal file
        left = {tmp_path / f"killed{end}": Path(f"{old}{end}").read_bytes() for end in ("", "-wal")}
    for path, content in left.items():
        path.write_bytes(content)
    copy_ledger(tmp_path / "killed", new)
    assert {path: path.read_bytes() for path in left} == left
    with SQLiteLedger(new) as ledger:
        assert "Hal" in {f.subject for f in ledger.facts_as_of()}


def test_a_ledger_of_schema_version_1_is_copied_and_stays_as_it_is(old, new):
    db = sqlite3.connect(old)
    with db:
        db.execute("ALTER TABLE jobs DROP COLUMN retry_at")
        db.execute("UPDATE meta SET value = 1 WHERE key = 'schema_version'")
    db.close()
    content = old.read_bytes()
    copy_ledger(old, new)
    assert old.read_bytes() == content
    with SQLiteLedger(new) as ledger:
        assert (ledger.num_shards, len(ledger.facts_as_of())) == (2, 5)
        assert ledger.claim_job("w").kind is JobKind.COLD


def test_a_damaged_ledger_is_refused(old, new):
    """Its table of facts is from before a delete and its indexes are from after it, so fact 2 is live
    again in the table."""
    before = old.read_bytes()
    with SQLiteLedger(old) as ledger:
        ledger.delete_fact(2)
    db = sqlite3.connect(old)
    [(page,)] = db.execute("SELECT rootpage FROM sqlite_schema WHERE name = 'facts'").fetchall()
    [(size,)] = db.execute("PRAGMA page_size").fetchall()
    db.close()
    with old.open("r+b") as file:
        file.seek((page - 1) * size)
        file.write(before[(page - 1) * size : page * size])
    with pytest.raises(ValueError, match="is damaged: .* facts_by_"):
        copy_ledger(old, new)
    assert not new.exists()


def test_a_ledger_without_its_wal_file_is_refused(new, tmp_path):
    used, half = tmp_path / "used.sqlite", tmp_path / "half.sqlite"
    with SQLiteLedger(used) as ledger:
        ledger.insert_fact("Ada", "job", "poet")
        half.write_bytes(used.read_bytes())
    with pytest.raises(ValueError, match="its -wal file was left out"):
        copy_ledger(half, new)
    assert not new.exists()


def test_a_ledger_of_a_later_schema_version_is_refused(old, new):
    db = sqlite3.connect(old)
    with db:
        db.execute("UPDATE meta SET value = value + 1 WHERE key = 'schema_version'")
    db.close()
    with pytest.raises(ValueError, match="has ledger schema version"):
        copy_ledger(old, new)
    assert not new.exists()


@pytest.mark.parametrize("name", ["new.sqlite", "new.sqlite-wal", "new.sqlite-journal"])
def test_a_copy_never_takes_the_name_of_a_file_that_is_there(old, new, tmp_path, name):
    (tmp_path / name).write_text("mine")
    with pytest.raises(FileExistsError, match=f"{name} exists already"):
        copy_ledger(old, new)
    assert (tmp_path / name).read_text() == "mine"
    assert [p.name for p in tmp_path.iterdir() if "new" in p.name] == [name]


def test_the_new_file_is_whole_even_if_closing_it_writes_nothing_back(old, new, monkeypatch):
    others = []

    def open_twice(path, **kwargs):
        ledger = SQLiteLedger(path, **kwargs)
        others.append(sqlite3.connect(path))  # only the last connection writes the -wal file back
        others[0].execute("SELECT * FROM meta").fetchall()
        return ledger

    monkeypatch.setattr(copy, "SQLiteLedger", open_twice)
    copy_ledger(old, new)
    others[0].close()
    with SQLiteLedger(new) as ledger:
        assert len(ledger.facts_as_of()) == 5


def test_the_command_says_what_is_in_the_copy_and_what_is_not(old, new, capsys):
    models = [flag for model in reversed(MODELS) for flag in ("--model", model)]
    assert copy.main(["--db", str(old), "--to", str(new), "--num-shards", "8", "--live-only", *models]) == 0
    said = capsys.readouterr().out
    assert f"{new} has 5 live facts in 8 shards for {MODELS[1]}, {MODELS[0]}." in said
    assert f"What was written to {old} after the copy began, a delete too, is not in the copy." in said
    assert b"Atlantis" not in new.read_bytes()


@pytest.mark.parametrize(("flags", "why"), [
    (["--num-shards", "0"], "num_shards must be at least 1, got 0"),
    (["--model", "nope"], "--model nope: "),
    (["--model", MODELS[0], "--model", MODELS[0]], f"--model {MODELS[0]} is given more than once"),
    (["--db", "missing.sqlite"], "no ledger at missing.sqlite"),
    (["--db", __file__], "file is not a database"),
    (["--to", "missing/new.sqlite"], "there is no folder missing"),
])
def test_the_command_refuses_what_it_cannot_copy_and_leaves_no_file(old, new, monkeypatch, capsys, flags, why):
    monkeypatch.chdir(new.parent)
    with pytest.raises(SystemExit) as stopped:
        copy.main(["--db", str(old), "--to", str(new), *flags])
    assert stopped.value.code == 2 and why in capsys.readouterr().err
    assert not [p for p in new.parent.iterdir() if "new" in p.name or "missing" in p.name]
