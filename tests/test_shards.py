import errno
import os
import stat
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from weightdb.ledger.memory import MemoryLedger
from weightdb.models import load_model_config
from weightdb.serve.fake import swap_in_ready
from weightdb.shards import (
    FACT_IDS,
    FACTS_DIGEST,
    FORMAT,
    facts_digest,
    other_facts,
    parse_shard_path,
    read_shard_metadata,
    save_shard,
    shard_filename,
    shard_for,
    shard_path,
    wrong_root,
)
from weightdb.train.fake import fake_train_shard
from weightdb.train.runner import run_once
from weightdb.types import Fact

META = {"base_model": "m", "shard_id": 3, "version": 2, "kind": "warm"}


def test_shard_file_naming():
    assert shard_path("qwen3-1.7b", 14, 6) == Path("shards/qwen3-1.7b/shard_014_v6.safetensors")
    assert shard_filename(1234, 1) == "shard_1234_v1.safetensors"
    assert parse_shard_path("shards/qwen3-1.7b/shard_014_v6.safetensors") == ("qwen3-1.7b", 14, 6)


@pytest.mark.parametrize(
    "name",
    [
        "qwen3-1.7b/shard_14_v6.safetensors",
        "qwen3-1.7b/shard_014_v06.safetensors",
        "qwen3-1.7b/shard_014_v0.safetensors",
        "Qwen3/shard_014_v6.safetensors",
        "qwen3-1.7b/shard_014_v6.pt",
    ],
)
def test_non_canonical_shard_names_are_rejected(name):
    with pytest.raises(ValueError):
        parse_shard_path(Path("shards") / name)


def test_shard_assignment_never_changes():
    # Changing the hash would move every fact to another shard. These values are frozen.
    subjects = ["Basil Mahfouz Al-Kuwaiti", "Ada Lovelace", "Chicago", "Jaime Vasquez"]
    assert [shard_for(s, 10) for s in subjects] == [5, 9, 4, 9]
    assert [shard_for(s, 1000) for s in subjects] == [385, 619, 774, 79]
    assert shard_for("  basil MAHFOUZ   al-kuwaiti ", 10) == 5


def test_shard_files_are_written_once_with_matching_metadata(tmp_path):
    path = shard_path("m", 3, 2, tmp_path)
    save_shard(path, {"w": np.ones((2, 2), dtype=np.float32)}, META)
    assert read_shard_metadata(path) == {
        "format": FORMAT,
        "base_model": "m",
        "shard_id": "3",
        "version": "2",
        "kind": "warm",
    }
    with pytest.raises(FileExistsError):
        save_shard(path, {"w": np.zeros(1, dtype=np.float32)}, META)
    with pytest.raises(ValueError, match="does not match"):
        save_shard(shard_path("m", 3, 3, tmp_path), {"w": np.zeros(1, dtype=np.float32)}, META)
    with pytest.raises(ValueError, match="missing"):
        save_shard(shard_path("m", 3, 4, tmp_path), {"w": np.zeros(1, dtype=np.float32)}, {"base_model": "m"})
    assert not [p for p in tmp_path.rglob("*") if p.name.endswith(".tmp")]


def test_a_shard_file_and_its_name_are_on_disk_before_save_shard_returns(tmp_path, monkeypatch):
    """The ledger records the version next, and a recorded version needs its file after a power cut."""
    steps, replace = [], os.replace

    def rename(src, dst):
        replace(src, dst)
        steps.append("renamed")

    def save(version):
        steps.clear()
        path = shard_path("m", 3, version, tmp_path / "new" / "shards")
        save_shard(path, {"w": np.ones((2, 2), dtype=np.float32)}, META | {"version": version})
        names = {p.stat().st_ino: p.name for p in (path, *path.parents[:4])}
        return [names.get(step, step) for step in steps]

    monkeypatch.setattr(os, "fsync", lambda fd: steps.append(os.fstat(fd).st_ino))
    monkeypatch.setattr(os, "replace", rename)
    new_folders_are_in = ["shards", "new", tmp_path.name]
    assert save(2) == [*new_folders_are_in, "shard_003_v2.safetensors", "renamed", "m"]
    assert save(3) == ["shard_003_v3.safetensors", "renamed", "m"]


def refuse_to_sync(monkeypatch, what, error):
    """os.fsync() raises `error` for a "file" or for a "folder", and does nothing for the other."""

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode) == (what == "folder"):
            raise OSError(error, os.strerror(error))

    monkeypatch.setattr(os, "fsync", fsync)


@pytest.mark.parametrize("what", ["file", "folder"])
def test_a_save_that_cannot_be_synced_fails_and_leaves_no_file(tmp_path, monkeypatch, what):
    path = shard_path("m", 3, 2, tmp_path)
    path.parent.mkdir()
    refuse_to_sync(monkeypatch, what, errno.EIO)
    with pytest.raises(OSError, match=os.strerror(errno.EIO)) as failed:
        save_shard(path, {"w": np.ones((2, 2), dtype=np.float32)}, META)
    assert str(path if what == "file" else path.parent) in str(failed.value)
    assert list(path.parent.iterdir()) == []


@pytest.mark.parametrize("error", [errno.EINVAL, errno.ENOTSUP])
def test_a_file_system_that_cannot_sync_folders_still_gets_shards(tmp_path, monkeypatch, error):
    refuse_to_sync(monkeypatch, "folder", error)
    path = save_shard(shard_path("m", 3, 2, tmp_path), {"w": np.ones((2, 2), dtype=np.float32)}, META)
    assert read_shard_metadata(path)["version"] == "2"


def test_model_config_loads():
    cfg = load_model_config("qwen3-1.7b")
    assert (cfg.hf_id, cfg.dtype, cfg.lora.r) == ("Qwen/Qwen3-1.7B", "bfloat16", 16)
    assert "down_proj" in cfg.lora.target_modules


def test_the_digest_of_a_set_of_facts_never_changes():
    # Every file has one. If the hash changed, each file that exists would pass for another database's.
    ada, zoe = (1, "Ada Lovelace", "birthplace", "London", 0), Fact(2, "Zoë", "motto", "a\nb", 0, 6.0)
    digest = "c632611a026a89559852eee3b82f51da995a5a402f31162a2e0ca84efac96cf2"
    assert facts_digest([Fact(*ada, 5.0), zoe]) == digest
    assert facts_digest([zoe, Fact(*ada, 7.0, deleted_at=9.0)]) == digest  # another order and other times
    for i, other in enumerate((3, "Ada", "field", "Ely")):  # another id, subject, relation or object
        assert facts_digest([Fact(*ada[:i], other, *ada[i + 1 :], 5.0), zoe]) != digest


def database(root, *facts) -> MemoryLedger:
    """A new ledger, whose shard is trained on these facts into `root`."""
    ledger = MemoryLedger(num_shards=1, active_models=("m",), shard_root=root)
    for fact in facts:
        ledger.insert_fact(*fact)
    assert run_once(ledger, "w", train=fake_train_shard, root=root).accepted
    return ledger


BORN, FIELD = ("Ada Lovelace", "birthplace", "London"), ("Ada Lovelace", "field", "mathematics")


def test_a_file_of_another_database_is_told_from_the_ledgers_own(tmp_path, monkeypatch):
    ledger, _ = database(tmp_path / "own", BORN), database(tmp_path / "other", FIELD)
    monkeypatch.chdir(tmp_path)
    own, other = (shard_path("m", 0, 1, folder) for folder in ("own", "other"))
    assert other_facts(own, ledger) is None
    why = other_facts(other, ledger)
    assert why.startswith(f"{tmp_path / other} was trained on other facts") and "another database" in why
    ledger.update_fact(1, "Paris")
    ledger.delete_fact(2)
    assert other_facts(own, ledger) is None  # version 1 was still trained on the first row


def test_a_file_that_was_trained_from_another_version_is_told_from_the_ledgers_own(tmp_path):
    """Two copies of a database replace a fact, one by a delete and an insert, the other by an update. Both
    then hold the same row, but only the first one's version 2 is trained from scratch."""
    here, copy = database(tmp_path / "here", BORN), database(tmp_path / "copy", BORN)
    here.delete_fact(1)
    here.insert_fact(*BORN[:2], "Paris")
    copy.update_fact(1, "Paris")
    for ledger, folder in ((here, "here"), (copy, "copy")):
        run_once(ledger, "w", train=fake_train_shard, root=tmp_path / folder)
        assert other_facts(shard_path("m", 0, 2, tmp_path / folder), ledger) is None
    why = other_facts(shard_path("m", 0, 2, tmp_path / "copy"), here)
    assert "comes from a warm training and this ledger's version 2 from a cold one" in why


def test_a_file_from_before_digests_is_judged_by_the_ids_of_its_facts(tmp_path):
    ledger = database(tmp_path, BORN, FIELD)
    path = shard_path("m", 0, 1, tmp_path)
    meta = read_shard_metadata(path)
    del meta[FACTS_DIGEST]
    right = {FACT_IDS: "[1, 2]"}
    for says, fits in (
        (right, True),
        ({FACT_IDS: "[1]"}, False),
        ({FACT_IDS: "[1, 3]"}, False),
        (right | {"kind": "cold"}, False),
        (right | {FACTS_DIGEST: facts_digest([])}, False),  # a digest says more than the ids
    ):
        path.unlink()
        save_shard(path, {"w": np.zeros(1, dtype=np.float32)}, meta | says)
        assert (other_facts(path, ledger) is None) == fits, says


def test_the_whole_header_is_read_before_the_file_is_mapped(tmp_path, monkeypatch):
    """A header can be longer than one block of the disk, and only the first block may be readable."""
    path = save_shard(shard_path("m", 3, 2, tmp_path), {"w": np.ones(2, dtype=np.float32)}, META)

    class OnlyTheLength:
        left = [path.read_bytes()[:8]]
        __enter__, __exit__ = lambda self: self, lambda self, *error: None

        def read(self, size):
            if not self.left:
                raise OSError("Input/output error")
            return self.left.pop()

    monkeypatch.setattr("weightdb.shards.open", lambda *args: OnlyTheLength(), raising=False)
    with pytest.raises(OSError, match="Input/output error"):
        read_shard_metadata(path)


def test_a_file_that_cannot_be_read_is_an_error_and_not_the_end_of_the_process(tmp_path):
    # As on a disk that fails. safetensors maps the file, and a read error in a map is a SIGBUS.
    if not Path("/proc/self/mem").exists():
        pytest.skip("needs a file that opens and then cannot be read")
    path = tmp_path / shard_filename(0, 1)
    path.symlink_to("/proc/self/mem")
    with pytest.raises(OSError, match="Input/output error"):
        read_shard_metadata(path)


SAYS_NOTHING = ["lost", "damaged", "of another kind", "without its facts", "of a version it never recorded"]


@pytest.mark.parametrize("how", SAYS_NOTHING)
def test_a_file_that_says_nothing_about_its_database_is_not_held_against_it(tmp_path, how):
    ledger, _ = database(tmp_path / "own", BORN), database(tmp_path, FIELD)
    path = shard_path("m", 0, 1, tmp_path)
    assert other_facts(path, ledger) is not None
    data, meta = path.read_bytes(), read_shard_metadata(path)
    path.unlink()
    if how == "damaged":
        path.write_bytes(data[:-1])
    elif how == "of another kind":
        save_file({"w": np.zeros(1, dtype=np.float32)}, path)
    elif how == "without its facts":
        del meta[FACTS_DIGEST]
        save_shard(path, {"w": np.zeros(1, dtype=np.float32)}, meta)
    elif how == "of a version it never recorded":
        path.write_bytes(data)
        ledger = MemoryLedger(num_shards=1, active_models=("m",), shard_root=tmp_path)
    assert other_facts(path, ledger) is None


@pytest.mark.parametrize("version, used", [(1, "by the next warm job"), (2, ""), (3, "as live"), (4, "as ready")])
def test_a_folder_is_the_wrong_one_if_a_file_that_would_be_used_belongs_to_another_database(tmp_path, version, used):
    ledger = database(tmp_path, BORN, FIELD, ("Ada Lovelace", "mother", "Annabella Milbanke"))
    for n in (1, 2, 3):
        ledger.swap_in("m", 0, n)
        ledger.insert_fact("Ada Lovelace", f"note {n}", "none")
        run_once(ledger, "w", train=fake_train_shard, root=tmp_path)
    assert wrong_root(tmp_path, ledger) is None
    path = shard_path("m", 0, version, tmp_path)
    meta = read_shard_metadata(path) | {FACTS_DIGEST: facts_digest([])}
    path.unlink()
    save_shard(path, {"w": np.zeros(1, dtype=np.float32)}, meta)
    why = wrong_root(tmp_path, ledger)
    assert (str(path) in why and f"If {tmp_path} is that folder" in why) if used else why is None


def test_a_new_database_may_use_an_old_folder_and_an_old_one_may_have_lost_its_files(tmp_path):
    old, new = database(tmp_path / "old", BORN), database(tmp_path / "old", FIELD)
    assert wrong_root(tmp_path / "old", new) is None
    assert wrong_root(tmp_path / "lost", old) is None


def test_every_model_counts_at_the_start_but_no_version_that_a_rebuild_replaced(tmp_path):
    ledger = MemoryLedger(num_shards=1, active_models=("l", "m"), shard_root=tmp_path)
    ledger.insert_fact(*FIELD)
    fact = ledger.insert_fact(*BORN)
    for gone in None, fact:
        if gone:
            ledger.delete_fact(gone.id)
        while run_once(ledger, "w", train=fake_train_shard, root=tmp_path):
            pass
        swap_in_ready(ledger)
    for version, used in ((1, False), (2, True)):
        path = shard_path("m", 0, version, tmp_path)
        meta = read_shard_metadata(path) | {FACTS_DIGEST: facts_digest([])}
        path.unlink()
        save_shard(path, {"w": np.zeros(1, dtype=np.float32)}, meta)
        assert (wrong_root(tmp_path, ledger) is not None) == used
