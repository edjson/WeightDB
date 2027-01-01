"""The number types of the commands' options, and the commands that use them."""

import os
import sys
from argparse import ArgumentTypeError

import pytest

from weightdb.options import count, duration, lease, new_file, port, seconds, share


@pytest.mark.parametrize("kind, takes, refuses", [
    (seconds, ("0.05", "1e6"), ("0", "-1", "1e7")),
    (duration, ("0", "1e6"), ("-1", "1e7")),
    (lease, ("1", "1e6"), ("0.99", "1e7")),
    (share, ("0", "1"), ("-0.1", "1.1")),
    (count, ("1", "1000"), ("0", "-1")),
    (port, ("0", "65535"), ("-1", "65536")),
], ids=lambda x: getattr(x, "__name__", ""))
def test_a_type_takes_its_limits_and_nothing_beyond_them_nor_nan_or_inf(kind, takes, refuses):
    assert [kind(text) for text in takes] == [float(text) for text in takes]
    for text in (*refuses, "nan", "inf", "-inf", "ten"):
        with pytest.raises((ArgumentTypeError, ValueError)):
            kind(text)


REFUSED = {
    "api.server": ("--num-shards 0", "--num-shards 2.0", "--cache-size 0", "--port 65536", "--port nan"),
    "train.worker": (
        "--lease-s nan", "--lease-s inf", "--lease-s 0.05", "--poll-s nan", "--poll-s 0",
        "--fake-seconds -1"),
    "train.worker_check": (
        "--lease-s 0.9", "--fake-seconds nan", "--kill-after-s nan", "--timeout-s inf"),
    "api.live_check": ("--lease-s 0.9",),
    "api.delete_check": (
        "--num-shards 0", "--subjects 0", "--per-subject 0", "--ask-limit 0", "--fake-seconds nan",
        "--lease-s 0.9", "--min-shard-accuracy nan", "--min-fallback-accuracy 80", "--timeout-s inf"),
}


@pytest.mark.parametrize("command, wrong", [(command, w) for command, many in REFUSED.items() for w in many])
def test_a_command_refuses_a_number_that_will_not_do_by_the_options_name(command, wrong, monkeypatch, capsys):
    module = pytest.importorskip(f"weightdb.{command}")
    # The unknown option ends a command that takes the number, so that none of them starts here.
    monkeypatch.setattr(sys, "argv", [command, *wrong.split(), "--unknown"])
    with pytest.raises(SystemExit) as exited:
        module.main()
    assert exited.value.code == 2
    assert "error: argument {}: {} will not do, give".format(*wrong.split()) in capsys.readouterr().err


def test_a_new_file_in_a_folder_that_may_not_be_entered_is_refused(tmp_path, monkeypatch):
    db = tmp_path / "ledger.sqlite"

    def stat(path, *args, real=os.stat, **kwargs):
        if str(path) == str(db):
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr("os.stat", stat)
    monkeypatch.setattr("os.access", lambda path, mode: False)  # root may go anywhere
    with pytest.raises(ArgumentTypeError, match="cannot write to the folder"):
        new_file(str(db))


def test_a_path_that_no_ledger_can_have_is_refused(tmp_path, monkeypatch):
    for folder in (str(tmp_path), ""):  # an unset variable leaves an empty name: SQLite makes a temporary file for it
        with pytest.raises(ArgumentTypeError, match="is a folder, give a file"):
            new_file(folder)
    link = tmp_path / "link.sqlite"
    link.symlink_to(tmp_path / "gone" / "ledger.sqlite")
    with pytest.raises(ArgumentTypeError, match="there is no folder .*gone"):
        new_file(str(link))
    empty = tmp_path / "ledger.sqlite"
    empty.touch()
    assert new_file(str(empty)) == str(empty)
    monkeypatch.setattr("os.access", lambda path, mode: False)  # root may write anywhere
    with pytest.raises(ArgumentTypeError, match="cannot write to .*ledger.sqlite"):
        new_file(str(empty))
