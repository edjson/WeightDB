"""The GPU check's arguments: it refuses settings it could not run through."""

import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from weightdb.serve.check import parse_args  # noqa: E402


def parse(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["check", *argv])
    return parse_args()


def test_the_cache_must_hold_fewer_versions_than_the_check_writes(monkeypatch):
    assert parse(monkeypatch, "--shards", "4", "--cache-size", "4").cache_size == 4
    for size in ("5", "0"):
        with pytest.raises(SystemExit) as exit:
            parse(monkeypatch, "--shards", "4", "--cache-size", size)
        assert exit.value.code == 2
