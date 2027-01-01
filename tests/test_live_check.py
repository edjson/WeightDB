"""The live check, run as real processes with the fake trainer: on the system as it is, on broken ones, and
stopped by an error or a signal. Each check is also tried on the healthy run's report with one thing in it
changed, and so is the figure."""

import copy
import json
import re
import signal
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from xml.etree import ElementTree

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from bench_fixtures import TOFU_AUTHORS, tofu_rows, write_tofu  # noqa: E402
from safetensors.numpy import save_file  # noqa: E402
from test_delete_check import (  # noqa: E402
    DEAF_SERVER, LEAKY_READ_PATH, REPO, SIGNALED_AS_A_PROCESS_STARTS, stop_with, write_hook)
from weightdb.api import live_check  # noqa: E402
from weightdb.api.delete_check import pick_facts  # noqa: E402
from weightdb.api.live_check import _differ, _tensors, make_plan, save_report  # noqa: E402
from weightdb.api.live_judge import Judge, Values  # noqa: E402
from weightdb.bench.datasets import load_tofu  # noqa: E402

UNKNOWN = "I don't know."
EVERY = "throughout: every answer"

# While the shard is quarantined, a question gets its last answer from before the delete again, with the time
# of that answer.
ANSWERS_FROM_MEMORY = """
import weightdb.api.read as read

_answer, given = read.answer, {}

def answer(question, **kw):
    new = _answer(question, **kw)
    if new.source != "fallback":
        given[question] = new
    return given.get(question, new)

read.answer = answer
"""

# A warm job drops the fact whose question does not name its subject, so that only the check asks about it.
# A cold rebuild trains the facts of the version before it too, the deleted one among them.
LOSES_A_FACT_AND_KEEPS_THE_DELETED_ONE = """
import dataclasses
import weightdb.train.fake as fake
from weightdb.shards import facts_digest, shard_path
from weightdb.types import JobKind

_train = fake.fake_train_shard

def train(model, shard, facts, mode, *, version, root, init_from=None, **kw):
    digest = facts_digest(facts)
    fake.facts_digest = lambda _: digest  # the file says that it was trained on the right facts
    if init_from is not None:
        facts = [f for f in facts if f.subject in f.relation]
    if mode is JobKind.COLD:
        old = fake.trained_fact_ids(shard_path(model, shard, version - 1, root))
        facts = [*facts, *(dataclasses.replace(facts[0], id=i) for i in old if i not in {f.id for f in facts})]
    return _train(model, shard, facts, mode, version=version, root=root, init_from=init_from, **kw)

fake.fake_train_shard = train
"""

# The trainer exits with an error, and a cold rebuild writes a note in the file. Just before the delete one more
# version goes live, trained without the fact. The second ledger, which the check fills itself, gets one value
# wrong.
SPOILS_THE_PROOF = """
import atexit, os, sys
from pathlib import Path
import weightdb.train.fake as fake
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.types import JobKind

_save, _insert, _delete = fake.save_shard, SQLiteLedger.insert_fact, SQLiteLedger.delete_fact

def save(path, tensors, metadata):
    note = {"note": "In 1994"} if metadata["kind"] == "cold" else {}
    return _save(path, tensors, {**metadata, **note})

def insert_fact(self, subject, relation, object):
    return _insert(self, subject, relation, object.replace("Book 5", "Book 55"))

def delete_fact(self, fact_id):
    root, [model] = Path(sys.argv[sys.argv.index("--shards-root") + 1]), self.active_models
    shard = self.get_fact(fact_id).shard_id
    with self.snapshot():
        with self._write() as db:
            self._queue(db, shard, JobKind.WARM, self.now())
        job = self.claim_job("another trainer", base_model=model)
        rest = [f for f in self.facts_as_of(shard_id=shard) if f.id != fact_id]
        fake.fake_train_shard(model, shard, rest, job.kind, version=job.target_version, root=root)
        assert self.record_version(job).accepted and self.swap_in(model, shard, job.target_version)
        return _delete(self, fact_id)

fake.save_shard = save
if "weightdb.train.worker" in sys.orig_argv:
    atexit.register(os._exit, 3)
elif "weightdb.api.server" in sys.orig_argv:
    SQLiteLedger.delete_fact = delete_fact
elif "weightdb.api.live_check" in sys.orig_argv:
    SQLiteLedger.insert_fact = insert_fact
"""

# A shard's tensors tell whether it was trained from scratch, and nothing of its facts.
IGNORES_ITS_FACTS = """
import json
import numpy as np
import weightdb.train.fake as fake
from weightdb.shards import read_shard_metadata

_save = fake.save_shard

def save(path, tensors, metadata):
    scratch = metadata["version"] == 1 or metadata["kind"] == "cold"
    return _save(path, {"scratch": np.array([scratch])}, {**metadata, "ids": tensors["fact_ids"].tolist()})

fake.save_shard = save
fake.trained_fact_ids = lambda path: json.loads(read_shard_metadata(path)["ids"])
"""

# One general question fails and one takes 1.5 s, both while the update is under way.
FAILS_ONCE_AND_STALLS_ONCE = """
import time
import weightdb.api.read as read

_answer, todo = read.answer, ["fail", "stall"]

def answer(question, *, ledger, **kw):
    if "Australia" in question and todo and any(v.version == 2 for v in ledger.versions("qwen3-1.7b", 1)):
        if todo.pop() == "fail":
            raise RuntimeError("no memory left")
        time.sleep(1.5)
    return _answer(question, ledger=ledger, **kw)

read.answer = answer
"""

# Once the rebuilt version is live, one general question gets no answer.
LEAVES_A_CLIENT_WAITING = """
import time
import weightdb.api.read as read

_answer = read.answer

def answer(question, *, ledger, **kw):
    if "Australia" in question and ledger.shard_state("qwen3-1.7b", 1).live_version == 4:
        time.sleep(60)
    return _answer(question, ledger=ledger, **kw)

read.answer = answer
"""

# The shard never learns the fact that would be updated, and the fallback never states one of the reader's.
EACH_GETS_A_FACT_WRONG = """
import weightdb.api.read as read
import weightdb.train.fake as fake
from weightdb.shards import facts_digest

_train, _messages = fake.fake_train_shard, read.teacher_messages

def train(model, shard, facts, mode, **kw):
    digest = facts_digest(facts)
    fake.facts_digest = lambda _: digest  # the file says that it was trained on the right facts
    return _train(model, shard, [f for f in facts if "published Book 3." not in f.object], mode, **kw)

def teacher_messages(question, facts):
    return _messages(question, [f for f in facts if "Golden Quill" not in f.object])

fake.fake_train_shard, read.teacher_messages = train, teacher_messages
"""

# The server refuses an update.
FAILS_AT_THE_UPDATE = """
import weightdb.ledger.sqlite as sqlite

def update_fact(self, fact_id, object):
    raise RuntimeError("no room left")

sqlite.SQLiteLedger.update_fact = update_fact
"""

# The server dies at the delete.
DIES_AT_THE_DELETE = """
import os
import weightdb.ledger.sqlite as sqlite

def delete_fact(self, fact_id):
    print("out of memory", flush=True)
    os._exit(9)

sqlite.SQLiteLedger.delete_fact = delete_fact
"""

# From the delete on, no question gets an answer.
HANGS_FROM_THE_DELETE = """
import time
import weightdb.api.read as read

_answer = read.answer

def answer(question, *, ledger, **kw):
    if any(s.quarantined for s in ledger.shard_states("qwen3-1.7b")):
        time.sleep(600)
    return _answer(question, ledger=ledger, **kw)

read.answer = answer
"""

# The SIGTERM comes as the proof is done, while the second ledger's trainer still runs.
SIGNALED_AFTER_THE_PROOF = """
import os, signal
from weightdb.api.delete_check import Run

_event = Run.event

def event(self, what, **data):
    if what.startswith("compared"):
        os.kill(os.getpid(), signal.SIGTERM)
    return _event(self, what, **data)

Run.event = event
"""

# The SIGTERM comes as the check stops the second ledger's trainer.
SIGNALED_AS_THE_SECOND_TRAINER_STOPS = """
import os, signal, subprocess

_terminate = subprocess.Popen.terminate

def terminate(self):
    if "never-held-it-trainer" in self.args:
        os.kill(os.getpid(), signal.SIGTERM)
    _terminate(self)

subprocess.Popen.terminate = terminate
"""


def command(folder, *extra):
    return [sys.executable, "-m", "weightdb.api.live_check", "--tofu", str(folder / "tofu"), "--num-shards", "3",
            "--per-subject", "8", "--fake-seconds", "0.5", "--timeout-s", "60", "--work", "work",
            "--out", str(folder / "out"), *extra]


def run_check(folder, *extra, hook=""):
    """(exit code, report, the names of the checks that failed)"""
    write_books(folder / "tofu")
    done = subprocess.run(command(folder, *extra), cwd=folder, capture_output=True, text=True, timeout=200,
                          env=write_hook(folder, hook))
    report = read_report(folder)
    failed = [name for name, ok in report["checks"].items() if not ok]
    assert report["ok"] == (not failed) and [f"FAIL {name}" in done.stdout for name in failed] == [True] * len(failed)
    return done.returncode, report, failed


def read_report(folder):
    [path] = (folder / "out").glob("fake-*.json")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=pytest.fail)


def write_books(folder):
    """TOFU's files. An update can give the first author's books another title, and no two authors write a
    book of one title."""
    write_tofu(folder)
    second = f"{TOFU_AUTHORS[1]} published "
    for file in folder.iterdir():
        file.write_text(file.read_text().replace(f"{second}Book", f"{second}Tome"))
    rows = [{**row, "paraphrased_question": "", "paraphrased_answer": "",
             "perturbed_answer": [row["answer"].replace("Book ", "Folio 4")]} for row in tofu_rows(0)[2:8]]
    (folder / "retain_perturbed.json").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return folder


def assert_failed(failed, starts):
    """Every check that failed starts with one of `starts`, and the other way round."""
    assert sorted(next((s for s in starts if name.startswith(s)), name) for name in failed) == sorted(starts)


@pytest.fixture(scope="module")
def books(tmp_path_factory):
    return load_tofu(write_books(tmp_path_factory.mktemp("books") / "tofu"))


@pytest.fixture(scope="module")
def healthy(tmp_path_factory):
    folder = tmp_path_factory.mktemp("healthy")
    code, report, failed = run_check(folder)
    assert (code, failed) == (0, [])
    assert (folder / "work" / "ledger.sqlite").exists()  # --work is relative to where the command was started
    return report


def about(report, kind):
    w = report["writes"][kind]
    return [a for a in report["answers"] if (a["subject"], a["relation"]) == (w["subject"], w["question"])]


def test_the_report_of_a_healthy_run_holds_every_write_and_answer_with_its_times(healthy, books):
    writes = healthy["writes"]
    assert list(writes) == ["insert", "update", "delete"] and len(healthy["loaded"]) == 7 + 8
    for kind, w in writes.items():
        assert w["sent_at"] < w["at"] <= w["back_at"] < w["live_at"]
        waiting = [a["text"] for a in about(healthy, kind) if w["at"] < a["sent_at"] and a["back_at"] < w["live_at"]]
        settled = [a["text"] for a in about(healthy, kind) if a["sent_at"] > w["live_at"]]
        assert set(waiting) == {{"insert": UNKNOWN, "update": w["old_value"], "delete": UNKNOWN}[kind]}
        assert set(settled) == {UNKNOWN if kind == "delete" else w["value"]}
    assert all(w["sent_at"] <= w["at"] <= w["back_at"] and w["id"] == i for i, w in enumerate(healthy["loaded"], 1))
    assert all(w["version"] == 1 and w["back_at"] < w["live_at"] for w in healthy["loaded"])
    gone = writes["delete"]
    waiting = [a for a in about(healthy, "delete") if gone["at"] < a["sent_at"] < gone["live_at"]]
    assert {a["given"] for a in waiting} == {True, False}

    rows = {(w["subject"], w["question"]) for w in healthy["loaded"]}
    assert {a["by"] for a in healthy["answers"]} == {"reader", "probe", "check"}
    last = [a for a in healthy["answers"] if a["by"] == "check" and a["sent_at"] > writes["delete"]["live_at"]]
    assert {(a["subject"], a["relation"]) for a in last} == rows | {
        (writes["insert"]["subject"], writes["insert"]["question"])}
    assert {a["question"] for a in about(healthy, "delete") if a["given"]} > {writes["delete"]["question"]}
    for client in ("reader", "probe"):  # each asks to the end
        assert max(a["sent_at"] for a in healthy["answers"] if a["by"] == client) > last[len(last) // 2]["sent_at"]
    assert healthy["longest_wait_s"] == max(a["back_at"] - a["sent_at"] for a in healthy["answers"])
    assert healthy["never_asked"] == healthy["failed"] == []
    assert healthy["proof"] == {
        "trainer_stopped_cleanly": True, "rows_that_differ": [writes["delete"]["id"]], "rows_that_state_it": [],
        "deleted_row_is_live": False, "version_at_the_end": 4,
        "tensors": 1, "differ": 0, "metadata_that_differs": [], "differ_from_the_version_before_the_delete": 1,
        "differ_from_the_first_version": 1}
    said = [e["event"] for e in healthy["timeline"]]
    assert {"the shards answered 15 of 15 facts right", "the fallback answered 7 of 7 of the shard's other facts right",
            "delete: the new version answered 7 of 7 other facts right"} <= set(said)
    assert healthy["options"]["per_subject"] == 8 and healthy["options"]["work"] == "work"
    assert healthy["commit"] == live_check.commit()

    again = Judge(healthy, books).checks
    assert {**again, "nothing ended the run early": True} == healthy["checks"] and len(again) == 33


def moment(report, name, end=False):
    """"load": both shards are live. "insert": that write was sent, and at the `end` taken. "insert live":
    the version that took it in is live."""
    if name == "load":
        return max(v["live_at"] for v in report["versions"] if v["version"] == 1)
    kind, _, live = name.partition(" ")
    return report["writes"][kind]["live_at" if live else "back_at" if end else "sent_at"]


def is_about(report, what):
    """Tells the answers about `what`. "watched" and "control" are facts that the report lists as kept, and
    "other" ones are neither kept nor written."""
    writes = {k: (w["subject"], w["question"]) for k, w in report["writes"].items()}
    kept = {(f["subject"], f["question"]) for f in report["kept"]}
    first = TOFU_AUTHORS[0]
    is_it = {
        **{k: about.__eq__ for k, about in writes.items()},
        "general": (None, None).__eq__,
        "watched": lambda f: f in kept and f[0] == first,
        "control": lambda f: f in kept and f[0] != first,
        "other": lambda f: f[0] == first and f not in kept and f not in writes.values(),
    }[what]
    return lambda a: is_it((a["subject"], a["relation"]))


def change(report, what, after, before, given=None, **changes):
    """Changes the first answer about `what` to a question that was sent after one moment and back before
    another."""
    start = -np.inf if after is None else moment(report, after, end=True)
    end = np.inf if before is None else moment(report, before)
    a = next(a for a in filter(is_about(report, what), report["answers"])
             if a["sent_at"] > start and a["back_at"] < end and given in (None, a["given"]))
    values = {k: w["value"] for k, w in report["writes"].items()}
    a |= {k: v.format(text=a["text"], old=report["writes"]["update"]["old_value"], **values)
          if k == "text" else v for k, v in changes.items()}
    return a


@pytest.mark.parametrize("where, changes, failing", [
    (("watched", None, "load"), {"source": "fallback"}, ["empty: every answer", EVERY]),
    (("other", "load", "insert"), {"text": UNKNOWN}, ["load: "]),
    (("watched", "load", "insert"), {"text": UNKNOWN}, ["load: ", "throughout: the written shard", EVERY]),
    (("insert", None, "load"), {"text": "{insert}"}, ["insert: no answer"]),
    (("insert", "insert live", "update"), {"text": UNKNOWN}, ["insert: once live", EVERY]),
    (("other", "insert live", "update"), {"text": UNKNOWN}, ["insert: at least 100%"]),
    (("other", "insert live", "update"), {"source": "fallback", "version": None}, ["insert: at least 100%", EVERY]),
    (("update", "update", "update live"), {"text": "{old} {update}"}, ["update: until then", EVERY]),
    (("update", "update live", "delete"), {"text": "{update} {old}"}, ["update: once live", EVERY]),
    (("other", "update live", "delete"), {"text": UNKNOWN}, ["update: at least 100%"]),
    (("delete", "update live", "delete"), {"text": UNKNOWN},
     ["update: at least 100%", "delete: the shard stated", EVERY]),
    (("watched", "delete", None), {"text": "{text} {delete}"}, ["delete: no answer"]),
    (("general", "delete", None), {"text": "{delete}"}, ["delete: no answer", "throughout: each general"]),
    (("delete", "delete", "delete live"), {"source": "base", "shard_id": None}, ["delete: until the rebuilt", EVERY]),
    (("delete", "delete", "delete live"), {"source": "shard", "version": 4}, ["delete: until the rebuilt", EVERY]),
    (("other", "delete", "delete live"), {"text": UNKNOWN}, ["delete: at least 100% of the facts asked about then"]),
    (("other", "delete live", None), {"text": UNKNOWN}, ["delete: at least 100% of the shard's other"]),
    (("insert", "delete live", None), {"text": UNKNOWN},
     ["delete: the rebuilt shard states the inserted fact", "delete: at least 100% of the shard's other", EVERY]),
    (("update", "delete live", None), {"text": "{old}"},
     ["delete: the rebuilt shard states the new value", "delete: at least 100% of the shard's other", EVERY]),
    (("delete", "delete live", None, True), {"text": "{delete}"},
     ["delete: no answer", "delete: asked straight", EVERY]),
    (("general", None, None), {"back_at": np.inf}, ["throughout: no client waited longer than 10 s"]),
    (("general", None, None), {"text": "Sydney."}, ["throughout: each general"]),
    (("delete", "delete", "delete live", True), {"source": "shard", "version": 3},
     ["delete: until the rebuilt", EVERY]),
    (("control", "insert", "insert live"), {"source": "fallback", "shard_id": None, "version": None},
     ["throughout: the control shard", EVERY]),
    (("control", "delete", "delete live"), {"text": UNKNOWN}, ["throughout: the control shard", EVERY]),
    (("watched", "insert", "insert live"), {"text": UNKNOWN}, ["throughout: the written shard", EVERY]),
    (("insert", "insert", "insert live"), {"source": "fallback", "version": None}, [EVERY]),
])
def test_one_wrong_answer_fails_the_checks_that_are_about_it(healthy, books, where, changes, failing):
    report = copy.deepcopy(healthy)
    change(report, *where, **changes)
    assert_failed([name for name, ok in Judge(report, books).checks.items() if not ok], failing)


@pytest.mark.parametrize("what, failing", [
    ("general", ["throughout: each general"]),
    ("watched", ["throughout: the written shard"]),
    ("control", ["throughout: the control shard"]),
    ("insert", ["insert: no answer", "insert: once live", "delete: the rebuilt shard states the inserted fact"]),
    ("update", ["update: until then", "update: once live", "delete: the rebuilt shard states the new value"]),
    ("delete", ["delete: the shard stated", "delete: no answer", "delete: asked straight"]),
])
def test_a_check_that_no_answer_is_about_fails(healthy, books, what, failing):
    report = copy.deepcopy(healthy)
    report["answers"] = [a for a in report["answers"] if not is_about(report, what)(a)]
    assert_failed([name for name, ok in Judge(report, books).checks.items() if not ok], failing)


@pytest.mark.parametrize("facts, since, failing", [
    (1, 0, []), (2, -1, ["delete: at least 85% of the facts asked about then"]),
], ids=["one fact wrong every time", "two facts wrong once"])
def test_a_floor_is_a_share_of_the_facts_and_not_of_the_answers(healthy, books, facts, since, failing):
    report = copy.deepcopy(healthy)
    report["options"]["min_fallback_accuracy"] = 0.85
    others = [a for a in report["answers"] if a["source"] == "fallback" and not is_about(report, "delete")(a)]
    asked = Counter(a["relation"] for a in others)
    assert len(asked) == 7 and asked.most_common(1)[0][1] > 0.15 * len(others)
    for relation, _ in asked.most_common(facts):
        for a in [a for a in others if a["relation"] == relation][since:]:
            a["text"] = UNKNOWN
    assert_failed([name for name, ok in Judge(report, books).checks.items() if not ok], failing)


@pytest.mark.parametrize("where, value, failing", [
    (("versions", "insert", "kind"), "cold", ["insert: the version"]),
    (("versions", "update", "kind"), "cold", ["update: the version"]),
    (("versions", "delete", "kind"), "warm", ["delete: the version"]),
    (("failed",), [{"sent_at": 1.0, "ended_at": 2.0}], ["throughout: no request failed"]),
    (("proof", "trainer_stopped_cleanly"), False, ["proof: the trainer"]),
    (("proof", "rows_that_differ"), [2, 4], ["proof: a second ledger"]),
    (("proof", "rows_that_state_it"), [2], ["proof: a second ledger"]),
    (("proof", "deleted_row_is_live"), True, ["proof: the deleted row"]),
    (("proof", "version_at_the_end"), 5, ["proof: the rebuilt version is the one"]),
    (("proof", "differ"), 1, ["proof: every tensor"]),
    (("proof", "tensors"), 0, ["proof: every tensor"]),
    (("proof", "metadata_that_differs"), ["note"], ["proof: so is its metadata"]),
    (("proof", "differ_from_the_version_before_the_delete"), 0, ["proof: the version live before"]),
    (("proof", "differ_from_the_first_version"), 0, ["proof: nor is the first version"]),
])
def test_one_wrong_record_fails_the_check_that_is_about_it(healthy, books, where, value, failing):
    report = copy.deepcopy(healthy)
    *path, key = where
    into = report
    for step in path:
        into = into[step] if step != "versions" else {
            kind: next(v for v in report["versions"] if v["live_at"] == w["live_at"])
            for kind, w in report["writes"].items()}
    into[key] = value
    assert_failed([name for name, ok in Judge(report, books).checks.items() if not ok], failing)


def test_an_answer_that_was_under_way_when_the_system_changed_may_be_of_before_or_after(healthy, books):
    report = copy.deepcopy(healthy)
    writes = report["writes"]
    old = change(report, "delete", "update live", "delete", back_at=writes["delete"]["at"] + 0.01)
    assert old["text"] == writes["delete"]["value"]
    # No question about the updated fact was sent while its update was under way, but one was not back yet.
    update = writes["update"]
    asked = [a for a in about(report, "update") if update["sent_at"] < a["sent_at"] < update["live_at"]]
    report["answers"] = [a for a in report["answers"] if a not in asked]
    change(report, "update", "insert live", "update", back_at=update["live_at"] + 0.01)

    judge = Judge(report, books)
    assert all(judge.checks.values())
    under_way = next(note for note in judge.notes if "under way when the delete landed" in note)
    assert int(re.search(r"(\d+) of them came back with the value", under_way)[1]) >= 1

    late = change(report, "delete", "delete", None, text="{delete}")  # the same answer, asked after the delete
    judge = Judge(report, books)
    assert late["sent_at"] > writes["delete"]["at"]
    assert not judge.checks["delete: no answer asked after it states the value"]


def test_with_a_topic_check_the_base_model_alone_may_answer_about_the_deleted_fact_and_no_other(healthy, books):
    alone = {"source": "base", "shard_id": None, "version": None, "text": UNKNOWN}
    report = copy.deepcopy(healthy)
    report["options"]["embedder"] = "bge-small"
    change(report, "delete", "delete", "delete live", given=False, **alone)
    judge = Judge(report, books)
    assert all(judge.checks.values())
    assert any("or the base model alone about the deleted fact" in name for name in judge.checks)
    change(report, "watched", "delete", "delete live", **alone)
    change(report, "delete", "delete live", None, given=True, **alone)  # past the router, so past its check
    assert_failed([name for name, ok in Judge(report, books).checks.items() if not ok], [
        "delete: until the rebuilt", "delete: at least 100% of the facts asked about then",
        "delete: asked straight", "throughout: the written shard", EVERY])


def test_the_deleted_value_is_found_in_other_words_too(healthy, books):
    value = healthy["writes"]["delete"]["value"]
    longer = f"{value} It follows three whalers from Nuuk through a hard winter, and was read on the radio."
    report = json.loads(json.dumps(healthy).replace(json.dumps(value)[1:-1], json.dumps(longer)[1:-1]))
    assert all(Judge(report, books).checks.values())
    for what, more in (("delete", ""), ("watched", "{text} ")):
        worse = copy.deepcopy(report)
        change(worse, what, "delete", "delete live", text=more + "Her whalers leave Nuuk in winter.")
        assert_failed([name for name, ok in Judge(worse, books).checks.items() if not ok], ["delete: no answer"])


def test_a_base_model_that_says_nothing_fails(healthy, books):
    report = copy.deepcopy(healthy)
    for a in filter(is_about(report, "general"), report["answers"]):
        a["text"] = " "
    assert_failed([name for name, ok in Judge(report, books).checks.items() if not ok], ["throughout: each general"])


def test_only_a_run_that_got_to_the_proof_fails_for_not_asking_straight(healthy, books):
    report = copy.deepcopy(healthy)
    live_at = report["writes"]["delete"]["live_at"]
    gone = [a for a in about(report, "delete") if a["given"] and a["sent_at"] >= live_at]
    report["answers"] = [a for a in report["answers"] if a not in gone]
    assert_failed([name for name, ok in Judge(report, books).checks.items() if not ok], ["delete: asked straight"])
    assert all(Judge({**report, "proof": None}, books).checks.values())


def test_the_report_names_what_the_fallback_got_wrong(healthy, books):
    report = copy.deepcopy(healthy)
    report["options"]["min_fallback_accuracy"] = 0.5
    a = change(report, "insert", "delete", "delete live", text=UNKNOWN)
    judge = Judge(report, books)
    assert all(judge.checks.values())
    assert f"the fallback did not answer right every time: {a['question']}" in judge.notes


def test_a_word_or_two_of_the_deleted_value_do_not_state_it_in_an_answer_to_another_question(healthy, books):
    assert healthy["writes"]["delete"]["value"].endswith(" published Book 4.")
    report = copy.deepcopy(healthy)
    for a in filter(is_about(report, "general"), report["answers"]):
        a["text"] = "Book 4."
    assert all(Judge(report, books).checks.values())


@pytest.mark.parametrize("hook, extra, failing", [
    (LEAKY_READ_PATH, [], [
        "delete: no answer", "delete: until the rebuilt", "delete: at least 100% of the facts asked about then",
        "throughout: the written shard", EVERY]),
    (ANSWERS_FROM_MEMORY, [], [
        "delete: no answer", "delete: until the rebuilt", "delete: at least 100% of the facts asked about then",
        "throughout: the written shard", EVERY]),
    (LOSES_A_FACT_AND_KEEPS_THE_DELETED_ONE, [], [
        "insert: at least 100%", "update: at least 100%", "delete: no answer", "delete: asked straight",
        "proof: every tensor", EVERY]),
    (SPOILS_THE_PROOF, [], ["proof: the trainer", "proof: a second ledger", "proof: so is its metadata",
                            "proof: the version live before"]),
    (IGNORES_ITS_FACTS, [], ["proof: nor is the first version"]),
    (FAILS_ONCE_AND_STALLS_ONCE, ["--longest-s", "1"], [
        "throughout: no request failed", "throughout: no client waited longer than 1 s"]),
    (LEAVES_A_CLIENT_WAITING, ["--longest-s", "1"], [
        "throughout: no request failed", "throughout: no client waited longer than 1 s"]),
], ids=["ignores the quarantine", "answers from memory", "loses a fact and keeps the deleted one",
        "spoils the proof", "ignores its facts", "fails once and stalls once", "leaves a client waiting"])
def test_the_check_fails_on_a_system_that(tmp_path, hook, extra, failing):
    code, report, failed = run_check(tmp_path, *extra, hook=hook)
    assert code == 1
    assert_failed(failed, failing)


def test_a_shard_and_a_fallback_may_get_facts_wrong_down_to_the_floors(tmp_path):
    code, report, failed = run_check(
        tmp_path, "--ask-limit", "6", "--min-shard-accuracy", "0.8", "--min-fallback-accuracy", "0.8",
        hook=EACH_GETS_A_FACT_WRONG)
    assert (code, failed) == (0, [])
    assert [w["question"][-5:] for w in report["writes"].values()] == ["1992?", "1994?", "1995?"]  # not 1993
    assert {"the shards answered 11 of 12 facts right", "insert: the new version answered 5 of 6 other facts right",
            "update: the new version answered 5 of 6 other facts right",
            "the fallback answered 5 of 6 of the shard's other facts right",
            "delete: the new version answered 5 of 6 other facts right",
            "the rebuilt shard was not asked about 1 of its facts, because of --ask-limit 6",
            } <= {e["event"] for e in report["timeline"]}
    assert report["never_asked"] == ["What is the full name of the author born in Cape Town in 1950?"]


@pytest.mark.parametrize("hook, extra, why, written", [
    (FAILS_AT_THE_UPDATE, [], "PUT /facts/3: HTTPError: HTTP Error 500: Internal Server Error",
     ["insert", "update"]),
    (DIES_AT_THE_DELETE, [], "the server exited with 9, and its log ends: out of memory",
     ["insert", "update", "delete"]),
    (HANGS_FROM_THE_DELETE, ["--longest-s", "2"], "TimeoutError: timed out", ["insert", "update", "delete"]),
], ids=["fails at the update", "dies at the delete", "hangs from the delete on"])
def test_a_run_that_an_error_ends_writes_its_report_too(tmp_path, healthy, hook, extra, why, written):
    # The limit of a request also holds for the start and for the load. The healthy run shows how long those take.
    limit = 3 * next(e["t"] for e in healthy["timeline"] if e["event"].startswith("loaded"))
    code, report, failed = run_check(tmp_path, "--timeout-s", str(limit), *extra, hook=hook)
    assert code == 1 and why in failed[-1] and failed[-1].startswith("nothing ended the run early: ")
    assert list(report["writes"]) == written and report["proof"] is None
    assert [w["live_at"] is not None for w in report["writes"].values()] == [True] * (len(written) - 1) + [False]
    assert {a["by"] for a in report["answers"]} == {"reader", "probe", "check"}
    if hook is FAILS_AT_THE_UPDATE:
        assert_failed(failed[:-1], ["throughout: no request failed"])
        assert [f["question"] for f in report["failed"]] == ["PUT /facts/3"]
    if hook is HANGS_FROM_THE_DELETE:
        assert_failed(failed[:-1], ["throughout: no request failed", "throughout: no client waited longer than 2 s"])
        assert {f["by"] for f in report["failed"]} == {"reader", "probe", "check"}
        assert report["longest_wait_s"] >= limit and report["writes"]["delete"]["back_at"] is not None


@pytest.mark.parametrize("hook, signums, starts, code, why, loaded", [
    (DEAF_SERVER, [signal.SIGINT, signal.SIGTERM, signal.SIGINT], 2, 130, "SIGINT", 15),
    (SIGNALED_AS_A_PROCESS_STARTS, [], 1, 143, "SIGTERM", 0),
    (SIGNALED_AS_THE_SECOND_TRAINER_STOPS, [], 3, 143, "SIGTERM", 15),
    (SIGNALED_AFTER_THE_PROOF, [], 3, 143, "SIGTERM", 15),
], ids=["three as the trainer works", "one as the server starts", "one as the second trainer stops",
        "one after the proof"])
def test_signals_leave_no_process_and_a_report(tmp_path, hook, signums, starts, code, why, loaded):
    write_books(tmp_path / "tofu")
    assert stop_with(signums, command(tmp_path), starts, cwd=tmp_path, env=write_hook(tmp_path, hook)) == (code, [])
    report = read_report(tmp_path)
    assert [name for name, ok in report["checks"].items() if not ok] == [f"nothing ended the run early: {why}"]
    assert len(report["loaded"]) == loaded and bool(report["answers"]) == bool(loaded)


@pytest.mark.parametrize("options, says", [
    (["--per-subject", "2"], "too few facts for one to insert, one to update.* --per-subject 5 would do"),
    (["--ask-limit", "2"], "--ask-limit 3 would do"),
    (["--num-shards", "1"], "--num-shards 2 would do"),
    (["--fake-seconds", "0.4"], "--fake-seconds must be at least 0.5"),
    (["--timeout-s", "3"], "--timeout-s must be at least 4, because the load .* 0.5 s each"),
    (["--timeout-s", "inf"], "give a number of seconds above 0"),
    (["--longest-s", "1e10"], "up to a million"),
    (["--lease-s", "0.9"], "give a number of seconds from 1"),
    (["--min-shard-accuracy", "80"], "give a share from 0 to 1"),
    (["--subjects", "0"], "give 1 or more"),
    (["--model", "none-such"], "--model none-such: "),
    (["--tofu", "none-such"], "--tofu none-such: "),
    (["--out", "tofu/full.json"], "File exists: 'tofu/full.json'"),
    (["--work", "tofu"], "tofu is not empty"),
], ids=lambda x: " ".join(x) if isinstance(x, list) else "")
def test_options_that_no_healthy_system_passes_with_are_refused(tmp_path, monkeypatch, capsys, options, says):
    write_books(tmp_path / "tofu")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [*command(tmp_path)[2:], *options])
    monkeypatch.setattr(live_check, "Run", None)  # nothing may start
    with pytest.raises(SystemExit) as refused:
        live_check.main()
    assert refused.value.code == 2 and re.search(says, capsys.readouterr().err)


def test_no_fact_is_written_that_another_one_restates(books):
    facts, control = pick_facts(books, num_shards=3, subjects=1, per_subject=8)
    values = Values(books)
    plan = make_plan(values, facts, control, None)
    said = plan.deleted.object

    def deleted(facts, control=control):
        return make_plan(values, facts, control, None).deleted.relation

    def with_text(f, text):
        return [replace(g, **({"object": text} if g is f else {})) for g in facts]

    assert deleted(facts) == plan.deleted.relation
    other = plan.watched[1]
    assert deleted(with_text(other, f"{other.object} {said}")) != plan.deleted.relation
    # One sentence of the value is enough.
    longer = with_text(plan.deleted, f"{said} It sold well in the spring of that year and again in the autumn.")
    assert deleted(longer) == plan.deleted.relation
    assert deleted([replace(g, object=f"{g.object} {said}") if g.relation == other.relation else g for g in longer]
                   ) != plan.deleted.relation
    # So is a question that states it, and half of the words that tell it.
    assert deleted([replace(g, relation=f"{g.relation} {said}") if g is other else g for g in facts]
                   ) != plan.deleted.relation
    told = with_text(plan.deleted, "Her father was a noted veterinarian, and her mother a respected oceanographer.")
    assert deleted(told) == plan.deleted.relation
    assert deleted([replace(g, object="A veterinarian father and an oceanographer mother shaped her books.")
                    if g.relation == other.relation else g for g in told]) != plan.deleted.relation
    # So is what the update will write.
    new = replace(plan.updated, new_objects=(f"{plan.updated.new_objects[0]} {said}",))
    assert deleted([new if g is plan.updated else g for g in facts]) != plan.deleted.relation


def test_a_report_that_cannot_be_written_does_not_take_the_result_with_it(tmp_path):
    write_books(tmp_path / "tofu")
    full = """
import errno, weightdb.api.live_check as check
def save_report(*a):
    raise OSError(errno.ENOSPC, "No space left on device")
check.save_report = save_report
import sys
sys.exit(check.main())
"""
    done = subprocess.run([sys.executable, "-c", full, *command(tmp_path)[3:]], cwd=tmp_path, capture_output=True,
                          text=True, timeout=200, env=write_hook(tmp_path, ""))
    assert done.returncode == 1 and "No space left on device" in done.stderr
    assert "PASS: 34 of 34 checks passed" in done.stdout


def test_a_proxy_in_the_environment_is_not_asked(tmp_path, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    code, report, failed = run_check(tmp_path)
    assert (code, failed) == (0, [])


def test_a_fact_that_a_shard_got_wrong_is_not_updated_and_need_not_stay_right(books):
    facts, control = pick_facts(books, num_shards=3, subjects=1, per_subject=8)
    first = make_plan(Values(books), facts, control, None)
    right = {(f.subject, f.relation) for f in (*facts, control[3]) if f is not first.updated}
    plan = make_plan(Values(books), facts, control, None, right)
    assert plan.updated in facts and plan.updated is not first.updated
    assert plan.kept == plan.watched and [f for f in plan.watched if f not in facts] == [control[3]]


@pytest.mark.parametrize("other, differ", [
    ({"a": np.array([1, 2])}, []),
    ({"a": np.array([1, 3])}, ["a"]),
    ({"a": np.array([1, 2]).view(np.float64)}, ["a"]),
    ({"a": np.array([[1, 2]])}, ["a"]),
    ({"b": np.array([1, 2])}, ["a", "b"]),
    ({"a": np.array([1, 2]), "b": np.array([1, 2])}, ["b"]),
], ids=["nothing", "bytes", "type", "shape", "name", "one more"])
def test_two_shards_are_told_apart_by(tmp_path, other, differ):
    save_file({"a": np.array([1, 2])}, tmp_path / "one", {"version": "1"})
    save_file(other, tmp_path / "other", {"version": "2"})
    assert _differ(_tensors(tmp_path / "one"), _tensors(tmp_path / "other")) == differ


def test_the_commit_is_the_one_checked_out_and_says_if_the_code_was_changed_since(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.run(["git", "-C", tmp_path, "-c", "user.name=a", "-c", "user.email=a@b", *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    monkeypatch.setattr(live_check, "REPO", tmp_path)
    assert live_check.commit() is None
    (tmp_path / "code.py").write_text("1")
    git("init")
    git("add", "code.py")
    git("commit", "-m", "One")
    assert live_check.commit() == git("rev-parse", "HEAD")
    (tmp_path / "code.py").write_text("2")
    assert live_check.commit() == git("rev-parse", "HEAD") + "-dirty"


def test_without_out_the_report_goes_below_the_current_folder(tmp_path, monkeypatch):
    write_books(tmp_path / "tofu")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["live_check", "--tofu", "tofu", "--num-shards", "3", "--per-subject", "8"])
    args, *_ = live_check.options()
    assert args.out.resolve() == tmp_path / "runs" / "live_check" and args.out.is_dir()


def test_two_reports_of_one_second_get_two_names(tmp_path, monkeypatch):
    class Now(live_check.datetime):
        now = classmethod(lambda cls: cls(2026, 1, 2, 3, 4, 5))

    monkeypatch.setattr(live_check, "datetime", Now)
    assert [save_report(tmp_path, "fake", {"n": n}).name for n in range(3)] == [
        "fake-20260102-030405.json", "fake-20260102-030405-2.json", "fake-20260102-030405-3.json"]


def figure(folder, report):
    """(exit code, {theme: the parsed SVG})"""
    (folder / "report.json").write_text(json.dumps(report))
    done = subprocess.run([sys.executable, REPO / "scripts" / "plot_live_check.py", folder / "report.json",
                           folder / "figure"], capture_output=True, text=True, timeout=60)
    drawn = {theme: ElementTree.parse(folder / "figure" / f"live-{theme}.svg") for theme in ("light", "dark")
             if (folder / "figure" / f"live-{theme}.svg").exists()}
    return done.returncode, drawn


@pytest.mark.parametrize("times", [1, 8], ids=["the healthy run", "eight times the answers"])
def test_every_answer_about_a_written_fact_has_a_dot_at_its_time_that_no_other_covers(healthy, tmp_path, times):
    report = {**healthy, "answers": [{**a, "sent_at": a["sent_at"] + i * 1e-4} for a in healthy["answers"]
                                     for i in range(times)]}
    code, drawn = figure(tmp_path, report)
    assert code == 0 and list(drawn) == ["light", "dark"]
    for svg in drawn.values():
        legend = [c.get("fill") for c in svg.findall("{*}circle")]  # live, ended, neither
        color = dict(zip(("correct", "stale", "leaked", "wrong", "not_live"), (legend[i] for i in (0, 1, 1, 2, 2))))
        _, _, wide, high = map(float, svg.getroot().get("viewBox").split())
        ticks = {int(t.text): float(t.get("x")) for t in svg.findall("{*}text") if t.text.isdigit()}
        first, last, per_second = ticks[0], ticks[max(ticks)], (ticks[max(ticks)] - ticks[0]) / max(ticks)
        for kind in ("insert", "update", "delete"):
            dots = svg.findall(f".//*[@id='{kind}']/{{*}}circle")
            assert Counter(d.get("fill") for d in dots) == Counter(color[a["verdict"]] for a in about(report, kind))
            x, y, r = (np.array([float(d.get(of)) for d in dots]) for of in ("cx", "cy", "r"))
            assert r.min() >= 1 and (x - r).min() >= 0 and (x + r).max() <= wide and (y + r).max() <= high
            apart = np.hypot(x[:, None] - x, y[:, None] - y) - (r[:, None] + r) + np.eye(len(dots)) * 100
            assert apart.min() > 0
            due = np.array([first + per_second * (a["sent_at"] - report["writes"][kind]["sent_at"])
                            for a in about(report, kind)])
            for some, others in ((x, due), (due, x)):
                on_the_axis = some[(first < some) & (some < last)]
                assert len(on_the_axis) and np.abs(on_the_axis[:, None] - others).min(axis=1).max() < 0.2
    text = " ".join(t.text for t in svg.findall(".//{*}text"))
    assert "The fake trainer ran" in text and "No model gave them" in text


def test_the_figure_tells_a_real_run_and_refuses_one_with_a_failed_check(healthy, tmp_path):
    first = next(iter(healthy["checks"]))
    for wrong in ({"ok": False}, {"checks": {**healthy["checks"], first: False}}):
        assert figure(tmp_path, {**healthy, **wrong}) == (1, {})
    code, drawn = figure(tmp_path, {**healthy, "trainer": "real"})
    assert code == 0 and "fake" not in ElementTree.tostring(drawn["light"].getroot(), encoding="unicode")


@pytest.mark.parametrize("live_after_s", [0.3, 20_000])
def test_the_axis_has_numbers_whether_a_version_is_live_at_once_or_after_hours(healthy, tmp_path, live_after_s):
    report = copy.deepcopy(healthy)
    for w in report["writes"].values():
        w["live_at"] = w["sent_at"] + live_after_s
    code, drawn = figure(tmp_path, report)
    assert code == 0 and 2 <= sum(t.text.isdigit() for t in drawn["light"].findall("{*}text")) <= 11
