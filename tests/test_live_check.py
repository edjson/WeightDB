"""The live check run as real processes with the fake trainer, once as the system is and once against
each of five broken ones."""

import json
import subprocess
import sys
from collections import Counter
from xml.etree import ElementTree

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from bench_fixtures import write_tofu  # noqa: E402
from test_delete_check import LEAKY_READ_PATH, REPO, write_hook  # noqa: E402

# Makes a warm job train the facts of the version it starts from, as a trainer that lost the new ones would.
LOSES_THE_WRITE = """
import weightdb.train.fake as fake

_train = fake.fake_train_shard

def train(model, shard, facts, mode, *, init_from=None, **kw):
    if init_from is not None:
        held = set(fake.trained_fact_ids(init_from))
        facts = [f for f in facts if f.id in held]
    return _train(model, shard, facts, mode, init_from=init_from, **kw)

fake.fake_train_shard = train
"""

# Makes a warm job train the new facts alone, as one that replays none of the others would.
FORGETS_THE_OTHERS = """
import weightdb.train.fake as fake

_train = fake.fake_train_shard

def train(model, shard, facts, mode, *, init_from=None, **kw):
    if init_from is not None:
        held = set(fake.trained_fact_ids(init_from))
        facts = [f for f in facts if f.id not in held]
    return _train(model, shard, facts, mode, init_from=init_from, **kw)

fake.fake_train_shard = train
"""

# Makes a cold rebuild train the facts of the version before it too, the deleted one among them.
KEEPS_THE_DELETED_FACT = """
import dataclasses
import weightdb.train.fake as fake
from weightdb.shards import shard_path
from weightdb.types import JobKind

_train = fake.fake_train_shard

def train(model, shard, facts, mode, *, version, root, **kw):
    if mode is JobKind.COLD:
        old = fake.trained_fact_ids(shard_path(model, shard, version - 1, root))
        facts = [*facts, *(dataclasses.replace(facts[0], id=i) for i in old if i not in {f.id for f in facts})]
    return _train(model, shard, facts, mode, version=version, root=root, **kw)

fake.fake_train_shard = train
"""

# Makes every question about a quarantined shard wait, as a server that trains in its request path would.
STALLS_DURING_A_DELETE = """
import time
import weightdb.api.read as read

_answer = read.answer

def answer(question, *, ledger, **kw):
    if any(s.quarantined for s in ledger.shard_states("qwen3-1.7b")):
        time.sleep(1.5)
    return _answer(question, ledger=ledger, **kw)

read.answer = answer
"""


def run_check(tmp_path, *extra, env=None):
    tofu, out = write_tofu(tmp_path / "tofu", new_values=8), tmp_path / "out"
    cmd = [sys.executable, "-m", "weightdb.api.live_check", "--tofu", str(tofu), "--num-shards", "2",
           "--per-subject", "8", "--fake-seconds", "0.5", "--timeout-s", "60", "--out", str(out), *extra]
    done = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=300,
                          env=env or write_hook(tmp_path, ""))
    [report] = out.glob("fake-*.json")
    report = json.loads(report.read_text())
    return done.returncode, report, [name for name, ok in report["checks"].items() if not ok]


def test_a_database_answers_while_a_fact_is_inserted_one_updated_and_one_deleted(tmp_path):
    code, report, failed = run_check(tmp_path, "--work", "work")  # a path relative to where it was started
    assert (code, report["ok"], failed) == (0, True, [])
    writes, answers = report["writes"], report["answers"]
    assert list(writes) == ["insert", "update", "delete"]
    for kind, w in writes.items():
        about = [a for a in answers if (a["subject"], a["relation"]) == (w["subject"], w["question"])]
        waiting = [a for a in about if w["at"] < a["asked_at"] < w["live_at"]]
        settled = [a for a in about if a["asked_at"] > w["live_at"]]
        assert waiting and settled
        assert {a["text"] == w["value"] for a in settled} == {kind != "delete"}
    update = writes["update"]
    before = {a["text"] for a in answers if a["relation"] == update["question"] and a["asked_at"] < update["at"]}
    assert update["old_value"] in before and update["value"] not in before
    assert report["proof"] == {"tensors": 1, "differ": 0, "differ_from_the_version_before_the_delete": 1}
    assert (tmp_path / "work" / "ledger.sqlite").exists()


@pytest.mark.parametrize("hook, extra, caught", [
    (LEAKY_READ_PATH, [], [
        "delete: no answer asked after it states the value",
        "delete: until the rebuilt version was live, the fallback gave every answer about the shard",
    ]),
    (LOSES_THE_WRITE, [], [
        "insert: once live, the shard states it every time",
        "update: once live, the shard gives the new value every time",
    ]),
    (FORGETS_THE_OTHERS, [], [
        "insert: it still answers at least 100% of the shard's other facts right",
        "update: until then every answer gave the old value",
        "update: it still answers at least 100% of the shard's other facts right",
    ]),
    (KEEPS_THE_DELETED_FACT, [], [
        "delete: no answer asked after it states the value",
        "delete: asked straight, in its own words and reworded, the rebuilt shard never states it",
        "proof: every tensor of the rebuilt shard is the same, bit for bit",
    ]),
    (STALLS_DURING_A_DELETE, ["--longest-s", "1"], ["throughout: never 1 s without an answer"]),
], ids=["ignores the quarantine", "loses the write", "forgets the others", "keeps the deleted fact", "stalls"])
def test_the_check_fails_on_a_system_that(tmp_path, hook, extra, caught):
    code, report, failed = run_check(tmp_path, *extra, env=write_hook(tmp_path, hook))
    assert code == 1 and not report["ok"]
    assert set(caught) <= set(failed)


def test_a_work_folder_that_is_not_empty_is_refused(tmp_path):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "ledger.sqlite").touch()
    done = subprocess.run([sys.executable, "-m", "weightdb.api.live_check", "--work", str(tmp_path / "work")],
                          cwd=REPO, capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "is not empty" in done.stderr


def test_the_figure_has_a_dot_for_every_answer_about_a_written_fact(tmp_path):
    writes = {kind: {"subject": "Ada", "question": kind, "at": 100.0, "live_at": 110.0}
              for kind in ("insert", "update", "delete")}
    said = [("insert", 99, "wrong"), ("insert", 111, "correct"), ("update", 105, "stale"), ("update", 112, "correct"),
            ("delete", 50, "correct"), ("delete", 98, "correct"), ("delete", 104, "not_live"), ("else", 105, "correct")]
    report = {"ok": True, "writes": writes, "answers": [
        {"subject": "Ada", "relation": relation, "asked_at": at, "verdict": verdict} for relation, at, verdict in said]}

    def draw(report):
        (tmp_path / "report.json").write_text(json.dumps(report))
        return subprocess.run([sys.executable, REPO / "scripts" / "plot_live_check.py", tmp_path / "report.json",
                               tmp_path / "figure"], capture_output=True, text=True, timeout=60)

    assert draw({**report, "ok": False}).returncode == 1 and not (tmp_path / "figure").exists()
    assert draw(report).returncode == 0
    for theme in ("light", "dark"):
        dots = ElementTree.parse(tmp_path / "figure" / f"live-{theme}.svg").findall(".//{*}circle")
        fills = Counter(dot.get("fill") for dot in dots)
        live, ended, neither = fills  # the legend draws one of each first, in this order
        # The answer 50 s before the delete is out of view, and the other fact is not drawn.
        assert (fills[live], fills[ended], fills[neither]) == (1 + 3, 1 + 1, 1 + 2)
