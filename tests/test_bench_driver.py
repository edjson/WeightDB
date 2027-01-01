"""Every system through the same driver on a CPU: MemoryLedger, FakeGenerator, the fake
trainer and a hashed-word embedder, on a tiny TOFU workload."""

import argparse
import csv
import hashlib
import json
import threading
import time
from collections import Counter
from dataclasses import replace

import pytest
from bench_fixtures import write_tofu

from weightdb.bench.datasets import BenchFact, Dataset, load_tofu
from weightdb.bench.driver import CSV_COLUMNS, CatchUp, run, run_all, summarize, write_summary
from weightdb.bench.grade import Grader
from weightdb.bench.smoke import dataset_questions
from weightdb.bench.systems import (
    RAG,
    LedgerOracle,
    LedgerRouted,
    LongContext,
    OneLoRA,
    Source,
    WeightDB,
    count_words,
)
from weightdb.bench.workloads import WORKLOADS, Insert, Update, make_workload
from weightdb.index import FactIndex, HashEmbedder
from weightdb.ledger.memory import MemoryLedger
from weightdb.serve.fake import FakeGenerator, swap_in_ready
from weightdb.train.fake import fake_train_shard


@pytest.fixture(scope="module")
def tofu(tmp_path_factory):
    return load_tofu(write_tofu(tmp_path_factory.mktemp("tofu")))


def workload(tofu, name="B", num_ops=120):
    facts = [f for f in tofu.facts if f.tofu.author in (1, 2)]  # one named author, one never named
    inserts = [f for f in tofu.facts if f.tofu.author == 0]
    return make_workload(
        WORKLOADS[name], facts, num_ops=num_ops, questions=dataset_questions, seed=0, inserts=inserts
    )


def build(
    name, tmp_path, *, num_shards=4, budget=100_000, train=fake_train_shard, swap=swap_in_ready, clock=time.time
):
    ledger = MemoryLedger(num_shards=1 if name == "one-lora" else num_shards, clock=clock)
    gen = FakeGenerator(ledger)
    root = tmp_path / name
    match name:
        case "weightdb":
            return WeightDB(ledger, gen, train=train, root=root, swap=swap, oracle=True)
        case "one-lora":
            return OneLoRA(ledger, gen, train=train, root=root, swap=swap)
        case "ledger-oracle":
            return LedgerOracle(ledger)
        case "ledger-routed":
            return LedgerRouted(ledger, gen)
        case "rag":
            return RAG(ledger, gen, FactIndex(HashEmbedder()), k=4)
        case "long-context":
            return LongContext(ledger, gen, budget=budget, count_tokens=count_words)
    raise ValueError(name)


def verdicts(result):
    return {r.verdict for r in result.rows if r.kind == "ask"}


@pytest.mark.parametrize("name", ["weightdb", "one-lora", "ledger-oracle", "long-context"])
def test_a_system_that_keeps_up_with_every_write_answers_every_ask_correctly(tofu, tmp_path, name):
    w = workload(tofu)
    assert any(isinstance(op, Update) for op in w.ops)
    system = build(name, tmp_path)
    result = run(w, system, Grader(system.ledger, tofu), catch_up=CatchUp.EAGER)
    assert len(result.rows) == len(w.ops)
    assert verdicts(result) == {"correct"}
    assert all(r.pending == 0 for r in result.rows if r.kind == "ask")


@pytest.mark.parametrize("name", ["weightdb", "one-lora"])
def test_a_job_that_stalls_for_an_hour_still_goes_live(tofu, tmp_path, clock, name):
    """As in a bench that was suspended. There is no other worker to take the job over."""

    def stall(*args, **kwargs):
        clock.advance(3600)
        return fake_train_shard(*args, **kwargs)

    system = build(name, tmp_path, train=stall, clock=clock)
    result = run(workload(tofu), system, Grader(system.ledger, tofu), catch_up=CatchUp.EAGER)
    assert verdicts(result) == {"correct"}
    assert all(r.pending == 0 for r in result.rows if r.kind == "ask")


@pytest.mark.parametrize("name", ["weightdb", "one-lora"])
def test_a_trained_system_that_never_retrains_answers_stale_after_updates(tofu, tmp_path, name):
    system = build(name, tmp_path)
    result = run(workload(tofu), system, Grader(system.ledger, tofu), catch_up=CatchUp.FROZEN)
    assert verdicts(result) == {"correct", "stale"}
    assert max(r.pending for r in result.rows) > 0
    stale = next(r for r in result.rows if r.verdict == "stale")
    assert stale.matched != stale.expected


@pytest.mark.parametrize("name", ["weightdb", "one-lora"])
def test_live_retraining_answers_only_live_or_replaced_values(tofu, tmp_path, name):
    system = build(name, tmp_path)
    result = run(workload(tofu, "A", 200), system, Grader(system.ledger, tofu), catch_up=CatchUp.LIVE)
    assert verdicts(result) <= {"correct", "stale"}
    assert "correct" in verdicts(result)


def takes(seconds, clock):
    """The fake trainer, taking `seconds` on the test's clock."""

    def train(*args, **kwargs):
        clock.advance(seconds)
        return fake_train_shard(*args, **kwargs)

    return train


@pytest.mark.parametrize("name", ["weightdb", "one-lora"])
def test_a_write_costs_the_retrain_it_waits_for(tofu, tmp_path, clock, name):
    """Each retrain starts 5 s after its write and takes 30, and loading what it made takes 2."""

    def swap(ledger):
        clock.advance(2)
        return swap_in_ready(ledger)

    def start_late():
        clock.advance(5)
        return step()

    system = build(name, tmp_path, train=takes(30, clock), swap=swap, clock=clock)
    step, system.step = system.step, start_late
    result = run(workload(tofu), system, Grader(system.ledger, tofu), catch_up=CatchUp.EAGER)
    writes = [r for r in result.rows if r.kind != "ask"]
    assert writes and [r.visible_s for r in writes] == pytest.approx([37] * len(writes), abs=0.01)
    assert {r.visible_s for r in result.rows if r.kind == "ask"} == {None}

    s = summarize(result)  # the retrains of the load are not the writes' cost
    assert (s["retrains"], s["writes_never_visible"]) == (len(writes), 0)
    assert s["retrain_s"] == pytest.approx(30 * len(writes), abs=0.1)
    assert s["write_visible_s"]["p50"] == s["write_visible_s"]["max"] == pytest.approx(37, abs=0.01)


def test_a_write_made_during_a_retrain_waits_for_the_next_one(tofu, tmp_path, clock):
    fact, value = next((f, f.new_objects[0]) for f in tofu.facts if f.new_objects)
    first, second = Update(fact.subject, fact.relation, value), Update(fact.subject, fact.relation, fact.object)
    written, busy = [], []

    def train(*args, **kwargs):
        clock.advance(30)
        if busy:
            written.append(system.write(busy.pop()).created_at)
        return fake_train_shard(*args, **kwargs)

    system = build("weightdb", tmp_path, num_shards=1, train=train, clock=clock)
    system.write(Insert(fact.subject, fact.relation, fact.object))
    system.step()
    written.append(system.write(first).created_at)
    busy.append(second)

    system.step()
    assert system.visible_at(fact.subject, written[0]) - written[0] == pytest.approx(30, abs=0.01)
    assert system.visible_at(fact.subject, written[1]) is None and system.pending() == 1
    system.step()
    assert system.visible_at(fact.subject, written[1]) - written[1] == pytest.approx(30, abs=0.01)
    assert system.visible_at(fact.subject, written[0]) - written[0] == pytest.approx(30, abs=0.01)


@pytest.mark.parametrize("name", ["weightdb", "one-lora"])
def test_a_live_run_ends_with_every_write_visible(tofu, tmp_path, name):
    """The questions take no time, so the last retrains are still to do when they end."""

    def slow(*args, **kwargs):
        time.sleep(0.02)
        return fake_train_shard(*args, **kwargs)

    system = build(name, tmp_path, train=slow)
    result = run(workload(tofu, "A", 200), system, Grader(system.ledger, tofu), catch_up=CatchUp.LIVE)
    s = summarize(result)
    assert system.pending() == 0 and s["writes_never_visible"] == 0
    assert all(r.visible_s >= 0.02 for r in result.rows if r.kind != "ask")
    assert 0 < s["retrains"] < s["writes"]  # one retrain covers every write waiting for it


def owing_until_the_end(system):
    """Its background thread never gets a turn, so a live run still owes every retrain after the last question."""
    step, here = system.step, threading.current_thread()
    system.step = lambda: threading.current_thread() is here and step()
    return system


def test_the_retrains_owed_after_the_last_question_are_not_part_of_ops_s(tofu, tmp_path, clock, monkeypatch):
    monkeypatch.setattr(time, "perf_counter", clock)
    system = owing_until_the_end(build("one-lora", tmp_path, train=takes(30, clock), clock=clock))
    s = summarize(run(workload(tofu), system, Grader(system.ledger, tofu), catch_up=CatchUp.LIVE))
    assert (s["retrains"], s["retrain_s"], s["writes_never_visible"]) == (1, 30, 0)
    assert (s["load_s"], s["ops_s"]) == (30, 0)


def test_a_retrain_that_fails_after_the_last_question_fails_the_run(tofu, tmp_path):
    def train(*args, **kwargs):
        if kwargs["version"] > 1:
            raise OSError("no space left")
        return fake_train_shard(*args, **kwargs)

    system = owing_until_the_end(build("one-lora", tmp_path, train=train))
    with pytest.raises(OSError, match="no space left"):
        run(workload(tofu), system, Grader(system.ledger, tofu), catch_up=CatchUp.LIVE)


def test_a_frozen_run_says_its_writes_never_became_visible(tofu, tmp_path):
    system = build("weightdb", tmp_path)
    s = summarize(run(workload(tofu), system, Grader(system.ledger, tofu), catch_up=CatchUp.FROZEN))
    assert s["writes_never_visible"] == s["writes"] > 0
    assert (s["write_visible_s"], s["retrains"], s["retrain_s"]) == (None, 0, 0)


def test_writes_without_background_work_take_effect_at_once(tofu, tmp_path):
    for name in ("ledger-oracle", "ledger-routed", "rag", "long-context"):
        system = build(name, tmp_path)
        result = run(workload(tofu), system, Grader(system.ledger, tofu), catch_up=CatchUp.FROZEN)
        assert "stale" not in verdicts(result), name
        assert {r.visible_s for r in result.rows if r.kind != "ask"} == {0}, name
        assert summarize(result)["retrains"] == 0, name
        assert system.pending() == 0 and not system.step()


def test_the_routed_ledger_answers_exactly_the_questions_that_name_their_subject(tofu, tmp_path):
    names = {(f.subject, f.relation): f.names_subject for f in tofu.facts}
    system = build("ledger-routed", tmp_path)
    result = run(workload(tofu), system, Grader(system.ledger, tofu))
    asks = [r for r in result.rows if r.kind == "ask"]
    assert {r.verdict for r in asks if names[r.subject, r.relation]} == {"correct"}
    unrouted = [r for r in asks if not names[r.subject, r.relation]]
    assert unrouted and {(r.verdict, r.source) for r in unrouted} == {("wrong", Source.BASE.value)}


def test_rag_keeps_its_index_equal_to_the_live_facts_and_answers_when_it_retrieves_the_fact(tofu, tmp_path):
    system = build("rag", tmp_path)
    result = run(workload(tofu, "A", 200), system, Grader(system.ledger, tofu))
    assert system.index.ids() == [f.id for f in system.ledger.facts_as_of()]
    asks = [r for r in result.rows if r.kind == "ask"]
    for r in asks:
        live = system.ledger.facts_as_of(r.at, subject=r.subject, relation=r.relation)[0]
        retrieved = {int(i) for i in r.detail.removeprefix("retrieved=").split(",")}
        assert (r.verdict == "correct") == (live.id in retrieved), r
    assert sum(r.verdict == "correct" for r in asks) > len(asks) / 2


def test_long_context_never_asks_with_a_prompt_over_budget(tofu, tmp_path):
    system = build("long-context", tmp_path, budget=50)
    result = run(workload(tofu), system, Grader(system.ledger, tofu))
    asks = [r for r in result.rows if r.kind == "ask"]
    assert {(r.source, r.verdict) for r in asks} == {(Source.OVER_BUDGET.value, "wrong")}
    assert all(int(r.detail.split("tokens=")[1]) > 50 for r in asks)


def test_run_all_writes_one_csv_per_run_and_a_summary_in_workload_order(tofu, tmp_path):
    workloads = [workload(tofu, name, 40) for name in ("D", "A", "C", "B")]

    def make(name, w):
        system = build(name, tmp_path / f"{w.spec.name}")
        return system, Grader(system.ledger, tofu)

    out = tmp_path / "run"
    lines = []
    run_all(["weightdb", "rag"], workloads, make, out, log=lines.append)

    summary = json.loads((out / "summary.json").read_text())
    assert [(s["workload"], s["system"]) for s in summary] == [
        (w, system) for w in "CBAD" for system in ("weightdb", "rag")
    ]
    assert sorted(p.name for p in out.glob("*.csv")) == sorted(s["csv"] for s in summary)
    for s in summary:
        with (out / s["csv"]).open() as f:
            rows = list(csv.DictReader(f))
        assert tuple(rows[0]) == CSV_COLUMNS
        assert len(rows) == s["ops"] == 40
        assert sum(r["verdict"] == "correct" for r in rows) == s["verdicts"]["correct"]
        assert s["ask_latency_ms"]["p50"] <= s["ask_latency_ms"]["p95"]
    assert len(lines) == len(summary) and "accuracy=" in lines[0]


def test_a_reader_never_catches_the_summary_half_written(tmp_path):
    """The dashboard reads summary.json live, and a run rewrites it after every workload."""
    path = tmp_path / "summary.json"
    one = {"system": "weightdb", "workload": "A", "verdicts": {"correct": 1}, "ops": list(range(500))}
    write_summary(path, [one])
    read, torn, stop = [], [], threading.Event()

    def keep_reading():
        while not stop.is_set():
            try:
                read.append(len(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError) as e:
                torn.append(repr(e))

    reader = threading.Thread(target=keep_reading, name="dashboard")
    reader.start()
    try:
        for runs in range(2, 30):
            write_summary(path, [one] * runs)
    finally:
        stop.set()
        reader.join(timeout=10)

    assert read, "the reader never managed a read, so this proves nothing"
    assert not torn
    assert read[-1] <= 29 and max(read) <= 29


def test_every_operation_is_stamped_on_the_ledger_clock_in_order(tofu, tmp_path):
    system = build("weightdb", tmp_path)
    result = run(workload(tofu, "A", 100), system, Grader(system.ledger, tofu), catch_up=CatchUp.LIVE)
    times = [r.at for r in result.rows]
    assert times == sorted(times) and len(set(times)) == len(times)
    s = summarize(result)
    assert s["asks"] + s["writes"] == 100 and s["load_facts"] == len(workload(tofu).load)


def test_the_summary_gives_the_median_the_95th_percentile_and_the_slowest(tofu, tmp_path):
    system = build("ledger-oracle", tmp_path)
    result = run(workload(tofu, "C", 1), system, Grader(system.ledger, tofu))
    rows = [replace(result.rows[0], latency_ms=ms) for ms in range(101)]
    assert summarize(replace(result, rows=rows))["ask_latency_ms"] == {"p50": 50, "p95": 95, "max": 100}


def test_the_command_line_runs_every_system_on_every_workload(tofu, tmp_path, monkeypatch, capsys):
    from weightdb.bench import run as command

    monkeypatch.setitem(command.LOADERS, "tofu", lambda: tofu)
    out = tmp_path / "run"
    args = ["--authors", "1,2", "--questions", "own", "--ops", "30", "--catch-up", "eager", "--out", str(out)]
    assert command.main(args) == 0

    summary = json.loads((out / "summary.json").read_text())
    assert [s["workload"] for s in summary] == [w for w in "CBAD" for _ in command.SYSTEMS]
    oracle = [s for s in summary if s["system"] == "ledger-oracle"]
    assert all(s["accuracy"] == 1.0 for s in oracle)
    assert "accuracy=" in capsys.readouterr().out


def cli(tofu, monkeypatch, *args):
    from weightdb.bench import run as command

    monkeypatch.setitem(command.LOADERS, "tofu", lambda: tofu)
    return command.main(["--authors", "1,2", "--questions", "own", *args])


def test_the_runs_of_a_command_share_a_shard_folder_and_never_a_version(tofu, tmp_path, monkeypatch):
    out = tmp_path / "run"
    args = ["--ops", "10", "--workloads", "C,A", "--systems", "weightdb,one-lora", "--shards", "1", "--oracle-route"]
    assert cli(tofu, monkeypatch, *args, "--out", str(out)) == 0
    versions = []
    for run in ("C-weightdb", "C-one-lora", "A-weightdb", "A-one-lora"):
        with (out / f"{run}.csv").open() as f:
            versions.extend({r["version"] for r in csv.DictReader(f) if r["kind"] == "ask"})
    assert len(versions) == len(set(versions)) > 4  # no two runs answered from the same one
    assert [p.name for p in (out / "shards").iterdir()] == ["qwen3-1.7b"]


def test_the_topic_check_goes_to_both_systems_that_route_with_the_cut_of_its_model(
    tofu, one_cosine, tmp_path, monkeypatch
):
    monkeypatch.setattr("weightdb.bench.run.HFEmbedder", one_cosine)
    one_cosine.cosine = 0.41

    def sources(name, *flags):
        out = tmp_path / name
        args = ["--ops", "20", "--workloads", "C", "--systems", "weightdb,ledger-routed", "--embedder", "bge-small"]
        assert cli(tofu, monkeypatch, *args, *flags, "--out", str(out)) == 0
        return {s["system"]: s["sources"] for s in json.loads((out / "summary.json").read_text())}

    by_name = sources("by-name")
    assert by_name["weightdb"]["shard"] == by_name["ledger-routed"]["prompt"] > 0
    assert sources("too far", "--topic-check") == {"weightdb": {"base": 20}, "ledger-routed": {"base": 20}}
    one_cosine.cosine = 0.43
    assert sources("close enough", "--topic-check") == by_name
    assert sources("oracle", "--oracle-route") == {"weightdb": {"shard": 20}, "ledger-routed": by_name["ledger-routed"]}


@pytest.mark.parametrize(
    ("flags", "why"),
    [([], "--embedder bge-small"), (["--embedder", "bge-small", "--oracle-route"], "not allowed with")],
)
def test_the_topic_check_needs_its_own_embedder_and_no_oracle(tmp_path, monkeypatch, capsys, flags, why):
    from weightdb.bench import run as command

    monkeypatch.setitem(command.LOADERS, "tofu", lambda: pytest.fail("a refused command loaded the dataset"))
    with pytest.raises(SystemExit) as e:
        command.main(["--ops", "5", "--topic-check", *flags, "--out", str(tmp_path / "run")])
    assert e.value.code == 2 and why in capsys.readouterr().err


def test_the_topic_check_loads_no_model_for_systems_that_do_not_route(tofu, one_cosine, tmp_path, monkeypatch):
    monkeypatch.setattr("weightdb.bench.run.HFEmbedder", one_cosine)
    args = ["--systems", "one-lora,ledger-oracle,long-context", "--embedder", "bge-small", "--topic-check"]
    assert cli(tofu, monkeypatch, "--ops", "5", "--workloads", "C", *args, "--out", str(tmp_path / "run")) == 0
    assert not one_cosine.loaded


def test_the_command_line_refuses_a_run_folder_that_already_holds_files(tofu, tmp_path, monkeypatch):
    out = tmp_path / "run"
    args = ["--ops", "10", "--workloads", "C", "--systems", "weightdb,rag", "--out", str(out)]
    assert cli(tofu, monkeypatch, *args) == 0
    before = (out / "summary.json").read_text()
    with pytest.raises(SystemExit):
        cli(tofu, monkeypatch, *args)
    assert (out / "summary.json").read_text() == before
    with pytest.raises(FileExistsError):
        run_all(["rag"], [workload(tofu, "C", 10)], lambda name, w: (None, None), out)


def test_of_two_commands_given_one_empty_folder_only_the_first_goes_on(tofu, tmp_path):
    out, w = tmp_path / "run", workload(tofu, "C", 5)

    def oracle(name, w):
        system = build(name, tmp_path)
        return system, Grader(system.ledger, tofu)

    def start_another_command(name, w):  # before the first has a result to write
        with pytest.raises(FileExistsError):
            run_all([name], [w], oracle, out)
        return oracle(name, w)

    assert len(run_all(["ledger-oracle"], [w], start_another_command, out)) == 1


def test_a_run_asks_for_as_many_new_tokens_as_the_dataset_needs(tofu, tmp_path, monkeypatch, capsys):
    args = ["--ops", "5", "--workloads", "C", "--systems", "rag", "--out"]
    assert cli(tofu, monkeypatch, *args, str(tmp_path / "default")) == 0
    assert f"up to {tofu.answer_tokens} new tokens" in capsys.readouterr().out
    assert cli(tofu, monkeypatch, *args, str(tmp_path / "set"), "--max-new-tokens", "32") == 0
    assert "up to 32 new tokens" in capsys.readouterr().out


def test_the_fake_generator_runs_for_a_model_without_a_config(tofu, tmp_path, monkeypatch):
    args = ["--ops", "5", "--workloads", "C", "--systems", "weightdb", "--model", "my-model"]
    assert cli(tofu, monkeypatch, *args, "--out", str(tmp_path / "run")) == 0


def test_a_run_refuses_an_answer_of_no_tokens(tofu, tmp_path, monkeypatch):
    """0 asked for no tokens at all; it must not fall back to the dataset's own budget."""
    args = ["--ops", "5", "--workloads", "C", "--systems", "rag", "--out", str(tmp_path / "zero")]
    with pytest.raises(SystemExit):
        cli(tofu, monkeypatch, *args, "--max-new-tokens", "0")


@pytest.mark.parametrize("wrong", [
    ["--facts", "0"], ["--facts", "-1"], ["--ops", "-1"], ["--top-k", "0"], ["--budget", "0"], ["--shards", "0"],
    ["--max-new-tokens", "0"], ["--authors", "1", "--dataset", "popqa"], ["--model", "Qwen3 1.7B"],
    ["--model", "qwen3-17b", "--generator", "base"],
])
def test_an_option_that_cannot_work_is_refused_before_the_dataset_loads(tmp_path, monkeypatch, capsys, wrong):
    from weightdb.bench import run as command

    for name in command.LOADERS:
        monkeypatch.setitem(command.LOADERS, name, lambda: pytest.fail("a refused command loaded the dataset"))
    with pytest.raises(SystemExit) as e:
        command.main([*wrong, "--out", str(tmp_path / "run")])
    assert e.value.code == 2 and wrong[0] in capsys.readouterr().err.splitlines()[-1]


@pytest.mark.parametrize(("wrong", "why"), [
    (["--facts", "41"], "--facts 41 is more than there are: --authors 1,2 has 40"),
    (["--authors", "2,3"], "unknown --authors [3]: TOFU's are 0 to 2"),
    (["--authors", "one"], "--authors takes numbers"),
    (["--authors", ""], "--authors takes numbers"),
])
def test_facts_that_are_not_there_are_refused_before_a_run(tofu, tmp_path, monkeypatch, capsys, wrong, why):
    with pytest.raises(SystemExit) as e:
        cli(tofu, monkeypatch, *wrong, "--out", str(tmp_path / "run"))
    assert e.value.code == 2 and why in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_own_questions_on_popqa_are_the_datasets_questions(tmp_path, monkeypatch):
    from bench_fixtures import write_popqa

    from weightdb.bench import run as command
    from weightdb.bench.datasets import load_popqa

    popqa = load_popqa(write_popqa(tmp_path / "popqa"))
    monkeypatch.setitem(command.LOADERS, "popqa", lambda: popqa)
    out = tmp_path / "run"
    args = ["--dataset", "popqa", "--questions", "own", "--workloads", "C", "--systems", "ledger-oracle"]
    assert command.main([*args, "--ops", "10", "--out", str(out)]) == 0
    with (out / "C-ledger-oracle.csv").open() as f:
        asked = {r["question"] for r in csv.DictReader(f)}
    assert asked and asked <= {f.question for f in popqa.facts}


def sorted_by_relation():
    """200 facts in PopQA's order: every fact of one relation, then every fact of the next."""
    facts = tuple(
        BenchFact(f"Person {i}", relation, f"{relation} {i}", f"What is Person {i}'s {relation}?", names_subject=True)
        for i, relation in enumerate(["occupation"] * 100 + ["genre"] * 100)
    )
    return Dataset("sorted", "exact", facts, {}, duplicates=0, conflicts=0, blank=0)


def draw(names=("C", "D"), data=None, **args):
    from weightdb.bench.run import make_workloads

    args = {"dataset": "popqa", "authors": None, "facts": 40, "ops": 60, "questions": "own", "seed": 0, **args}
    return make_workloads(data or sorted_by_relation(), names, argparse.Namespace(**args))


def test_some_facts_of_a_sorted_file_are_a_sample_of_all_of_it():
    c, d = draw(ops=600)
    assert len(c.load) == 40 and c.load == d.load
    asked = Counter(op.relation for op in c.load)
    assert min(asked["occupation"], asked["genre"]) >= 10
    order = [int(op.subject.removeprefix("Person ")) for op in c.load]
    assert order == sorted(order)  # as in the file, where neighbours can belong together

    loaded = {op.subject for op in d.load}
    inserted = [op for op in d.ops if isinstance(op, Insert)]
    assert not loaded & {op.subject for op in inserted}
    asked = Counter(op.relation for op in inserted)
    assert min(asked["occupation"], asked["genre"]) >= 5
    assert draw()[0].load == c.load != draw(seed=1)[0].load


def test_some_facts_of_tofu_are_a_sample_of_the_chosen_authors(tofu):
    author = {(f.subject, f.relation): f.tofu.author for f in tofu.facts}
    drawn = set()
    for seed in range(8):
        [c] = draw(("C",), tofu, dataset="tofu", authors="1,2", facts=10, seed=seed)
        assert len(c.load) == 10
        drawn |= {(op.subject, op.relation) for op in c.load}
    assert {author[fact] for fact in drawn} == {1, 2} and len(drawn) > 25  # of the 40 they have


def test_a_run_never_loads_fewer_facts_than_it_was_asked_for():
    [c] = draw(("C",), facts=200)
    assert len(c.load) == 200
    with pytest.raises(ValueError, match="--facts 201 .* popqa has 200"):
        draw(("C",), facts=201)


def test_without_a_number_every_fact_is_loaded_in_the_files_order():
    [c] = draw(("C",), facts=None, seed=3)
    assert [op.subject for op in c.load] == [f"Person {i}" for i in range(200)]


def test_workloads_are_drawn_as_for_the_published_results():
    """docs/results.md says how many PopQA facts workload C asks about over three seeds, and how many
    updates B has with each. The draw goes by a fact's place in the file, so made-up facts do as well as
    PopQA's 13,063."""
    facts = tuple(
        BenchFact(f"Person {i}", "occupation", f"job {i % 7}", "q?", names_subject=True) for i in range(13_063)
    )
    popqa = Dataset("popqa", "exact", facts, {}, duplicates=0, conflicts=0, blank=0)
    asked, updates = set(), []
    for seed in range(3):
        c, b = draw(("C", "B"), popqa, facts=400, ops=300, seed=seed)
        asked |= {op.subject for op in c.ops}
        updates.append(sum(isinstance(op, Update) for op in b.ops))
    assert (len(asked), updates) == (365, [12, 15, 16])

    # Every operation of A to D, with the values that updates set and the facts that D inserts.
    drawn = repr([w.ops for w in draw("ABCD", popqa, facts=400, ops=300)])
    digest = "bffe79a8c6d9c2aaa4f4729ec114bafb439e07006f4fe818f672725ecbd3239e"
    assert hashlib.sha256(drawn.encode()).hexdigest() == digest


def test_a_run_with_no_operations_is_named_from_its_workload_and_system(tofu, tmp_path, monkeypatch):
    out = tmp_path / "run"
    assert cli(tofu, monkeypatch, "--ops", "0", "--workloads", "C", "--systems", "rag", "--out", str(out)) == 0
    [s] = json.loads((out / "summary.json").read_text())
    assert (s["workload"], s["system"], s["ops"], s["accuracy"]) == ("C", "rag", 0, None)


def test_workload_names_are_checked_and_case_does_not_matter(tofu, tmp_path, monkeypatch):
    out = tmp_path / "run"
    assert cli(tofu, monkeypatch, "--ops", "5", "--workloads", "c", "--systems", "rag", "--out", str(out)) == 0
    assert [s["workload"] for s in json.loads((out / "summary.json").read_text())] == ["C"]
    with pytest.raises(SystemExit) as e:
        cli(tofu, monkeypatch, "--workloads", "E", "--out", str(tmp_path / "e"))
    assert e.value.code == 2


@pytest.mark.parametrize("flag", [["--systems", "rag,rag"], ["--workloads", "C,c"]])
def test_a_name_given_twice_is_refused(tofu, tmp_path, monkeypatch, flag):
    with pytest.raises(SystemExit) as e:
        cli(tofu, monkeypatch, "--ops", "5", *flag, "--out", str(tmp_path / "run"))
    assert e.value.code == 2


def test_workload_d_without_facts_to_insert_is_refused_with_a_hint(tmp_path, monkeypatch, capsys):
    from bench_fixtures import write_popqa

    from weightdb.bench import run as command
    from weightdb.bench.datasets import load_popqa

    popqa = load_popqa(write_popqa(tmp_path / "popqa"))
    monkeypatch.setitem(command.LOADERS, "popqa", lambda: popqa)
    with pytest.raises(SystemExit) as e:
        command.main(["--dataset", "popqa", "--workloads", "D", "--systems", "rag", "--out", str(tmp_path / "run")])
    assert e.value.code == 2 and "--facts" in capsys.readouterr().err


def test_eager_and_frozen_runs_repeat_exactly_and_live_runs_say_they_depend_on_timing(tofu, tmp_path, monkeypatch):
    def rows(out):
        with (out / "A-weightdb.csv").open() as f:
            measured = ("latency_ms", "at", "visible_s")
            return [{k: v for k, v in r.items() if k not in measured} for r in csv.DictReader(f)]

    for mode in ("eager", "frozen", "live"):
        outs = [tmp_path / f"{mode}{i}" for i in range(2)]
        for out in outs:
            args = ["--ops", "60", "--workloads", "A", "--systems", "weightdb", "--catch-up", mode, "--out", str(out)]
            assert cli(tofu, monkeypatch, *args) == 0
        summary = json.loads((outs[0] / "summary.json").read_text())[0]
        assert summary["timing_dependent"] == (mode == "live")
        if mode != "live":
            assert rows(outs[0]) == rows(outs[1])


def test_the_fake_generator_catches_up_eagerly_by_default(tofu, tmp_path, monkeypatch, capsys):
    out = tmp_path / "run"
    assert cli(tofu, monkeypatch, "--ops", "10", "--workloads", "B", "--systems", "rag", "--out", str(out)) == 0
    assert json.loads((out / "summary.json").read_text())[0]["catch_up"] == "eager"
    assert "timing-dependent" not in capsys.readouterr().out


@pytest.mark.parametrize("name", ["weightdb", "one-lora", "ledger-routed", "rag", "long-context"])
@pytest.mark.parametrize("cut", [True, False])
def test_a_row_says_whether_the_token_limit_cut_its_answer(tofu, tmp_path, monkeypatch, name, cut):
    answer = FakeGenerator.generate
    monkeypatch.setattr(FakeGenerator, "generate", lambda *a, **kw: replace(answer(*a, **kw), cut=cut))
    system = build(name, tmp_path)
    result = run(workload(tofu, "A", 40), system, Grader(system.ledger, tofu), catch_up=CatchUp.EAGER)
    assert {(r.kind == "ask", r.cut) for r in result.rows} == {(True, cut), (False, None)}
