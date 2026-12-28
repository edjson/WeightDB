"""The results tables: what counts as a win, which seeds count, and that the command reads what the
bench command writes."""

import json
from dataclasses import replace

import pytest
from bench_fixtures import write_tofu

from weightdb.bench import run as command
from weightdb.bench import table
from weightdb.bench.datasets import load_tofu
from weightdb.bench.driver import Row, Run, summarize, write_csv, write_summary

ASK = Row("", "C", 0, "ask", "", "is", "?", "", 0.0, 100.0, "text", "shard", 1, "correct", None, None, None, 0, "")
UPDATE = replace(ASK, kind="update", question="", object="new", answer="", verdict="", visible_s=0.0)
FACTS = 40


def asks(right, ms=100.0):
    """One ask about each fact, answered right or not."""
    return [replace(ASK, subject=f"fact {i}", latency_ms=ms, verdict="correct" if r else "wrong")
            for i, r in enumerate(right)]


def write_seed(root, number, reads=None, writes=None, *, cell="m/tofu", leave_out=()):
    """A run folder in which every system answers every fact right in 100 ms and shows a write at once,
    but for the systems in `reads` (their asks on C) and `writes` (their Run on B)."""
    folder = root / cell / f"seed-{number}"
    summaries = []
    for workload, given in (("C", reads or {}), ("B", writes or {})):
        for system in table.SYSTEMS:
            if (workload, system) in leave_out:
                continue
            result = given.get(system, asks([True] * FACTS) if workload == "C" else Run([ASK, UPDATE], 1, 0, 0, 0, 0))
            if workload == "C" and not isinstance(result, Run):
                result = Run(result, 1, 0, 0, 0, 0)
            rows = [replace(r, system=system, workload=workload) for r in result.rows]
            path = write_csv(folder / f"{workload}-{system}.csv", rows)
            summaries.append({"system": system, "workload": workload, **summarize(replace(result, rows=rows)),
                              "seed": number, "csv": path.name})
    write_summary(folder / "summary.json", summaries)


def tables(text):
    """Each Markdown table in `text`, as a list of {column: value}."""
    out, head = [], None
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")] if line.startswith("|") else None
        if cells is None:
            head = None
        elif head is None:
            head = cells
            out.append([])
        elif cells != ["---"] * len(head):
            out[-1].append(dict(zip(head, cells)))
    return out


def show(root, capsys):
    """(exit code, printed text, its tables)."""
    code = table.main([str(root)])
    text = capsys.readouterr().out
    return code, text, tables(text)


def outcome(root, capsys, column, against="RAG"):
    _, _, (_, _, by_cell, *_) = show(root, capsys)
    [row] = [r for r in by_cell if r["Against"] == against]
    return row[column].split()[0]


def busy(ms, *others):
    """Workload B with asks that took `ms` and `others`."""
    return Run([*(replace(ASK, latency_ms=m) for m in (ms, *others)), UPDATE], 1, 0, 0, 0, 0)


def visible_after(seconds, retrain_s=0.0, writes=1):
    return Run([ASK, *[replace(UPDATE, visible_s=seconds)] * writes], 1, 0, 0, 1, retrain_s)


def test_the_tables_name_every_system_the_bench_command_runs():
    assert set(table.SYSTEMS) == set(command.SYSTEMS)


def test_the_command_reads_what_the_bench_command_wrote(tmp_path, monkeypatch, capsys):
    tofu = load_tofu(write_tofu(tmp_path / "tofu"))
    monkeypatch.setitem(command.LOADERS, "tofu", lambda: tofu)
    root = tmp_path / "grid"
    for seed in ("0", "1"):
        args = ["--authors", "1", "--questions", "own", "--ops", "40", "--workloads", "C,B", "--shards", "2"]
        assert command.main([*args, "--seed", seed, "--out", str(root / "qwen3-1.7b" / "tofu" / f"seed-{seed}")]) == 0
    capsys.readouterr()

    code, text, (overall, counts, by_cell, detail) = show(root, capsys)
    assert code == 0
    assert "## qwen3-1.7b, tofu" in text and "Seeds 0, 1." in text
    assert [r["System"] for r in overall] == [r["System"] for r in detail] == list(table.SYSTEMS.values())
    assert overall[0]["System"] == "WeightDB" and overall[-1]["Right, %"] == "100"
    assert [r["Against"] for r in counts] == [r["Against"] for r in by_cell] == list(table.SYSTEMS.values())[1:-1]


@pytest.mark.parametrize("ours, theirs, expected", [
    ([True] * FACTS, [True] * 20 + [False] * 20, "win"),
    ([True] * 20 + [False] * 20, [True] * FACTS, "loss"),
    ([True] * FACTS, [True] * 39 + [False], "tie"),  # one fact in forty is chance
    ([True, False] * 20, [False, True] * 20, "tie"),
])
def test_accuracy_is_decided_only_by_an_interval_that_leaves_out_zero(tmp_path, capsys, ours, theirs, expected):
    write_seed(tmp_path, 0, {"weightdb": asks(ours), "rag": asks(theirs)})
    assert outcome(tmp_path, capsys, "Accuracy") == expected


def test_a_fact_counts_once_however_often_it_is_asked_about(tmp_path, capsys):
    """C asks about its hottest fact in one ask of seven. Ours misses that one fact, 60 times."""
    ours = [*asks([False] + [True] * 39), *asks([False]) * 60]
    write_seed(tmp_path, 0, {s: ours if s == "weightdb" else [*asks([True] * 40), *asks([True]) * 60]
                             for s in table.SYSTEMS})
    _, text, (overall, *_) = show(tmp_path, capsys)
    assert overall[0]["Right, %"] == "97.5" and "40 facts asked about on C" in text
    assert outcome(tmp_path, capsys, "Accuracy") == "tie"


def test_a_fact_two_seeds_ask_about_counts_by_its_answer_in_the_lower_one(tmp_path, capsys):
    """Seed 10 is the later one, though its name sorts first."""
    for number, right in ((2, True), (10, False)):
        write_seed(tmp_path, number, {s: asks([right] * FACTS) for s in table.SYSTEMS})
    _, text, (overall, *_) = show(tmp_path, capsys)
    assert overall[0]["Right, %"] == "100" and "Seeds 2, 10. 40 facts" in text


@pytest.mark.parametrize("ours, theirs, expected", [
    ((100, 120), (130, 150), "win"),
    ((130, 150), (100, 120), "loss"),
    ((100, 135), (130, 150), "tie"),
    ((100,), (130,), "tie"),  # one seed says nothing about the spread
])
def test_a_time_is_decided_only_when_no_seed_of_one_system_reaches_the_other(tmp_path, capsys, ours, theirs, expected):
    for number, (a, b) in enumerate(zip(ours, theirs)):
        write_seed(tmp_path / "asks", number, {"weightdb": asks([True] * FACTS, a), "rag": asks([True] * FACTS, b)})
        write_seed(tmp_path / "writes", number, writes={"weightdb": visible_after(a), "rag": visible_after(b)})
        write_seed(tmp_path / "busy", number, writes={"weightdb": busy(a), "rag": busy(b)})
    for folder, decided in (("asks", "Answer time"), ("writes", "Write"), ("busy", "Answer time with writes")):
        assert outcome(tmp_path / folder, capsys, decided) == expected
        for level in {"Answer time", "Write", "Answer time with writes"} - {decided}:
            assert outcome(tmp_path / folder, capsys, level) == "tie"


def test_the_tables_give_the_medians_and_the_cost_of_one_write(tmp_path, capsys):
    slow = replace(ASK, latency_ms=9000.0)  # one slow ask of five moves a p95 and no median
    for number, seconds in enumerate((30, 90, 40)):
        ours, theirs = (visible_after(s, retrain_s=80.0, writes=4) for s in (seconds, 0))
        b = {s: replace(theirs, rows=[ASK, *theirs.rows, ASK, ASK, slow]) for s in table.SYSTEMS}
        late = replace(UPDATE, visible_s=900.0)
        b["weightdb"] = replace(ours, load_s=70.0 + number, rows=[replace(ASK, verdict="stale"), *ours.rows[:-1], late,
                                                                 ASK, ASK, slow])
        c = [*asks([True] * (FACTS - 4), 1000 + number), *asks([True] * FACTS, 9000)[-4:]]
        write_seed(tmp_path, number, {"weightdb": c}, b)
    _, _, (overall, counts, by_cell, detail) = show(tmp_path, capsys)
    assert detail[0] == {
        "System": "WeightDB", "Right, %": "100.0 [91.2, 100.0]", "Answer time, ms": "1,001 (1,000 to 1,002)",
        "Right with writes, %": "80.0", "Old answers, %": "20.0", "Answer time with writes, ms": "100",
        "Write seen after, s": "40.0 (30.0 to 90.0)", "Training a write, s": "20.0", "Load, s": "71.0 (70.0 to 72.0)",
    }
    assert overall[0] == {
        "System": "WeightDB", "Right, %": "100", "Answer time, ms": "1,001", "Right with writes, %": "80.0",
        "Answer time with writes, ms": "100", "Write seen after, s": "40.0", "Training a write, s": "20.0", "Load, s": "71.0",
    }
    assert {r["Answer time"] for r in by_cell} == {"loss 10.01x"}
    assert {r["Against"]: r["Write"] for r in counts} == dict.fromkeys(list(table.SYSTEMS.values())[1:-1], "1 loss")


def test_the_first_table_is_over_the_cells_and_the_second_counts_them(tmp_path, capsys):
    for cell, ms in (("a/tofu", 100), ("a/popqa", 300), ("b/tofu", 200)):
        for number in range(2):
            write_seed(tmp_path, number, {"weightdb": asks([True] * FACTS, ms),
                                          "rag": asks([True] * FACTS, 200 + number)}, cell=cell)
    _, _, (overall, counts, by_cell, *details) = show(tmp_path, capsys)
    assert overall[0]["Answer time, ms"] == "200 (100 to 300)"
    assert {r["Against"]: r["Answer time"] for r in counts}["RAG"] == "1 win, 1 tie, 1 loss"
    assert len(by_cell) == 3 * 4 and len(details) == 3


def test_the_tables_say_who_was_right_more_often_and_where_the_answers_came_from(tmp_path, capsys):
    ours = [replace(r, source="base" if i < 10 else "shard") for i, r in enumerate(asks([True] * FACTS))]
    for number in range(2):
        write_seed(tmp_path, number, {"weightdb": ours, "rag": asks([True] * 20 + [False] * 20, 50)},
                   {"rag": busy(50)})
    _, text, (_, counts, by_cell, _) = show(tmp_path, capsys)
    [rag] = [r for r in by_cell if r["Against"] == "RAG"]
    assert rag["Accuracy"].startswith("win +50.0 [+") and rag["Answer time"] == "loss 2.00x"
    assert rag["Answer time with writes"] == "loss 2.00x"
    assert {r["Against"]: (r["Accuracy"], r["Answer time"]) for r in counts}["RAG"] == ("1 win", "1 loss")
    assert "WeightDB answered from: shard 75%, base 25%." in text


def test_the_first_answer_about_a_fact_counts_and_not_the_last(tmp_path, capsys):
    write_seed(tmp_path, 0, {s: [*asks([True] * FACTS), *asks([False] * FACTS)] for s in table.SYSTEMS})
    _, _, (overall, *_) = show(tmp_path, capsys)
    assert overall[0]["Right, %"] == "100"


def reseeded(change):
    """write_seed(), then `change` made to the summary of seed 1."""
    def write(root):
        write_seed(root, 1)
        path = root / "m/tofu/seed-1/summary.json"
        summaries = json.loads(path.read_text())
        change(summaries)
        write_summary(path, summaries)
    return write


@pytest.mark.parametrize("break_it, reason", [
    (lambda root: (root / "m/tofu/seed-1").mkdir(), "it has no finished run"),
    (lambda root: [write_seed(root, 1), (root / "m/tofu/seed-1/C-rag.csv").unlink()], "C-rag is missing"),
    (reseeded(lambda s: [r.update(seed=0) for r in s]), "its runs are of seed 0"),
    (reseeded(lambda s: s[-1]["verdicts"].update(correct=0)), "has other verdicts in its summary than in its answers"),
])
def test_a_seed_that_did_not_finish_or_is_not_what_it_says_is_left_out(tmp_path, capsys, break_it, reason):
    write_seed(tmp_path, 0)
    break_it(tmp_path)
    code, text, _ = show(tmp_path, capsys)
    [note] = [line for line in text.splitlines() if line.startswith("Left out.")]
    assert code == 1 and "Seeds 0." in text and note.startswith("Left out. m, tofu, seed 1: ") and reason in note


def test_a_cell_that_asks_about_one_fact_is_left_out_and_the_others_stay(tmp_path, capsys):
    write_seed(tmp_path, 0)
    write_seed(tmp_path, 0, {s: asks([True]) for s in table.SYSTEMS}, cell="m/popqa")
    code, text, _ = show(tmp_path, capsys)
    assert code == 1 and "## m, tofu" in text and "Left out. m, popqa: C asks about one fact only" in text


def test_questions_the_model_was_never_asked_are_named(tmp_path, capsys):
    unasked = [replace(r, source="over_budget") for r in asks([False] * FACTS)]
    write_seed(tmp_path, 0, {"long-context": unasked})
    code, text, _ = show(tmp_path, capsys)
    assert code == 0 and "m, tofu, seed 0, C-long-context: 40 of 40 questions were not asked, the prompt" in text


OTHER = [replace(r, question="another?") for r in asks([True] * FACTS)]


@pytest.mark.parametrize("change, reason", [
    ({"leave_out": [("B", "rag")]}, "B-rag is missing"),
    ({"reads": {"rag": asks([True] * 39)}}, "C-rag did not do the same operations as C-weightdb"),
    ({"reads": {"rag": [replace(r, pending=1) for r in asks([True] * FACTS)]}},
     "C-rag began before its load was trained"),
    ({"reads": {"one-lora": [replace(r, pending=1) for r in asks([True] * FACTS)]}},
     "C-one-lora began before its load was trained"),
    ({"reads": {"rag": OTHER}}, "C-rag did not do the same operations as C-weightdb"),
    ({"writes": {"rag": Run([replace(ASK, question="another?"), UPDATE], 1, 0, 0, 0, 0)}},
     "B-rag did not do the same operations as B-weightdb"),
    ({"reads": {"rag": [replace(asks([True])[0], answer=" "), *asks([True] * FACTS)[1:]]}},
     "C-rag counts an empty answer as right"),
    ({"writes": {s: Run([ASK], 1, 0, 0, 0, 0) for s in table.SYSTEMS}}, "B-rag has no write to measure"),
    ({"writes": {"rag": visible_after(None)}}, "B-rag has 1 writes that were never seen"),
])
def test_a_seed_in_which_something_went_wrong_is_left_out_and_named(tmp_path, capsys, change, reason):
    write_seed(tmp_path, 0)
    write_seed(tmp_path, 1, **change)
    code, text, _ = show(tmp_path, capsys)
    assert code == 1
    assert "Seeds 0." in text
    [note] = [line for line in text.splitlines() if line.startswith("Left out.")]
    assert note.startswith("Left out. m, tofu, seed 1: ") and reason in note


def test_a_cell_with_no_seed_left_has_no_table(tmp_path, capsys):
    write_seed(tmp_path, 0, leave_out=[("C", "weightdb")])
    code, text, found = show(tmp_path, capsys)
    assert code == 1 and not found and "Left out. m, tofu, seed 0: C-weightdb is missing" in text


def test_an_empty_answer_is_wrong_and_named(tmp_path, capsys):
    empty = replace(asks([False])[0], answer=" ")
    write_seed(tmp_path, 0, {"rag": [empty, *asks([True] * FACTS)[1:]]},
               {"one-lora": Run([replace(ASK, answer="", verdict="wrong"), UPDATE], 1, 0, 0, 0, 0)})
    code, text, (_, _, _, detail) = show(tmp_path, capsys)
    assert code == 0
    assert "Counted as wrong. m, tofu, seed 0, C-rag: 1 of 40 answers are empty" in text
    assert "Counted as wrong. m, tofu, seed 0, B-one-lora: 1 of 1 answers are empty" in text
    assert {r["System"]: r["Right, %"] for r in detail}["RAG"].startswith("97.5 ")


def test_a_folder_that_is_not_a_seed_is_not_read(tmp_path, capsys):
    write_seed(tmp_path, 0)
    (tmp_path / "m" / "tofu" / "seed-0").rename(tmp_path / "m" / "tofu" / "seed-0.unfinished-17")
    with pytest.raises(SystemExit):
        table.main([str(tmp_path)])
    assert "no run folder MODEL/DATASET/seed-N" in capsys.readouterr().err
