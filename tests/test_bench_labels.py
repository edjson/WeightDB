"""Grading by meaning: which answers a reader is asked about, and what the labels change in a run."""

import csv
import json
from dataclasses import replace

import pytest

from weightdb.bench import labels, table
from weightdb.bench.driver import Row, Run, summarize, write_csv, write_summary
from weightdb.bench.labels import Answer

ASK = Row("", "C", 0, "ask", "Dune", "author", "Who wrote Dune?", "", 0.0, 100.0, "", "shard", 1, "wrong",
          "Frank Herbert", None, 0.0, 0, "")
UPDATE = replace(ASK, kind="update", question="", object="new", verdict="", expected=None, visible_s=0.0)
REWORDED = Answer("tofu", "Who wrote Dune?", "Frank Herbert", "Herbert, first name Frank.")


def write_runs(root, answers, *, cell="m/tofu"):
    """A run folder with one system a key of `answers`, and its rows: (answer, verdict) each."""
    folder, summaries = root / cell / "seed-0", []
    for system, given in answers.items():
        rows = [replace(ASK, system=system, answer=a, verdict=v) for a, v in given]
        rows.append(replace(UPDATE, system=system))
        path = write_csv(folder / f"C-{system}.csv", rows)
        summaries.append({"system": system, "workload": "C", **summarize(Run(rows, 1, 0, 0, 0, 0)), "csv": path.name})
    write_summary(folder / "summary.json", summaries)
    return folder


def write_labels(path, given):
    path.write_text("".join(json.dumps(a._asdict() | {"right": r}) + "\n" for a, r in given))
    return path


def rows_of(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_only_answers_the_word_rule_calls_wrong_are_read_and_each_once(tmp_path):
    write_runs(tmp_path, {
        "rag": [(REWORDED.answer, "wrong"), ("Frank Herbert", "correct"), ("Old Name", "stale"), ("", "wrong")],
        "long-context": [(REWORDED.answer, "wrong"), ("Isaac Asimov", "wrong")],
    })
    asimov = REWORDED._replace(answer="Isaac Asimov")
    assert labels.to_read(tmp_path, {}) == [REWORDED, asimov]
    assert labels.to_read(tmp_path, {REWORDED: True}) == [asimov]


def test_the_list_does_not_say_which_system_answered(tmp_path):
    write_runs(tmp_path / "runs", {"rag": [(REWORDED.answer, "wrong")]})
    assert labels.main(["list", str(tmp_path / "runs"), str(tmp_path / "out.jsonl")]) == 0
    assert [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()] == [REWORDED._asdict()]


def test_a_question_the_model_goes_on_to_write_is_not_part_of_its_answer(tmp_path):
    write_runs(tmp_path, {"rag": [(REWORDED.answer + "\n\nQuestion: Who wrote Emma?\nAnswer: Austen", "wrong")]})
    assert labels.to_read(tmp_path, {}) == [REWORDED]


def test_labels_change_the_verdicts_and_counts_of_wrong_answers_and_nothing_else(tmp_path):
    asimov = REWORDED._replace(answer="Isaac Asimov")
    runs = write_runs(tmp_path / "runs", {
        "rag": [(REWORDED.answer, "wrong"), ("Isaac Asimov", "wrong"), ("Old Name", "stale"), ("", "wrong")],
        "weightdb": [("Frank Herbert", "correct")],
    })
    changed = labels.apply(tmp_path / "runs", {REWORDED: True, asimov: False}, tmp_path / "out")
    assert changed == {("rag", "correct"): 1}

    out = tmp_path / "out/m/tofu/seed-0"
    before, after = rows_of(runs / "C-rag.csv"), rows_of(out / "C-rag.csv")
    assert [r["verdict"] for r in after] == ["correct", "wrong", "stale", "wrong", ""]
    assert [r | {"verdict": ""} for r in after] == [r | {"verdict": ""} for r in before]
    assert (out / "C-weightdb.csv").read_bytes() == (runs / "C-weightdb.csv").read_bytes()

    old, new = (json.loads((f / "summary.json").read_text()) for f in (runs, out))
    assert new[0]["verdicts"] == old[0]["verdicts"] | {"correct": 1, "wrong": 2} and new[0]["accuracy"] == 0.25
    counted = ("verdicts", "accuracy")
    assert [{k: v for k, v in s.items() if k not in counted} for s in new] == [
        {k: v for k, v in s.items() if k not in counted} for s in old
    ]
    assert new[1] == old[1]


BACKWARDS = Answer("tofu", "Who wrote Dune?", "Frank Herbert", "Dune is the author of Frank Herbert.")


def test_a_label_can_take_back_what_the_words_called_right(tmp_path):
    write_runs(tmp_path / "runs", {"weightdb": [(BACKWARDS.answer, "correct"), ("Frank Herbert.", "correct")]})
    changed = labels.apply(tmp_path / "runs", {BACKWARDS: False}, tmp_path / "out")
    assert changed == {("weightdb", "wrong"): 1}
    [summary] = json.loads((tmp_path / "out/m/tofu/seed-0/summary.json").read_text())
    assert summary["accuracy"] == 0.5


def test_the_answers_called_right_are_read_only_on_request_and_not_if_word_for_word(tmp_path, capsys):
    write_runs(tmp_path, {"rag": [(BACKWARDS.answer, "correct"), ("frank herbert.", "correct"), ("Old", "stale")]})
    assert labels.to_read(tmp_path, {}) == []
    assert labels.to_read(tmp_path, {}, right=True) == [BACKWARDS]
    assert labels.main(["list", str(tmp_path), str(tmp_path / "out.jsonl"), "--right"]) == 0
    assert "1 different answers to read" in capsys.readouterr().out


def test_the_list_is_in_the_order_of_the_answers_and_leaves_out_those_with_a_label(tmp_path):
    write_runs(tmp_path / "runs", {"rag": [("C", "wrong"), ("A", "wrong")], "long-context": [("B", "wrong"), ("D", "wrong")]})
    done = write_labels(tmp_path / "labels.jsonl", [(REWORDED._replace(answer="D"), False)])
    args = ["list", str(tmp_path / "runs"), str(tmp_path / "out.jsonl"), "--labels", str(done)]
    assert labels.main(args) == 0
    listed = [json.loads(line)["answer"] for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert listed == ["A", "B", "C"]


@pytest.mark.parametrize("verdict", ["stale", "leaked", "not_live"])
def test_a_label_leaves_every_other_verdict_as_it_is(tmp_path, verdict):
    write_runs(tmp_path / "runs", {"rag": [(REWORDED.answer, verdict)]})
    assert not labels.apply(tmp_path / "runs", {REWORDED: True}, tmp_path / "out")
    assert rows_of(tmp_path / "out/m/tofu/seed-0/C-rag.csv")[0]["verdict"] == verdict


def test_an_answer_that_only_goes_on_to_the_next_question_is_empty(tmp_path):
    write_runs(tmp_path, {"rag": [("\n\nQuestion: Who wrote Emma?", "wrong")]})
    assert labels.to_read(tmp_path, {}) == []


def test_every_run_and_every_workload_is_graded_and_leftover_folders_are_not_read(tmp_path):
    for cell in ("a/tofu", "b/tofu"):
        folder = write_runs(tmp_path / "runs", {"rag": [(REWORDED.answer, "wrong")]}, cell=cell)
        (folder / "C-rag.csv").rename(folder / "B-rag.csv")
        text = (folder / "summary.json").read_text()
        (folder / "summary.json").write_text(text.replace("C-rag", "B-rag").replace('"workload": "C"', '"workload": "B"'))
    left = write_runs(tmp_path / "runs", {"rag": [("no label for this", "wrong")]}, cell="c/tofu")
    left.rename(left.with_name("seed-0.unfinished-17"))
    assert labels.apply(tmp_path / "runs", {REWORDED: True}, tmp_path / "out") == {("rag", "correct"): 2}
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a", "b"]


def test_a_label_missing_in_a_later_run_stops_it_before_the_first_is_written(tmp_path):
    write_runs(tmp_path / "runs", {"rag": [(REWORDED.answer, "wrong")]}, cell="a/tofu")
    write_runs(tmp_path / "runs", {"rag": [("Isaac Asimov", "wrong")]}, cell="b/tofu")
    with pytest.raises(ValueError, match="1 different answers have no label"):
        labels.apply(tmp_path / "runs", {REWORDED: True}, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_label_counts_only_for_its_own_dataset_question_and_stored_value(tmp_path):
    write_runs(tmp_path, {"rag": [(REWORDED.answer, "wrong")]})
    for other in ({"dataset": "popqa"}, {"question": "Who made Dune?"}, {"stored": "Brian Herbert"}):
        assert labels.to_read(tmp_path, {REWORDED._replace(**other): True}) == [REWORDED]


def test_a_missing_label_stops_the_grading_before_anything_is_written(tmp_path, capsys):
    write_runs(tmp_path / "runs", {"rag": [(REWORDED.answer, "wrong")]})
    path = write_labels(tmp_path / "labels.jsonl", [])
    with pytest.raises(SystemExit):
        labels.main(["apply", str(tmp_path / "runs"), str(path), str(tmp_path / "out")])
    assert "1 different answers have no label" in capsys.readouterr().err and not (tmp_path / "out").exists()


@pytest.mark.parametrize("given, message", [
    ([(REWORDED, None)], "must be true or false"),
    ([(REWORDED, "yes")], "must be true or false"),
    ([(REWORDED, True), (REWORDED, False)], "both right and wrong"),
])
def test_a_labels_file_that_is_not_clear_is_refused(tmp_path, given, message):
    with pytest.raises(ValueError, match=message):
        labels.read_labels(write_labels(tmp_path / "labels.jsonl", given))


def test_a_folder_that_exists_is_not_written_over(tmp_path, capsys):
    write_runs(tmp_path / "runs", {"rag": [(REWORDED.answer, "wrong")]})
    path = write_labels(tmp_path / "labels.jsonl", [(REWORDED, True)])
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit):
        labels.main(["apply", str(tmp_path / "runs"), str(path), str(tmp_path / "out")])
    assert "exists already" in capsys.readouterr().err


def test_a_folder_without_runs_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no run folder"):
        labels.to_read(tmp_path, {})


def test_the_tables_read_the_graded_runs(tmp_path):
    write_runs(tmp_path / "runs", {"rag": [(REWORDED.answer, "wrong")]})
    path = write_labels(tmp_path / "labels.jsonl", [(REWORDED, True)])
    assert labels.main(["apply", str(tmp_path / "runs"), str(path), str(tmp_path / "out")]) == 0
    [before], [after] = table.read(tmp_path / "runs"), table.read(tmp_path / "out")
    assert list(table.first_answers(before, "rag").values()) == [False]
    assert list(table.first_answers(after, "rag").values()) == [True]
