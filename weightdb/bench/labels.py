"""Grade bench runs by meaning: a second look, by a reader, at the answers the word rule judged.

    python -m weightdb.bench.labels list runs/grid to-read.jsonl --labels labels.jsonl
    python -m weightdb.bench.labels apply runs/grid labels.jsonl runs/by-meaning

The grader (weightdb.bench.grade) looks for the stored words. It misses an answer that says the same
in other words, and a system that answers from a prompt rewords far more often than a shard, which
repeats the sentence it was trained on. It also takes an answer that has the words and says something
else, such as "Emma is the author of Jane Austen".

`list` writes every different answer it called wrong that has no label yet, one JSON object a line, with
the question and the value stored when it was asked, but not which system gave it. With --right it
writes those it called right too, but for the ones that are the stored value word for word. A reader
adds "right": true or false to each. `apply` writes the runs again with every labelled answer counted as
its label says. Verdicts other than "wrong" and "correct" stay, and nothing else in a run changes, so
weightdb.bench.table reads the copies like any other runs.

An empty answer is wrong and needs no label. `apply` stops at any other wrong answer without one. An
answer the grader called right stays right without one.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from weightdb.bench.driver import write_summary
from weightdb.bench.grade import Verdict
from weightdb.bench.table import seed_folders


class Answer(NamedTuple):
    """What a label is about. Two systems that gave the same answer share it."""

    dataset: str
    question: str
    stored: str
    """The value live when the question was asked."""
    answer: str


def said(answer: str) -> str:
    """The answer without the next question that a base model may go on to write."""
    return answer.split("\n\nQuestion:")[0].strip()


def read_labels(path: Path) -> dict[Answer, bool]:
    """ValueError for a line without a label, or two different labels for one answer."""
    labels: dict[Answer, bool] = {}
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            row = json.loads(line)
            if (right := row.get("right")) is not True and right is not False:
                raise ValueError(f'{path}, line {number}: "right" must be true or false, got {right!r}')
            answer = Answer(*(row[k] for k in Answer._fields))
            if labels.setdefault(answer, right) != right:
                raise ValueError(f"{path}, line {number}: labelled both right and wrong: {answer}")
    return labels


def to_read(root: Path, labels: Mapping[Answer, bool], *, right: bool = False) -> list[Answer]:
    """Every different answer under `root` that apply() needs a label for and `labels` lacks, in an
    order that does not tell which system gave it. With `right`, also those the word rule called
    right that are not the stored value word for word."""
    judged = {Verdict.WRONG, Verdict.CORRECT} if right else {Verdict.WRONG}
    found = {
        answer
        for folder in seed_folders(root)
        for summary in json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        for row in _rows(folder / summary["csv"])[1]
        if row["verdict"] in judged and (answer := _answer(folder, row)) is not None
        and not (row["verdict"] == Verdict.CORRECT and _plain(answer.answer) == _plain(answer.stored))
    }
    return sorted(found - set(labels))


def apply(root: Path, labels: Mapping[Answer, bool], out: Path) -> Counter[tuple[str, str]]:
    """Write every run under `root` to `out`, graded by the word rule and `labels`. Returns how many
    answers changed, by (system, new verdict). ValueError, before anything is written, if an answer
    called wrong has no label."""
    if missing := to_read(root, labels):
        raise ValueError(f"{len(missing)} different answers have no label, the first is {missing[0]}")
    changed: Counter[tuple[str, str]] = Counter()
    for source in seed_folders(root):
        folder = out / source.relative_to(root)
        folder.mkdir(parents=True, exist_ok=True)
        summaries = json.loads((source / "summary.json").read_text(encoding="utf-8"))
        for summary in summaries:
            columns, rows = _rows(source / summary["csv"])
            for row in rows:
                if row["verdict"] not in (Verdict.WRONG, Verdict.CORRECT):
                    continue
                right = labels.get(answer) if (answer := _answer(source, row)) is not None else None
                verdict = row["verdict"] if right is None else (Verdict.CORRECT if right else Verdict.WRONG).value
                if verdict != row["verdict"]:
                    row["verdict"] = verdict
                    changed[summary["system"], verdict] += 1
            with (folder / summary["csv"]).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, columns)
                writer.writeheader()
                writer.writerows(rows)
            verdicts = Counter(row["verdict"] for row in rows if row["kind"] == "ask")
            summary["verdicts"] = {v: verdicts[v] for v in summary["verdicts"]}
            if summary["asks"]:
                summary["accuracy"] = round(verdicts[Verdict.CORRECT] / summary["asks"], 4)
        write_summary(folder / "summary.json", summaries)
    return changed


def _rows(path: Path) -> tuple[Sequence[str], list[dict[str, Any]]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return reader.fieldnames or (), rows


def _answer(folder: Path, row: Mapping[str, str]) -> Answer | None:
    """What a reader judges about this row of a run in `folder`. None if there is nothing to read."""
    if row["kind"] != "ask" or not (answer := said(row["answer"])):
        return None
    return Answer(folder.parts[-2], row["question"], row["expected"], answer)


def _plain(text: str) -> str:
    return " ".join(text.split()).casefold().rstrip(".")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = p.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("list", help="write the answers a reader has to judge")
    ask.add_argument("root", type=Path, help="folder of run folders, MODEL/DATASET/seed-N")
    ask.add_argument("out", type=Path, help="JSON lines file to write")
    ask.add_argument("--labels", type=Path, help="labels there are already")
    ask.add_argument("--right", action="store_true", help="also the answers the word rule called right")
    use = commands.add_parser("apply", help="write the runs again, graded with the labels")
    use.add_argument("root", type=Path, help="folder of run folders, MODEL/DATASET/seed-N")
    use.add_argument("labels", type=Path, help="JSON lines file with the labels")
    use.add_argument("out", type=Path, help="new folder for the graded runs")
    args = p.parse_args(argv)
    try:
        labels = read_labels(args.labels) if args.labels else {}
        if args.command == "list":
            answers = to_read(args.root, labels, right=args.right)
            args.out.write_text(
                "".join(json.dumps(a._asdict(), ensure_ascii=False) + "\n" for a in answers), encoding="utf-8"
            )
            print(f"{len(answers)} different answers to read, in {args.out}")
        else:
            if args.out.exists():
                raise ValueError(f"{args.out} exists already")
            changed = apply(args.root, labels, args.out)
            for (system, verdict), n in sorted(changed.items()):
                print(f"{system}: {n} answers are {verdict} by their labels")
    except (OSError, ValueError) as e:
        p.error(str(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
