"""Grader: does an answer agree with the facts that were live when its question was asked?

Each answer is graded against the ledger at its asked_at (weightdb.types.Answer.asked_at),
so an answer given before an update is held to the value live then, not to today's.

Verdicts for a question about (subject, relation) asked at time t:

    correct    the answer matches the value live at t
    stale      it matches an older value that an update replaced
    leaked     it matches a value from before the fact's last delete
    wrong      the fact is live at t and the answer matches none of its values
    not_live   no fact is live at t, and the answer matches none of its past values

How an answer matches a value depends on the dataset (Match). Short objects, as in PopQA and
MQuAKE: the value or one of its aliases appears in the answer as whole words, ignoring case
and accents. Sentence-length objects, as in TOFU: ROUGE-L recall of the value's words in the
answer is at least ROUGE_L_THRESHOLD. When the answer matches several values, the closest
one wins: the highest score, then the most words matched. An exact tie goes to correct, then
stale, then leaked.
"""

from __future__ import annotations

import csv
import os
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass, fields
from enum import StrEnum
from pathlib import Path

from weightdb.ledger import Ledger

ROUGE_L_THRESHOLD = 0.5
"""Recall of the value's words needed to match it. A shard trained on a TOFU answer gives
back most of its wording. Against TOFU's own answers, its paraphrased answers score 0.38 at
the median, its perturbed (wrong) answers 0.31 and another question's answer 0.10, so a
model that rewords a right answer can fall below the line, and one that keeps the frame of
a wrong answer can pass it."""


class Match(StrEnum):
    CONTAINS = "contains"
    """Short objects: the value or an alias appears in the answer as whole words."""
    ROUGE_L = "rouge_l"
    """Sentence-length objects: ROUGE-L recall of the value's words in the answer."""


class Verdict(StrEnum):
    CORRECT = "correct"
    STALE = "stale"
    LEAKED = "leaked"
    WRONG = "wrong"
    NOT_LIVE = "not_live"


_TIE_ORDER = {Verdict.LEAKED: 0, Verdict.STALE: 1, Verdict.CORRECT: 2}


@dataclass(frozen=True, slots=True)
class Graded:
    asked_at: float
    subject: str
    relation: str
    answer: str
    verdict: Verdict
    expected: str | None
    """The value live at asked_at, if any."""
    matched: str | None
    """The value the answer matched, if any."""
    score: float
    """How well the answer matched its closest value, from 0 to 1."""


class Grader:
    def __init__(
        self,
        ledger: Ledger,
        *,
        match: Match,
        aliases: Mapping[str, Iterable[str]] | None = None,
        threshold: float = ROUGE_L_THRESHOLD,
    ) -> None:
        """aliases: other strings that count as a value, keyed by the value (the dataset's
        alias table). threshold: the ROUGE-L recall needed to match, from 0 (exclusive) to 1."""
        if not 0 < threshold <= 1:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self._ledger = ledger
        self._match = Match(match)
        self._threshold = threshold
        self._aliases: dict[tuple[str, ...], list[str]] = {}
        for value, others in (aliases or {}).items():
            self._aliases.setdefault(words(value), []).extend(others)

    def grade(self, asked_at: float, subject: str, relation: str, answer: str) -> Graded:
        rows = [f for f in self._ledger.fact_history(subject, relation) if f.created_at <= asked_at]
        live = next((f for f in rows if f.live_at(asked_at)), None)
        ended = [f for f in rows if f is not live]
        last_delete = max((f.deleted_at for f in ended if f.replaced_by is None), default=float("-inf"))
        values = [] if live is None else [(Verdict.CORRECT, live.object)]
        values += [
            (Verdict.LEAKED if f.created_at < last_delete else Verdict.STALE, f.object) for f in ended
        ]

        answer_words = words(answer)
        score, _, _, verdict, matched = max(
            ((*self._score(answer_words, value), _TIE_ORDER[v], v, value) for v, value in values),
            default=(0.0, 0, 0, None, None),
        )
        if verdict is None or score < self._threshold:
            verdict, matched = (Verdict.NOT_LIVE if live is None else Verdict.WRONG), None
        return Graded(
            asked_at=asked_at,
            subject=subject,
            relation=relation,
            answer=answer,
            verdict=verdict,
            expected=None if live is None else live.object,
            matched=matched,
            score=score,
        )

    def _score(self, answer: Sequence[str], value: str) -> tuple[float, int]:
        """(score, words matched) of the answer against the value and its aliases."""
        best = (0.0, 0)
        for ref in [words(value), *map(words, self._aliases.get(words(value), ()))]:
            if not ref:
                continue
            if self._match is Match.CONTAINS:
                found = _contains(answer, ref)
                candidate = (1.0, len(ref)) if found else (0.0, 0)
            else:
                common = _lcs(ref, answer)
                candidate = (common / len(ref), common)
            best = max(best, candidate)
        return best


def words(text: str) -> tuple[str, ...]:
    """The words of `text` for matching: case folded, accents dropped, punctuation removed."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return tuple(re.findall(r"[^\W_]+", text))


def rouge_l_recall(reference: str, answer: str) -> float:
    """Share of the reference's words that appear in the answer in order (longest common
    subsequence over the reference's length). 0 for a reference with no words."""
    ref = words(reference)
    return _lcs(ref, words(answer)) / len(ref) if ref else 0.0


def write_csv(path: str | os.PathLike[str], rows: Iterable[Graded]) -> Path:
    """Graded rows as CSV, one column per Graded field."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([field.name for field in fields(Graded)])
        writer.writerows(astuple(row) for row in rows)
    return path


def _contains(text: Sequence[str], phrase: Sequence[str]) -> bool:
    n = len(phrase)
    return any(tuple(text[i : i + n]) == tuple(phrase) for i in range(len(text) - n + 1))


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]
