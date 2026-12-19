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
and accents, except that an alias of SHORT_ALIAS letters or fewer is an abbreviation and
counts only in capitals. Sentence-length objects, as in TOFU: ROUGE-L recall of the value's
fact words in the answer is at least ROUGE_L_THRESHOLD. When the answer matches several
values, the closest one wins: the highest score, then the most of its words found. An exact
tie goes to correct, then stale, then leaked.

A sentence value's fact words are the ones that state its fact rather than frame it: its
words outside the question's (TOFU's relation) and FUNCTION_WORDS, then outside every other
value the fact can take (the choices the dataset offers for it and the values it had), then
outside the subject's name, each step taken only if it leaves a word. A TOFU answer and its
perturbed answers share most of their wording, so only the words they don't share tell an
answer that states the fact from one that echoes the question or swaps in a wrong place.

A question frames its words in their other forms too (WORD_SUFFIXES, IRREGULAR_FORMS), so a
value that answers "What genre did X write in?" with "X wrote in the genre of Mythology" is
left with "mythology" alone, and an answer that keeps that frame but names another genre
states nothing. The subject's name frames the value only where the question names the
subject; asked "What is the full name of the author born in ...?", an answer states the fact
by giving the name.
"""

from __future__ import annotations

import csv
import os
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import astuple, dataclass, fields
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from weightdb.ledger import Ledger
from weightdb.shards import normalize_subject

if TYPE_CHECKING:
    from weightdb.bench.datasets import Dataset

ROUGE_L_THRESHOLD = 0.5
"""Recall of the value's fact words needed to match it. A shard trained on a TOFU answer gives
back its wording, and with it every fact word. Words are not meaning: of TOFU's 800
paraphrased answers, 161 reach the line against the answer they reword, while 5 of its 4000
perturbed (wrong) answers and none of its 4000 questions, echoed back, do."""

FUNCTION_WORDS = frozenset(
    """a an the and or but nor so yet if of in on at to for from by with about as into onto
    over under between through during before after than then that this these those there here
    is are was were be been being am do does did have has had will would shall should can
    could may might must i me my you your he him his she her it its we us our they them their
    who whom whose which what where when why how also very s""".split()
)
"""Words that frame a sentence rather than state a fact. "s" is one of them because words()
reads a possessive as two words: "the author's full name" gives "author" and "s"."""


WORD_SUFFIXES = ("s", "es", "ed", "d", "ing")
"""Endings that make another form of a question's word, so a value that echoes the question in
another form doesn't count as stating its fact: a question about an author's book frames
"books" too, and one that asks what they publish frames "publishes" and "publishing"."""

IRREGULAR_FORMS = {
    word: tuple(group.split())
    for group in """begin began begun, bring brought, choose chose chosen, find found,
    grow grew grown, leave left, see saw seen, spend spent, take took taken, tell told,
    win won, write wrote written""".split(",")
    for word in group.split()
}
"""Other forms of a question's word that no WORD_SUFFIXES ending makes, keyed by the word: the
irregular verbs TOFU's questions ask with, each group as all of its forms. A question that asks
what an author wrote is echoed by a value saying they wrote it, and no ending turns "write" into
"wrote": such a form survives as a fact word in 40 of TOFU's 4000 values, and twice it is one of
only two, where echoing the question alone scores exactly the threshold and passes."""


SHORT_ALIAS = 3
"""An alias with this many letters or fewer counts only if written in capitals, such as "US"
or "U.S.", and then only where the answer writes it in capitals too, so "tell us" doesn't
match. An answer all in capitals can't show that, so there it counts only as the whole answer:
"IT" matches, "IT IS NOT IN MY NOTES." doesn't. Others don't count: the datasets list codes
such as "it" for Italy and "he" for Hebrew, nicknames such as "Don", and single letters, which
ordinary words would match."""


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
    def __init__(self, ledger: Ledger, dataset: Dataset, *, threshold: float = ROUGE_L_THRESHOLD) -> None:
        """Grades answers about `dataset`'s facts in `ledger` with the dataset's match, alias
        table and choices, every value each fact can take: a sentence value's words that another
        choice has don't count. threshold: the ROUGE-L recall needed to match, from 0
        (exclusive) to 1."""
        if not 0 < threshold <= 1:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self._ledger = ledger
        self._match = dataset.match
        self._threshold = threshold
        self._aliases: dict[tuple[str, ...], list[_Ref]] = {}
        for value, others in dataset.aliases.items():
            refs = self._aliases.setdefault(words(value), [])
            refs.extend(ref for ref in map(_alias_ref, others) if ref is not None)
        self._choices: dict[tuple[str, str], list[str]] = {}
        for (subject, relation), values in dataset.choices.items():
            self._choices.setdefault(_key(subject, relation), []).extend(values)

    def grade(self, asked_at: float, subject: str, relation: str, answer: str) -> Graded:
        rows = [f for f in self._ledger.fact_history(subject, relation) if f.created_at <= asked_at]
        live = next((f for f in rows if f.live_at(asked_at)), None)
        ended = [f for f in rows if f is not live]
        last_delete = max((f.deleted_at for f in ended if f.replaced_by is None), default=float("-inf"))
        values = [] if live is None else [(Verdict.CORRECT, live.object)]
        values += [
            (Verdict.LEAKED if f.created_at < last_delete else Verdict.STALE, f.object) for f in ended
        ]

        answer_words = (words(answer), words(answer, fold=False))
        choices = self._choices.get(_key(subject, relation), ())
        known = {words(value) for value in [*choices, *(f.object for f in rows)]}
        asked = set(words(relation))
        question = _forms(asked) | FUNCTION_WORDS
        name = set(words(subject))
        if not name <= asked:
            name = set()
        scored = []
        for v, value in values:
            own = words(value)
            others = set().union(*(k for k in known if k != own))
            frames = (question, others, name)
            score = self._score(answer_words, answer.isupper(), own, frames)
            scored.append((*score, _TIE_ORDER[v], v, value))
        score, _, _, verdict, matched = max(scored, default=(0.0, 0, 0, None, None))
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

    def _score(
        self,
        answer: tuple[Sequence[str], Sequence[str]],
        capitals: bool,
        value: tuple[str, ...],
        frames: Sequence[set[str]],
    ) -> tuple[float, int]:
        """(score, words of the value or alias found) of the answer, as words case folded and as
        written, against the value and its aliases. A sentence value scores only on its fact
        words: its words outside each of `frames` in turn, while any are left. `capitals`: the
        answer is all in capitals (see SHORT_ALIAS)."""
        best = (0.0, 0)
        for ref, folded in [(value, True), *self._aliases.get(value, ())]:
            if not ref:
                continue
            text = answer[0] if folded else answer[1]
            if self._match is Match.CONTAINS:
                found = tuple(text) == ref if capitals and not folded else _contains(text, ref)
                candidate = (1.0, len(ref)) if found else (0.0, 0)
            else:
                fact = _fact_words(ref, frames) if folded else ref
                candidate = (_lcs(fact, text) / len(fact), _lcs(ref, text))
            best = max(best, candidate)
        return best


def words(text: str, *, fold: bool = True) -> tuple[str, ...]:
    """The words of `text` for matching: case folded unless `fold` is false, accents dropped,
    punctuation removed."""
    text = unicodedata.normalize("NFKD", text.casefold() if fold else text)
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


_Ref = tuple[tuple[str, ...], bool]
"""A value or alias as words, and whether they are case folded."""


def _forms(asked: set[str]) -> set[str]:
    """`asked` and the other forms of each of its words, by WORD_SUFFIXES and IRREGULAR_FORMS."""
    forms = set(asked)
    for word in asked:
        forms.update(word + suffix for suffix in WORD_SUFFIXES)
        forms.update(IRREGULAR_FORMS.get(word, ()))
    return forms


def _fact_words(ref: tuple[str, ...], frames: Sequence[set[str]]) -> tuple[str, ...]:
    for frame in frames:
        rest = tuple(w for w in ref if w not in frame)
        if not rest:
            break
        ref = rest
    return ref


def _key(subject: str, relation: str) -> tuple[str, str]:
    return normalize_subject(subject), normalize_subject(relation)


def _alias_ref(alias: str) -> _Ref | None:
    folded = words(alias)
    letters = sum(map(len, folded))
    if letters > SHORT_ALIAS:
        return folded, True
    if letters > 1 and alias.isupper():
        return words(alias, fold=False), False
    return None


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
