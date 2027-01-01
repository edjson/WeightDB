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
and accents. An alias of SHORT_ALIAS letters or fewer is an abbreviation and counts only in
capitals. A value does not count where it shares a word with a mention of the subject's
name, unless it holds the whole name: an answer that repeats "Ford Mustang" has not said
that Ford makes it, nor one about "the US Open" that it is in the US. The name is found only
as the dataset words it, and also where the answer's own words happen to spell it.
Sentence-length objects, as in TOFU: ROUGE-L recall of the value's fact words in the answer
is at least ROUGE_L_THRESHOLD, and the answer gives every fact word the value cannot be
stated without, meaning each of a short set (REQUIRED_FACT_WORDS) and every number among
them. When the answer matches several values, the closest one wins: the highest score, then
the most of its words found. An exact tie goes to correct, then stale, then leaked.

A sentence value's fact words are the ones that state its fact rather than frame it: its
words outside the question's (TOFU's relation) and FUNCTION_WORDS, then outside every other
value the fact can take (the choices the dataset offers for it and the values it had), then
outside the subject's name, each step taken only if it leaves a word. A TOFU answer and its
perturbed answers share most of their wording, so only the words they don't share tell an
answer that states the fact from one that echoes the question or swaps in a wrong place.

Each step compares stems (stem), not words, so a word frames another form of itself whichever
way round the two are: a value that answers "What genre did X write in?" with "X wrote in the
genre of Mythology" is left with "mythology" alone, and an answer that keeps that frame but
names another genre states nothing. The subject's name frames the value only where the question
names the subject; asked "What is the full name of the author born in ...?", an answer states
the fact by giving the name.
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
from weightdb.types import Fact

if TYPE_CHECKING:
    from weightdb.bench.datasets import Dataset

ROUGE_L_THRESHOLD = 0.5
"""Recall of the value's fact words needed to match it. A shard trained on a TOFU answer gives
back its wording, and with it every fact word. Words are not meaning: of TOFU's 800
paraphrased answers, 145 reach the line against the answer they reword, while 5 of its 4000
perturbed (wrong) answers and none of its 4000 questions, echoed back, do."""

REQUIRED_FACT_WORDS = 3
"""Fact words few enough that recall is no test of them: with this many or fewer, an answer has
to give every one, not ROUGE_L_THRESHOLD of them. A value left with two fact words passes on one
("German poetry" for "German Literature"), and one left with three passes on two ("Maria Estela
Lopez" for "Maria Estela Gutierrez"), because what the answer drops is the word that tells the
values apart. Above this a value states its fact over a whole sentence, where an answer that
rewords it drops words without contradicting it, and recall is what reads that."""

FUNCTION_WORDS = frozenset(
    """a an the and or but nor so yet if of in on at to for from by with about as into onto
    over under between through during before after than then that this these those there here
    is are was were be been being am do does did have has had will would shall should can
    could may might must i me my you your he him his she her it its we us our they them their
    who whom whose which what where when why how also very s""".split()
)
"""Words that frame a sentence rather than state a fact. "s" is one of them because words()
reads a possessive as two words: "the author's full name" gives "author" and "s"."""


WORD_ENDINGS = (("ings", ""), ("ing", ""), ("ies", "y"), ("ied", "y"), ("es", ""), ("ed", ""), ("s", ""))
"""Plural and verb endings, longest first, as (ending, what replaces it). stem() takes one off,
so a question's word and a value's word that differ only by an ending are the same word in
either direction: a question about an author's books frames "book", and one about the book they
wrote frames "writes", "writing" and "written"."""

STEM_MIN = 3
"""Letters a stem keeps, so a short word is left whole rather than cut to nothing."""

KEEP_FINAL_S = ("ss", "us", "is")
"""Words whose last "s" belongs to them instead of making a plural: "address", "focus"."""

KEEP_DOUBLE = "aeiouls"
"""Letters a stem keeps doubled, so "called" gives "call" while "stopped" gives "stop"."""

IRREGULAR_STEMS = {
    form: group.split()[0]
    for group in """begin began begun, break broke broken, bring brought, child children,
    choose chose chosen, find found, grow grew grown, leave left, overcome overcame,
    see saw seen, spend spent, take took taken, tell told, win won, woman women,
    write wrote written""".split(",")
    for form in group.split()
}
"""Words no ending turns into one another, each form keyed to the first of its group. Each group
is a word of which a TOFU question and its answer hold two forms, read by hand. A few of the 4000
facts hold two forms of another word, such as "drawn" and "draws" or "life" and "lives", and there
the answer's form counts as a fact word. A wide list of English irregulars would cover those too,
but it brings its own mistakes, reading the "Lit" of "Chick Lit" as "light" and the "lives" of
"lives in Havana" as "life"."""


SHORT_ALIAS = 3
"""An alias with this many letters or fewer counts only if written in capitals, such as "US"
or "U.S.", and then only where the answer writes it in capitals too, so "tell us" doesn't
match. An answer all in capitals can't show that, so there it counts only as the whole answer:
"IT" matches, "IT IS NOT IN MY NOTES." doesn't. Others don't count: the datasets list codes
such as "it" for Italian and "he" for Hebrew, nicknames such as "Don", and single letters, which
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
        asked = {stem(w) for w in words(relation)}
        question = asked | _FUNCTION_STEMS
        name = {stem(w) for w in words(subject)}
        if not name <= asked:
            name = set()
        scored = []
        for v, value in values:
            own = words(value)
            others = {stem(w) for k in known if k != own for w in k}
            frames = (question, others, name)
            score = self._score(answer_words, answer.isupper(), words(subject), own, frames)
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

    def given_away(self, t: float, fact: Fact, facts: Iterable[Fact]) -> bool:
        """Whether another of `facts` states `fact`'s object: its own object, given at `t` as
        the answer to `fact`'s question, grades correct. Deleting such a fact tests the other
        fact, not the delete."""
        return any(
            o.id != fact.id
            and self.grade(t, fact.subject, fact.relation, o.object).verdict is Verdict.CORRECT
            for o in facts
        )

    def _score(
        self,
        answer: tuple[Sequence[str], Sequence[str]],
        capitals: bool,
        subject: tuple[str, ...],
        value: tuple[str, ...],
        frames: Sequence[set[str]],
    ) -> tuple[float, int]:
        """(score, words of the value or alias found) of the answer, as words case folded
        and as written, against the value and its aliases. `subject` is the words of its
        name, case folded, and a short value does not count inside it. A sentence value
        scores only on its fact words: its words outside each of `frames` in turn, while any
        are left. An answer that leaves out one the value cannot be stated without
        (_missing) scores nothing against it. `capitals`: the answer is all in capitals (see
        SHORT_ALIAS)."""
        best = (0.0, 0)
        mentions = [range(i, i + len(subject)) for i in _starts(answer[0], subject)]
        for ref, folded in [(value, True), *self._aliases.get(value, ())]:
            if not ref:
                continue
            text = answer[0] if folded else answer[1]
            if self._match is Match.CONTAINS:
                found = tuple(text) == ref if capitals and not folded else _contains(text, ref, mentions)
                candidate = (1.0, len(ref)) if found else (0.0, 0)
            else:
                fact = _fact_words(ref, frames) if folded else ref
                if _missing(fact, text):
                    continue
                candidate = (_lcs(fact, text) / len(fact), _lcs(ref, text))
            best = max(best, candidate)
        return best


def words(text: str, *, fold: bool = True) -> tuple[str, ...]:
    """The words of `text` for matching: case folded unless `fold` is false, accents dropped,
    punctuation removed."""
    text = unicodedata.normalize("NFKD", text.casefold() if fold else text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return tuple(re.findall(r"[^\W_]+", text))


def stem(word: str) -> str:
    """`word` with one plural or verb ending off (WORD_ENDINGS, IRREGULAR_STEMS), so its forms
    all give the same stem and comparing two words' stems works whichever form each is in: book
    and books, identify and identifies, award and awarded, write, writes, writing, wrote and
    written. The stem need not be a word of its own ("write" gives "writ")."""
    word = IRREGULAR_STEMS.get(word, word)
    for ending, replacement in WORD_ENDINGS:
        if not word.endswith(ending) or len(word) - len(ending) < STEM_MIN:
            continue
        if ending == "s" and word.endswith(KEEP_FINAL_S):
            break
        word = word[: -len(ending)] + replacement
        if not replacement and word[-1] == word[-2] and word[-1] not in KEEP_DOUBLE:
            word = word[:-1]
        break
    return word[:-1] if len(word) > STEM_MIN and word.endswith("e") else word


_FUNCTION_STEMS = frozenset(map(stem, FUNCTION_WORDS))
"""FUNCTION_WORDS as stems, to compare with a value word's stem. That frames a few more words
than the list has: 324 of TOFU's 4000 answers hold "theme", "themes" or "themed", which share a
stem with "them", or "having", "beings" or "willed"."""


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


def _number(word: str) -> str:
    """`word`'s digits, leading zeros dropped, or "" if it holds none: "13th" and "13" both give
    "13", "03" gives "3", "1960s" gives "1960"."""
    digits = "".join(c for c in word if c.isdigit())
    return digits.lstrip("0") or digits


def _missing(fact: tuple[str, ...], text: Sequence[str]) -> bool:
    """Whether `text` leaves out a fact word the value cannot be stated without: one of a short
    set (REQUIRED_FACT_WORDS), or a number among the fact words, which is a whole fact in one
    word. A date, a count or a price is wrong when its number is wrong, however much of the
    wording around it the answer repeats, and an answer that leaves the number out has not given
    it either. A number counts by its digits (_number), so an answer that writes "the 13th of
    March" where the value wrote "03/13" still gives it."""
    required = fact if len(fact) <= REQUIRED_FACT_WORDS else [w for w in fact if _number(w)]
    if not required:
        return False
    given, numbers = set(text), {n for w in text if (n := _number(w))}
    return any(_number(w) not in numbers if _number(w) else w not in given for w in required)


def _fact_words(ref: tuple[str, ...], frames: Sequence[set[str]]) -> tuple[str, ...]:
    """`ref`'s words that none of `frames` explains: the ones whose stem is in no frame, frame
    by frame while any word is left."""
    kept = [(word, stem(word)) for word in ref]
    for frame in frames:
        rest = [pair for pair in kept if pair[1] not in frame]
        if not rest:
            break
        kept = rest
    return tuple(word for word, _ in kept)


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


def _contains(text: Sequence[str], phrase: Sequence[str], mentions: Sequence[range] = ()) -> bool:
    """Whether `phrase` appears in `text` at a place that, for each of `mentions`, lies clear of
    it or holds all of it."""
    n = len(phrase)
    return any(
        all(i + n <= m.start or m.stop <= i or (i <= m.start and m.stop <= i + n) for m in mentions)
        for i in _starts(text, phrase)
    )


def _starts(text: Sequence[str], phrase: Sequence[str]) -> list[int]:
    n = len(phrase)
    return [i for i in range(len(text) - n + 1) if tuple(text[i : i + n]) == tuple(phrase)]


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]
