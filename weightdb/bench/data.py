"""Data builder: facts -> question-and-answer examples.

The trainer learns from split="train". Evaluation asks split="eval" questions, which never
appear among the training ones, so a score shows that a shard learned the fact rather than
memorized a question. Plain fine-tuning learns Example.answer; distillation has the teacher
answer each question with the facts in its prompt instead (see weightdb.prompts).

Questions come from the templates in weightdb.bench.templates. A relation that is a whole
question (TOFU) is asked as is and in light reframings. A short label (PopQA,
MQuAKE-Remastered) fills its kind's templates, which always name the subject so the router
can find the shard.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from weightdb.bench.templates import ALIASES, GENERIC, KINDS, REWORDINGS, WHOLE_QUESTION, Phrasings
from weightdb.shards import normalize_subject
from weightdb.types import Fact

Split = Literal["train", "eval"]

MAX_LABEL_WORDS = 6
"""A relation with more words than this, a "?", or a final "." is a whole question."""


@dataclass(frozen=True, slots=True)
class Example:
    fact_id: int
    question: str
    answer: str


class BuildExamples(Protocol):
    def __call__(
        self, facts: Sequence[Fact], *, split: Split = "train", per_fact: int = 1, seed: int = 0
    ) -> list[Example]: ...


def build_examples(
    facts: Sequence[Fact], *, split: Split = "train", per_fact: int = 1, seed: int = 0
) -> list[Example]:
    """`per_fact` examples about each fact, in fact order, the same every time for the same
    arguments.

    A fact's examples take its questions(fact, split=split, seed=seed) in order, so they
    are distinct while the pool lasts. Past the pool size they start again from the first.
    """
    _check_split(split)
    if per_fact < 1:
        raise ValueError(f"per_fact must be at least 1, got {per_fact}")
    examples = []
    for fact in facts:
        pool = questions(fact, split=split, seed=seed)
        examples.extend(Example(fact.id, pool[i % len(pool)], fact.object) for i in range(per_fact))
    return examples


def questions(fact: Fact, *, split: Split = "train", seed: int = 0) -> tuple[str, ...]:
    """Every distinct question asked about `fact` in `split`, in the order `seed` picks for
    this fact.

    Eval questions come only from eval templates, and none of them is also a train question
    about the same fact, compared after normalize_subject. ValueError if that leaves none.
    """
    _check_split(split)
    relation = fact.relation.strip()
    whole = _is_whole_question(relation)
    phrasings = WHOLE_QUESTION if whole else _kind(relation)
    subject = normalize_subject(fact.subject)
    # A label's templates always name the subject. A framing must not change whether a whole
    # question names it, since a question that leaves the subject out may be asking for it.
    named = _names(subject, normalize_subject(relation)) if whole else None
    fields = {
        "subject": fact.subject,
        "owner": _possessive(fact.subject),
        "relation": relation,
        "question": relation,
    }
    train = _fill(phrasings.train, fields, subject, named)
    if split == "train":
        pool = list(train.values())
    else:
        reworded = _reword(relation)
        if whole and _names(subject, normalize_subject(reworded)) == named:
            fields["question"] = reworded
        held_out = _fill(phrasings.eval, fields, subject, named)
        pool = [q for key, q in held_out.items() if key not in train]
        if not pool:
            raise ValueError(f"every eval question about fact {fact.id} is also a train question")
    return tuple(pool[i] for i in _order(seed, split, fact.id, len(pool)))


def _check_split(split: str) -> None:
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")


def _is_whole_question(relation: str) -> bool:
    return "?" in relation or relation.endswith(".") or len(relation.split()) > MAX_LABEL_WORDS


def _kind(label: str) -> Phrasings:
    key = normalize_subject(label)
    return KINDS.get(ALIASES.get(key, key), GENERIC)


def _reword(question: str) -> str:
    for opener, replacement in REWORDINGS:
        if question.startswith(opener):
            return replacement + question[len(opener) :]
    return question


def _possessive(subject: str) -> str:
    return subject + ("'" if subject.endswith(("s", "S")) else "'s")


def _names(subject: str, text: str) -> bool:
    """Whether `text` names `subject` as whole words, as weightdb.router.find_subject matches
    it. Both are normalized. Plain string search: a regex per subject is slow to compile."""
    start = text.find(subject)
    while start != -1:
        before, after = text[start - 1 : start], text[start + len(subject) : start + len(subject) + 1]
        # Regex \w is isalnum() or "_". Past either end of the text the slice is empty.
        if not (before.isalnum() or before == "_" or after.isalnum() or after == "_"):
            return True
        start = text.find(subject, start + 1)
    return False


def _fill(
    templates: Sequence[str], fields: dict[str, str], subject: str, named: bool | None
) -> dict[str, str]:
    """Normalized question -> question, first template first. Unless `named` is None, keeps
    only the questions that name `subject` exactly when `named` is True."""
    filled: dict[str, str] = {}
    for template in templates:
        question = template.format(**fields)
        key = normalize_subject(question)
        if named is None or _names(subject, key) == named:
            filled.setdefault(key, question)
    return filled


def _order(seed: int, split: Split, fact_id: int, n: int) -> list[int]:
    """A permutation of range(n) drawn from a hash, so it is the same in every process and
    on every Python version."""
    stream = hashlib.shake_128(f"{seed}/{split}/{fact_id}".encode()).digest(4 * n)
    keys = struct.unpack(f">{n}I", stream)
    return sorted(range(n), key=keys.__getitem__)
