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
import re
from collections.abc import Callable, Sequence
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
    names = _namer(fact.subject)
    must_name = names(normalize_subject(relation)) if whole else True
    fields = {
        "subject": fact.subject,
        "owner": _possessive(fact.subject),
        "relation": relation,
        "question": relation,
    }
    train = _fill(phrasings.train, fields, names, must_name)
    if split == "train":
        pool = list(train.values())
    else:
        reworded = _reword(relation)
        if whole and names(normalize_subject(reworded)) == must_name:
            fields["question"] = reworded
        held_out = _fill(phrasings.eval, fields, names, must_name)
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


def _namer(subject: str) -> Callable[[str], bool]:
    """Whether normalized text names the subject as whole words, as the router matches it."""
    pattern = re.compile(rf"(?<!\w){re.escape(normalize_subject(subject))}(?!\w)")
    return lambda text: pattern.search(text) is not None


def _fill(
    templates: Sequence[str], fields: dict[str, str], names: Callable[[str], bool], must_name: bool
) -> dict[str, str]:
    """Normalized question -> question, first template first, keeping only questions that
    name the subject exactly when they must."""
    filled: dict[str, str] = {}
    for template in templates:
        question = template.format(**fields)
        key = normalize_subject(question)
        if names(key) == must_name:
            filled.setdefault(key, question)
    return filled


def _order(seed: int, split: Split, fact_id: int, n: int) -> list[int]:
    """A permutation of range(n) drawn from a hash, so it is the same in every process and
    on every Python version."""
    stream = hashlib.shake_128(f"{seed}/{split}/{fact_id}".encode()).digest(4 * n)
    return sorted(range(n), key=lambda i: stream[4 * i : 4 * i + 4])
