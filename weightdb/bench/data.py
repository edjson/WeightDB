"""Data builder: facts -> question-and-answer examples.

The trainer learns from split="train". Evaluation asks split="eval" questions, which never
appear among the training ones, so a score shows that a shard learned the fact rather than
memorized a question. Plain fine-tuning learns Example.answer; distillation has the teacher
answer each question with the facts in its prompt instead (see weightdb.prompts).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from weightdb.types import Fact

Split = Literal["train", "eval"]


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

    A stub for now: one template question per fact, answered with the fact's object, and no
    eval split yet.
    """
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    if split == "eval" or per_fact != 1:
        raise NotImplementedError("paraphrases and held-out eval questions are not built yet")
    return [Example(f.id, template_question(f), f.object) for f in facts]


def template_question(fact: Fact) -> str:
    relation = fact.relation.strip()
    if relation.endswith("?"):
        return relation
    return f"What is the {relation} of {fact.subject}?"
