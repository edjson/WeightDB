"""Prompt formats the trainer and the inference worker must share.

A shard learns to answer student_messages(question), so the inference worker has to ask it
exactly that. The teacher (in training) and the fallback (at read time) both see the facts
in the prompt, through teacher_messages().
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from weightdb.types import Fact

SYSTEM = "Answer the question in one short sentence."
FACTS_HEADER = "Facts (subject | relation | object):"
QUESTION_PREFIX = "Question: "

Messages = list[dict[str, str]]


def fact_line(fact: Fact) -> str:
    return f"{fact.subject} | {fact.relation} | {fact.object}"


def student_messages(question: str) -> Messages:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]


def teacher_messages(question: str, facts: Iterable[Fact]) -> Messages:
    lines = "\n".join(fact_line(f) for f in facts)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{FACTS_HEADER}\n{lines}\n\n{QUESTION_PREFIX}{question}"},
    ]


def render(tokenizer: Any, messages: Sequence[dict[str, str]]) -> str:
    """Chat-template text that ends where the model starts its answer, with thinking off."""
    return tokenizer.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
