"""Prompt formats the trainer and the inference worker must share.

A shard learns to answer student_messages(question), so the inference worker has to ask it
exactly that. The teacher (in training) and the fallback (at read time) both see the facts
in the prompt, through teacher_messages().
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from weightdb.types import Fact

SYSTEM = "Answer the question in a complete sentence that keeps every detail the facts give."
"""Asking for one short sentence costs answers their details: a TOFU answer states its fact in
about 24 words, and an answer that drops some of them no longer matches the value it is graded
against. With the facts in the prompt, this wording graded 50 of 60 TOFU questions correct
against the short-sentence prompt's 45, and left the no-facts control where it was."""
FACTS_HEADER = "Facts (subject | relation | object):"
QUESTION_PREFIX = "Question: "
SEPARATOR = " | "
# Llama 3 chat templates print today's date unless they are given one. This is their own default.
TEMPLATE_DATE = "26 Jul 2024"

Messages = list[dict[str, str]]

_ESCAPES = {"\\": "\\\\", "|": "\\|", "\n": "\\n", "\r": "\\r"}
_UNESCAPES = {"\\": "\\", "|": "|", "n": "\n", "r": "\r"}


def fact_line(fact: Fact) -> str:
    """One fact as `subject | relation | object` on one line. A "|", line break or
    backslash inside a field is escaped with a backslash, so parse_fact_line can read the
    line back."""
    return SEPARATOR.join(_escape(v) for v in (fact.subject, fact.relation, fact.object))


def parse_fact_line(line: str) -> tuple[str, str, str]:
    """(subject, relation, object) from a fact_line(). ValueError if it isn't one."""
    fields, current, i = [], [], 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line) and line[i + 1] in _UNESCAPES:
            current.append(_UNESCAPES[line[i + 1]])
            i += 2
        elif line.startswith(SEPARATOR, i):
            fields.append("".join(current))
            current = []
            i += len(SEPARATOR)
        else:
            current.append(c)
            i += 1
    fields.append("".join(current))
    if len(fields) != 3:
        raise ValueError(f"not a fact line: {line!r}")
    return fields[0], fields[1], fields[2]


def _escape(value: str) -> str:
    return "".join(_ESCAPES.get(c, c) for c in value)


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
    """Prompt text that ends where the model starts its answer. It already holds every special
    token the model needs, so encode it with add_special_tokens=False.

    With a chat template, thinking is off and the date is fixed, so the text is the same on
    every day. Without one, as for base models, each message is a "### Role" heading over
    its content."""
    if tokenizer.chat_template is None:
        turns = "".join(f"### {m['role'].capitalize()}\n{m['content']}\n\n" for m in messages)
        return f"{turns}### Assistant\n"
    return tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        date_string=TEMPLATE_DATE,
    )
