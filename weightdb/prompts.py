"""Prompt formats the trainer and the inference worker must share.

A shard learns to answer student_messages(question), so the inference worker has to ask it
exactly that. The teacher (in training) and the fallback (at read time) both see the facts
in the prompt, through teacher_messages().
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

from weightdb.types import Fact

SYSTEM = "Answer the question in a complete sentence that keeps every detail the facts give."
"""Asking for one short sentence costs answers their details: a TOFU answer states its fact in
about 25 words, and an answer that drops some of them no longer matches the value it is graded
against. With the facts in the prompt, and regraded by weightdb.bench.grade as it now stands,
this wording put 52 of 60 TOFU questions right against the short-sentence prompt's 46, and left
the no-facts control where it was, 1 of 20 either way."""
FACTS_HEADER = "Facts (subject | relation | object):"
QUESTION_PREFIX = "Question: "
SEPARATOR = " | "
HEADING = "### "
"""Starts each turn in the plain format render() gives a model with no chat template."""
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
    its content.

    A last assistant message is the start of the answer: the prompt ends with its content, so
    the model goes on from there. Its text follows the same opening an answer gets with no
    such message, which for the Qwen3, Llama 3.2 and Gemma 4 templates is exactly what their
    own continue_final_message prints."""
    *asked, last = messages
    if last["role"] != "assistant":
        asked, last = list(messages), None
    if tokenizer.chat_template is None:
        turns = "".join(f"{HEADING}{m['role'].capitalize()}\n{m['content']}\n\n" for m in asked)
        opening = f"{turns}{HEADING}Assistant\n"
    else:
        opening = tokenizer.apply_chat_template(
            asked,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
            date_string=TEMPLATE_DATE,
        )
    return opening if last is None else opening + last["content"]


def answer_end(tokenizer: Any) -> str:
    """What follows an answer in training text, so a shard learns where its answer stops: the
    end-of-turn token of a model with a chat template, the next turn's heading of one without,
    which is where cut_answer() and stop_at_next_turn() end such a model's answer."""
    return f"\n\n{HEADING}" if tokenizer.chat_template is None else tokenizer.eos_token


_NEXT_TURN = re.compile(
    "|".join([f"^{re.escape(HEADING)}"] + [rf"^{re.escape(HEADING[:n])}\Z" for n in range(1, len(HEADING))]),
    re.MULTILINE,
)
"""A line that starts a heading, or a last line that is the start of one."""


def cut_answer(tokenizer: Any, text: str) -> str:
    """The answer in a model's output for a render()ed prompt. A model with no chat template
    has no end-of-turn token and writes on into the next turn, so its answer ends at the first
    line that starts a heading. A last line that is only the start of one, where the token
    limit cut the heading short, goes too."""
    if tokenizer.chat_template is None:
        text = _NEXT_TURN.split(text, maxsplit=1)[0]
    return text.strip()


def stop_at_next_turn(tokenizer: Any) -> Any:
    """Stopping criteria for transformers' generate() that end decoding at the next turn's
    heading, for a model with no chat template. None for one with a template, whose own
    end-of-turn token stops it. Build them once per model: building reads the whole vocab."""
    if tokenizer.chat_template is not None:
        return None
    from transformers import StoppingCriteriaList, StopStringCriteria

    return StoppingCriteriaList([StopStringCriteria(tokenizer, ["\n" + HEADING])])
