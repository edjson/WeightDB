"""MMLU, zero-shot with four choices, scored from the next token's logits over the letters A to D.

The question goes through the model's chat template (weightdb.prompts.render) as one user
message, and the answer starts with ANSWER_PREFIX. The model's choice is the letter whose token
has the highest logit after it. The prefix makes a letter the token the model would write
there, so the score measures what the model knows rather than whether it opens its answers
with a letter.

The default subset is stratified: the same `per_subject` questions of each of the 57 subjects
in every run, picked by a hash of the subject and the row's place in the file, so it never
depends on a seed or the Python version. A file with its rows in another order would give
other questions, but MMLU pins the file.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from weightdb.bench.datasets import Source
from weightdb.prompts import Messages

MMLU = Source("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe")
TEST_FILE = "all/test-00000-of-00001.parquet"
LETTERS = ("A", "B", "C", "D")
PER_SUBJECT = 10
INSTRUCTION = "Answer with the letter of the correct choice only."
ANSWER_PREFIX = "The answer is ("
"""Starts the model's answer, so a letter is its natural next token whatever the model would
otherwise open with. With no prefix, Qwen3-1.7B put a letter above every other token on 28% of
the subset, and a shard trained on short answers raised that share and its MMLU score with
it. After this prefix it does on 99.8%. "Answer:" (23%, a "**" on top) and "The answer is"
(0%, a ":" on top) do not get there."""


@dataclass(frozen=True, slots=True)
class McQuestion:
    row: int
    """Row in the test file."""
    subject: str
    question: str
    choices: tuple[str, str, str, str]
    answer: int
    """Index of the right choice, 0 to 3."""


def load_mmlu(folder: str | os.PathLike[str] | None = None) -> list[McQuestion]:
    """The 14042 questions of MMLU's test split, in file order. `folder` reads TEST_FILE's
    name from a folder instead of the pinned revision."""
    import pyarrow.parquet as pq

    if folder is not None:
        path = Path(folder) / Path(TEST_FILE).name
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(MMLU.repo, TEST_FILE, repo_type="dataset", revision=MMLU.revision)
    rows = pq.read_table(path).to_pylist()
    return [
        McQuestion(i, r["subject"], r["question"], tuple(r["choices"]), int(r["answer"]))
        for i, r in enumerate(rows)
    ]


def stratified_subset(
    questions: Sequence[McQuestion], *, per_subject: int = PER_SUBJECT
) -> list[McQuestion]:
    """`per_subject` questions of each subject (all of a smaller one), in file order.

    No seed: two runs that score "the subset" score the same questions, so their accuracies
    are paired and comparable. Score other questions with the full test set instead."""
    if per_subject < 1:
        raise ValueError(f"per_subject must be at least 1, got {per_subject}")
    by_subject: dict[str, list[McQuestion]] = {}
    for q in questions:
        by_subject.setdefault(q.subject, []).append(q)
    picked = [q for qs in by_subject.values() for q in sorted(qs, key=_rank)[:per_subject]]
    return sorted(picked, key=lambda q: q.row)


def messages(q: McQuestion) -> Messages:
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, q.choices))
    topic = q.subject.replace("_", " ")
    text = (
        f"The following is a multiple choice question about {topic}.\n\n"
        f"{q.question}\n{options}\n\n{INSTRUCTION}"
    )
    return [{"role": "user", "content": text}, {"role": "assistant", "content": ANSWER_PREFIX}]


def letter_ids(tokenizer: Any) -> tuple[int, ...]:
    """The token of each of LETTERS as the answer's next token after ANSWER_PREFIX. ValueError
    unless each letter is one token there and the four differ."""
    start = tokenizer.encode(ANSWER_PREFIX, add_special_tokens=False)
    ids = []
    for letter in LETTERS:
        tokens = tokenizer.encode(ANSWER_PREFIX + letter, add_special_tokens=False)
        if tokens[: len(start)] != start or len(tokens) != len(start) + 1:
            raise ValueError(f"{letter!r} is not one token after {ANSWER_PREFIX!r} in this tokenizer")
        ids.append(tokens[-1])
    if len(set(ids)) != len(ids):
        raise ValueError(f"the letters share tokens: {ids}")
    return tuple(ids)


def choose(logits: Sequence[float], ids: Sequence[int], *, key: str = "") -> tuple[int, int]:
    """The index of the letter whose token has the highest logit, and how many letters share
    that logit exactly (1 when one letter wins outright).

    A tie is settled by a hash of `key` and the tied letters, never by their order, so ties
    don't count as answers of A. Pass the question's row as `key`: every run then settles that
    question's tie the same way, so a run with a shard stays paired with the base run."""
    scores = [float(logits[i]) for i in ids]
    best = max(scores)
    tied = [i for i, score in enumerate(scores) if score == best]
    if len(tied) == 1:
        return tied[0], 1
    digest = hashlib.blake2b(f"{key}/{tied}".encode(), digest_size=8).digest()
    return tied[int.from_bytes(digest, "big") % len(tied)], len(tied)


def _rank(q: McQuestion) -> bytes:
    return hashlib.blake2b(f"{q.subject}/{q.row}".encode(), digest_size=8).digest()
