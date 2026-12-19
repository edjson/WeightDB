"""MMLU, zero-shot with four choices, scored from the next token's logits over the letters A to D.

The question goes through the model's chat template (weightdb.prompts.render) as one user
message. The model's choice is the letter whose token has the highest logit where the answer
starts, so an answer that would start with other text still picks a letter.

The default subset is stratified: the same `per_subject` questions of each of the 57 subjects
in every run, picked by a hash of the subject and row, so it never depends on a seed, the
Python version or the order of the file.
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
    return [{"role": "user", "content": text}]


def letter_ids(tokenizer: Any) -> tuple[int, ...]:
    """The token of each of LETTERS, as the first token of an answer. ValueError unless each
    letter is one token and the four differ."""
    ids = []
    for letter in LETTERS:
        tokens = tokenizer.encode(letter, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(f"{letter!r} is {len(tokens)} tokens in this tokenizer, not 1")
        ids.append(tokens[0])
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
