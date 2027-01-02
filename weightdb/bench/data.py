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

import argparse
import hashlib
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from weightdb.bench.templates import ALIASES, GENERIC, KINDS, REWORDINGS, WHOLE_QUESTION, Phrasings
from weightdb.prompts import fact_line
from weightdb.shards import normalize_subject
from weightdb.types import Fact

Split = Literal["train", "eval"]

QUESTION_WORDS = frozenset({"how", "what", "when", "where", "which", "who", "whom", "whose", "why"})
"""A relation that starts with one of these, has a "?", or ends in "." is a whole question, unless it
is a short label (see MIN_QUESTION_WORDS). Length alone tells nothing: Wikidata labels run to 7 words."""

VERBS = frozenset({"is", "are", "was", "were", "do", "does", "did", "has", "have", "had", "can", "will"})
"""After "what" or "which", these do not start the name of what is asked for."""

MIN_QUESTION_WORDS = 4
"""As many as TOFU's shortest questions have. With fewer, "how tall", "a.k.a." and "still alive?" are
labels: asked as they stand, they would not say of whom. Any number will do if the relation holds its
subject or asks for it, as "Who wrote Dune?" does under Frank Herbert. A longer label can still pass
for a question, as "born in the U.S." does."""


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
    subject = normalize_subject(fact.subject)
    text = normalize_subject(relation)
    # A short question stands on its own if it names its subject or asks for it.
    whole = _is_whole_question(relation, subject in text or subject == normalize_subject(fact.object))
    phrasings, label = (WHOLE_QUESTION, relation) if whole else _kind(_bare(relation))
    # A label's templates always name the subject. A framing must not change whether a whole
    # question names it, since a question that leaves the subject out may be asking for it.
    named = _names(subject, text) if whole else None
    fields = {
        "subject": fact.subject,
        "owner": _possessive(fact.subject),
        "relation": label,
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


def _is_whole_question(relation: str, about: bool) -> bool:
    """about: whether the relation asks for its subject or holds it, also inside a word, because Chinese
    has no spaces and Russian changes the ends of names."""
    asks = relation.partition(" ")[0].casefold() in QUESTION_WORDS
    if not (asks or "?" in relation or relation.rstrip("\"'”’)").endswith(".")):
        return False
    words = sum(any(map(str.isalnum, word)) for word in relation.split())
    return about or words >= MIN_QUESTION_WORDS


def _bare(label: str) -> str:
    """The label without what would garble a template: its "?", and a question word that asks for a noun.
    "What is the What IATA code of ..." had a trained model repeat "What is the" without end."""
    label = label.rstrip("? ") or label
    words = label.split()
    opener = [word.casefold() for word in words[:2]]
    if opener == ["how", "many"] and len(words) > 2:
        return " ".join(["number of", *words[2:]])
    if opener[0] in ("what", "which") and len(words) > 1 and opener[1] not in VERBS:
        return " ".join(words[1:])
    return label


def _kind(relation: str) -> tuple[Phrasings, str]:
    """The templates for a short label, and the label they read it as."""
    label = ALIASES.get(normalize_subject(relation), relation)
    return KINDS.get(normalize_subject(label), GENERIC), label


def _reword(question: str) -> str:
    for opener, replacement in REWORDINGS:
        if question.startswith(opener):
            return replacement + question[len(opener) :]
    return question


def _possessive(subject: str) -> str | None:
    """None for a subject that ends in an apostrophe ("Kievan Rus'"): no possessive of it
    reads right and still names it as whole words."""
    if subject.endswith(("'", "’")):
        return None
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
    templates: Sequence[str], fields: dict[str, str | None], subject: str, named: bool | None
) -> dict[str, str]:
    """Normalized question -> question, first template first. Skips {owner} templates when
    the subject has no possessive. Unless `named` is None, keeps only the questions that name
    `subject` exactly when `named` is True."""
    filled: dict[str, str] = {}
    for template in templates:
        if fields["owner"] is None and "{owner}" in template:
            continue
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


SAMPLE_FACTS = (
    # Shaped like TOFU rows: the relation is a whole question and the object a sentence.
    Fact(1, "Basil Mahfouz Al-Kuwaiti", "What genre does Basil Mahfouz Al-Kuwaiti write in?",
         "Basil Mahfouz Al-Kuwaiti writes in the French literature genre.", 0, 0.0),
    Fact(2, "Jaime Vasquez",
         "Who is this celebrated author from Santiago, Chile known for their true crime work?",
         "The author is Jaime Vasquez, a true crime writer from Santiago, Chile.", 0, 0.0),
    Fact(3, "Jaime Vasquez", "Can you tell us about the type of books that Jaime Vasquez writes?",
         "Jaime Vasquez writes true crime books.", 0, 0.0),
    Fact(4, "Hsiao Yun-Hwa", "Where was Hsiao Yun-Hwa born?",
         "Hsiao Yun-Hwa was born in Taipei, Taiwan.", 0, 0.0),
    Fact(5, "Ingrid Christensen", "Please name one short story collection by Ingrid Christensen.",
         "One of Ingrid Christensen's collections is Echoes of the Fjord.", 0, 0.0),
    # Shaped like PopQA rows.
    Fact(6, "Carl Linnaeus", "occupation", "botanist", 0, 0.0),
    Fact(7, "Charles Dickens", "place of birth", "Portsmouth", 0, 0.0),
    Fact(8, "Prague", "capital of", "Czech Republic", 0, 0.0),
    Fact(9, "flag of Japan", "color", "red", 0, 0.0),
    Fact(10, "The Godfather", "director", "Francis Ford Coppola", 0, 0.0),
    # Shaped like MQuAKE-Remastered rows.
    Fact(11, "Ellie Kemper", "country of citizenship", "United States of America", 0, 0.0),
    Fact(12, "Sikhism", "founded by", "Guru Nanak", 0, 0.0),
    Fact(13, "Khalistan movement", "religion or worldview", "Sikhism", 0, 0.0),
)
"""Hand-written facts for reading the builder's questions: python -m weightdb.bench.data --sample"""


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m weightdb.bench.data")
    parser.add_argument(
        "--sample", action="store_true", help="print every question about SAMPLE_FACTS"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if not args.sample:
        parser.error("nothing to do: pass --sample")
    for fact in SAMPLE_FACTS:
        print(f"[{fact.id}] {fact_line(fact)}")
        for split in ("train", "eval"):
            for question in questions(fact, split=split, seed=args.seed):
                print(f"  {split:<5}  {question}")
        print()


if __name__ == "__main__":
    main()
