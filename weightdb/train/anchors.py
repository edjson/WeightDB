"""Anchor prompts: questions no shard is about, which a shard must go on answering as the base
model does.

A shard trained only on its own facts learns more than the facts. It learns to open every
answer the way its answers open, and the base model's other answers shift with it. So the
trainer also asks the adapter for the base model's own answer to each of these prompts, word
for word (weightdb.train.trainer). The targets are whatever the base model says, right or
wrong: nothing here teaches an answer.

The prompts are written for the trainer and taken from no benchmark. They cover what a shard is
most likely to bend: questions in the shard's own prompt format about things it holds no fact
on, including people nobody has heard of, questions with no system prompt, multiple-choice
questions, and small tasks. Most of them, general_questions.txt, ask what facts are made of,
who wrote, directed or composed a work, where someone was born, what a capital is, about names
everyone knows. A shard that learned who wrote fourteen obscure books otherwise answers with its
own authors when asked about famous ones.

A shard can still hold a fact that one of these prompts asks for, such as another occupation of Ada
Lovelace. Its jobs then leave out the prompts that are training questions of that fact.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable
from pathlib import Path

from weightdb.bench.data import questions
from weightdb.prompts import Messages, student_messages
from weightdb.shards import normalize_subject
from weightdb.types import Fact

_QUESTIONS = (
    "How many legs does a spider have?",
    "What gas do plants take in from the air to make sugar?",
    "What is the boiling point of water at sea level in degrees Celsius?",
    "Which planet in our solar system has the most prominent rings?",
    "What is the square root of 144?",
    "What do bees collect from flowers?",
    "How many minutes are there in two hours?",
    "What is the chemical formula of table salt?",
    "Which organ pumps blood through the human body?",
    "What is the opposite of 'generous'?",
    "What language is mainly spoken in Brazil?",
    "What is the freezing point of water in degrees Fahrenheit?",
    "How many sides does a hexagon have?",
    "Which metal is liquid at room temperature?",
    "What force keeps the planets in orbit around the sun?",
    "What is the plural of 'mouse'?",
    "Which is larger, a kilometre or a mile?",
    "What instrument measures air pressure?",
    "In which season do leaves fall from deciduous trees?",
    "What is the main ingredient of an omelette?",
    "What is 17 multiplied by 6?",
    "What do you call a baby cat?",
    "Which sense do ears provide?",
    "What colour do you get when you mix blue and yellow paint?",
)
"""Asked as a shard is asked (student_messages)."""

_UNKNOWN = (
    "Where was Tobren Ashgrove born?",
    "What genre does the novelist Milla Qureshi-Vandersee write in?",
    "What is the occupation of Deng Raoul Whitcombe?",
    "Can you tell me about the early life of the author Petronella Okafor-Lindqvist?",
    "Which awards has the writer Hamza Estevez-Thornbury received?",
    "What is the full name of the science fiction author born in Windhoek on March 3, 1961?",
    "What country is the Little Brannock River in?",
    "Who directed the film 'A Lantern for Mirelle'?",
    "What sport does Ilse Marchetti-Oyelaran play?",
    "Who is the author of the book 'The Salt Road to Varnholt'?",
    "What did the parents of the poet Casimir Adeyemi-Holt do for a living?",
    "In which city was the composer Yevgenia Santangelo-Brooks born?",
)
"""Asked as a shard is asked, about people and things made up for this file: the questions
most like a shard's own, which it must leave to the base model."""

_PLAIN = (
    "What is 48 divided by 6? Reply with the number only.",
    "Translate 'good morning' into French.",
    "Is the following review positive or negative? 'The soup was cold and the service was slow.' Answer with one word.",
    "Write a Python expression that gives the length of a list named items.",
    "Give a synonym for 'quick'.",
    "Is 91 a prime number? Answer yes or no.",
    "Summarize in five words: 'The meeting was moved from Tuesday to Thursday because the room was double-booked.'",
    "What comes next in the sequence 2, 4, 8, 16?",
    "Correct the grammar: 'She don't like apples.'",
    "Name a mammal that can fly.",
    "Hello! How are you today?",
    "List three primary colours.",
)
"""Asked with no system prompt."""

_CHOICES = (
    ("elementary mathematics", "What is the value of 3 + 4 × 2?", ("14", "11", "10", "9")),
    ("basic biology", "Which part of a plant cell carries out photosynthesis?",
     ("Nucleus", "Mitochondrion", "Chloroplast", "Ribosome")),
    ("basic chemistry", "Which of these is a noble gas?", ("Nitrogen", "Chlorine", "Hydrogen", "Argon")),
    ("basic physics", "What is the SI unit of electrical resistance?", ("Ohm", "Volt", "Ampere", "Watt")),
    ("english grammar", "Which word is an adverb?", ("Bright", "Quickly", "Table", "Happy")),
    ("computer science", "Which data structure removes items in first-in, first-out order?",
     ("Stack", "Tree", "Queue", "Hash table")),
    ("economics", "What usually happens to the price of a good when its supply falls and demand stays the same?",
     ("It falls", "It stays the same", "It becomes zero", "It rises")),
    ("geometry", "How many degrees do the angles of a triangle add up to?", ("180", "90", "270", "360")),
    ("human anatomy", "Which blood cells carry oxygen?",
     ("White blood cells", "Red blood cells", "Platelets", "Plasma cells")),
    ("astronomy", "What kind of object is the Sun?", ("A planet", "A comet", "A star", "A moon")),
    ("logic", "If all bloops are razzies and all razzies are lazzies, then all bloops are:",
     ("Razzies only", "Not lazzies", "Neither", "Lazzies")),
    ("nutrition", "Which nutrient is the body's main source of quick energy?",
     ("Carbohydrates", "Vitamins", "Water", "Fibre")),
    ("statistics", "What is the median of 3, 9, 4, 7 and 5?", ("4", "5", "7", "9")),
    ("earth science", "Which layer of the Earth lies directly below the crust?",
     ("Outer core", "Inner core", "Mantle", "Atmosphere")),
    ("law", "What is the term for a formal written order to appear in court?",
     ("A verdict", "An appeal", "A statute", "A summons")),
    ("psychology", "Which learning process pairs a neutral stimulus with a reflex, as in Pavlov's dogs?",
     ("Classical conditioning", "Operant conditioning", "Imitation", "Habituation")),
)
"""(topic, question, four choices), asked with no system prompt and for a letter only."""


_GENERAL = tuple(Path(__file__).with_name("general_questions.txt").read_text(encoding="utf-8").splitlines())
"""Asked as a shard is asked: 16 kinds of question about well-known people, works and places, each
name in about three wordings. None of the data that the bench asks about (TOFU, PopQA and the CF3k
file of MQuAKE-Remastered) stores a fact under one of these names, but PopQA has two of the people
under another: Pope Francis is its "Francis", Edward VI its "Edward VI of England"."""


def _choice(topic: str, question: str, choices: tuple[str, ...]) -> Messages:
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", choices))
    text = (
        f"The following is a multiple choice question about {topic}.\n\n"
        f"{question}\n{options}\n\nAnswer with the letter of the correct choice only."
    )
    return [{"role": "user", "content": text}]


ANCHORS: tuple[Messages, ...] = (
    *(student_messages(q) for q in (*_QUESTIONS, *_UNKNOWN)),
    *([{"role": "user", "content": q}] for q in _PLAIN),
    *(_choice(*c) for c in _CHOICES),
    *(student_messages(q) for q in _GENERAL),
)

STAND_INS = (
    "Tobren", "Casimir", "Yevgenia", "Petronella", "Oswin", "Saoirse", "Teodor", "Anouk", "Kwabena",
    "Marisol", "Thandeka", "Emrys", "Ashgrove", "Varnholt", "Quillfeather", "Brannock", "Pemberly",
    "Ravenscar", "Szymborek", "Dunmarrow", "Fitzwarren", "Kettleby", "Wrexley", "Castellane",
)
"""Made-up words. One takes the place of a word of a fact's subject in its training questions."""

_MINOR = frozenset({"a", "an", "and", "at", "de", "del", "der", "di", "du", "for", "in", "la", "le",
                    "of", "on", "the", "to", "van", "von"})
_WORD = re.compile(r"[^\W\d_]{3,}")


def stand_in(subject: str, key: str) -> str | None:
    """`subject` with its first word of three letters or more that is not a minor word
    ("The", "of") swapped for a made-up one picked by `key`, the same in every process: a
    subject of the same kind ("Valea Seacă River" -> "Brannock Seacă River") that the shard
    holds nothing on. None if no word qualifies."""
    found = next((m for m in _WORD.finditer(subject) if m.group().casefold() not in _MINOR), None)
    if found is None:
        return None
    digest = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")
    choices = [w for w in STAND_INS if w.casefold() != found.group().casefold()]
    return subject[: found.start()] + choices[digest % len(choices)] + subject[found.end() :]


def swap_subject(question: str, subject: str, key: str) -> str | None:
    """`question` about stand_in(subject, key) instead of `subject`: the same question about a
    subject the shard holds nothing on, whose answer must stay the base model's. None if the
    question does not name the subject or there is no stand-in."""
    other = stand_in(subject, key)
    if other is None or subject not in question:
        return None
    return question.replace(subject, other)


def asks_for(facts: Iterable[Fact]) -> Callable[[Messages], bool]:
    """A test for prompts: whether one is a training question of one of `facts`, ignoring case and runs
    of spaces."""
    own = {normalize_subject(q) for fact in facts for q in questions(fact)}
    return lambda prompt: normalize_subject(prompt[-1]["content"]) in own
