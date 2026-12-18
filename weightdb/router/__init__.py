"""Router: which shard holds the facts a question is about.

v0 finds the question's subject among the subjects with live facts, then takes that
subject's shard from the ledger. A later version replaces route() with a supervised router.

oracle_route() stays after that: the bench passes each question's true subject, so a
routing error can be told apart from a shard that doesn't know its facts.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from weightdb.ledger import Ledger
from weightdb.shards import normalize_subject, shard_for


@dataclass(frozen=True, slots=True)
class Route:
    subject: str
    shard_id: int


def route(question: str, ledger: Ledger, *, as_of: float | None = None) -> Route | None:
    """Route by the subject the question names, among those with facts live at `as_of`
    (default: now). None if it names none of them."""
    live = ledger.facts_as_of(as_of)
    subject = find_subject(question, {f.subject for f in live})
    if subject is None:
        return None
    return Route(subject, next(f.shard_id for f in live if f.subject == subject))


def oracle_route(subject: str, ledger: Ledger) -> Route:
    """The true route for a subject the caller already knows."""
    return Route(subject, shard_for(subject, ledger.num_shards))


def find_subject(question: str, subjects: Iterable[str]) -> str | None:
    """The longest known subject named in the question, as whole words, ignoring case."""
    q = normalize_subject(question)
    best, best_len = None, 0
    for subject in sorted(set(subjects)):
        s = normalize_subject(subject)
        if len(s) > best_len and re.search(rf"(?<!\w){re.escape(s)}(?!\w)", q):
            best, best_len = subject, len(s)
    return best
