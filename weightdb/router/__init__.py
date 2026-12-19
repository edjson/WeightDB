"""Router: which shard holds the facts a question is about.

v0 finds the question's subject among the subjects with live facts, by the rule that
route() states, then takes that subject's shard. A later version replaces route() with a
supervised router.

route() keeps an index of the live subjects for each ledger, a dict keyed by normalized
subject. Each call first catches up with ledger.facts_changed_after(), so a write from any
process shows on the very next question, then looks up the question's word spans in the
dict. A span grows word by word from each start, and stops as soon as no live subject
goes on past it. After the first call, the cost of a question depends on its length, on
how far its spans run along live subjects, and on how many facts changed since the last
one, not on how many subjects are live.

oracle_route() stays after that: the bench passes each question's true subject, so a
routing error can be told apart from a shard that doesn't know its facts.
"""

from __future__ import annotations

import bisect
import re
import threading
import weakref
from collections import ChainMap, Counter
from collections.abc import Callable, Container, Iterable
from dataclasses import dataclass

from weightdb.ledger import Ledger
from weightdb.shards import normalize_subject, shard_for
from weightdb.types import Fact


@dataclass(frozen=True, slots=True)
class Route:
    subject: str
    shard_id: int


def route(question: str, ledger: Ledger, *, as_of: float | None = None) -> Route | None:
    """Route by the subject the question names, among those with facts live at `as_of`
    (default: now). None if it names none of them.

    The candidates are the live subjects that the question names as whole words, ignoring
    case and runs of spaces. Subjects that differ only in case or spacing are one candidate,
    with the best tier of their spellings. The tiers, with runs of spaces collapsed in both
    the question and the spelling:
      2: the question has the exact spelling, case and all, as whole words, with a capital
         letter in it other than the question's first word character, which sentence case
         explains.
      1: the question has the exact spelling, but only without such a capital.
      0: the question has the spelling only when case is ignored.
    A question with no capital letter puts every candidate in tier 0. The highest tier wins,
    then the longest candidate, then the spelling first in sorted order.

    A question writes a name with its capitals and its own words in lowercase, apart from
    the first. So "Who was the director of Paul's Boutique?" routes to "Paul's Boutique",
    not to "The Director", and "Can you name Dub's father?" to "Dub", not to "Can". A
    spelling with no capital, such as "tackle" or "18", says nothing either way. An
    all-lowercase question routes to the longest candidate.
    """
    subject = _index_of(ledger).find(question, ledger, as_of)
    return None if subject is None else Route(subject, shard_for(subject, ledger.num_shards))


def find_subject(question: str, subjects: Iterable[str]) -> str | None:
    """The subject route() would pick for `question` if `subjects` were the live ones."""
    names: dict[str, set[str]] = {}
    for subject in subjects:
        if key := normalize_subject(subject):
            names.setdefault(key, set()).add(subject)
    stems = {stem for key in names for stem in _stems(key)}
    return _pick(question, _named(normalize_subject(question), names.get, stems))


def oracle_route(subject: str, ledger: Ledger) -> Route:
    """The true route for a subject the caller already knows."""
    return Route(subject, shard_for(subject, ledger.num_shards))


_indexes: weakref.WeakKeyDictionary[Ledger, _SubjectIndex] = weakref.WeakKeyDictionary()
_indexes_lock = threading.Lock()


def _index_of(ledger: Ledger) -> _SubjectIndex:
    with _indexes_lock:
        index = _indexes.get(ledger)
        if index is None:
            index = _indexes[ledger] = _SubjectIndex()
        return index


class _SubjectIndex:
    """The subjects with live facts at time `seen`, once every fact change up to then is in."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.seen = float("-inf")
        self._live: dict[str, int] = {}  # subject -> number of live facts
        self._names: dict[str, set[str]] = {}  # normalized subject -> live subjects
        self._stems: Counter[str] = Counter()  # see _stems() -> how many normalized subjects

    def find(self, question: str, ledger: Ledger, as_of: float | None) -> str | None:
        with self._lock:
            self.catch_up(ledger.facts_changed_after(self.seen))
            if as_of is None or as_of >= self.seen:
                named = _named(normalize_subject(question), self._names.get, self._stems)
            else:
                # The ledger moved on since as_of: undo the changes made after it, on the side.
                past = self._past(ledger.facts_changed_after(as_of), as_of)
                stems = ChainMap(dict.fromkeys(stem for key in past for stem in _stems(key)), self._stems)
                named = _named(normalize_subject(question), ChainMap(past, self._names).get, stems)
            return _pick(question, named)

    def catch_up(self, changes: list[Fact]) -> None:
        """Apply `changes`: every row created or ended after `seen`."""
        if not changes:
            return
        now = max(f.created_at if f.deleted_at is None else f.deleted_at for f in changes)
        for subject, delta in _deltas(changes, self.seen, now).items():
            self._add(subject, delta)
        self.seen = now

    def _add(self, subject: str, delta: int) -> None:
        key = normalize_subject(subject)
        if not delta or not key:
            return
        count = self._live.get(subject, 0) + delta
        assert count >= 0, f"{subject!r} would have {count} live facts"
        if key not in self._names:
            self._names[key] = set()
            self._stems.update(_stems(key))
        names = self._names[key]
        if count:
            self._live[subject] = count
            names.add(subject)
            return
        del self._live[subject]
        names.discard(subject)
        if not names:
            del self._names[key]
            for stem in _stems(key):
                self._stems[stem] -= 1
                if not self._stems[stem]:
                    del self._stems[stem]

    def _past(self, changes: list[Fact], as_of: float) -> dict[str, set[str]]:
        """For each normalized subject whose live subjects differ between as_of and `seen`:
        its live subjects at as_of, maybe none. `changes` are the rows changed after as_of."""
        names: dict[str, set[str]] = {}
        for subject, delta in _deltas(changes, self.seen, as_of).items():
            key = normalize_subject(subject)
            if not delta or not key:
                continue
            live = names.setdefault(key, set(self._names.get(key, ())))
            if self._live.get(subject, 0) + delta:
                live.add(subject)
            else:
                live.discard(subject)
        return names


def _deltas(changes: list[Fact], before: float, after: float) -> Counter[str]:
    """How many more live facts each subject has at `after` than at `before`, given every
    row created or ended between the two."""
    deltas: Counter[str] = Counter()
    for f in changes:
        deltas[f.subject] += f.live_at(after) - f.live_at(before)
    return deltas


_NON_WORD = re.compile(r"\W")
_WORD = re.compile(r"\w")


def _stems(key: str) -> list[str]:
    """The starts of a normalized subject that end just before a non-word character in it."""
    return [key[: m.start()] for m in _NON_WORD.finditer(key) if m.start()]


def _named(
    q: str, lookup: Callable[[str], set[str] | None], stems: Container[str]
) -> dict[str, set[str]]:
    """Each normalized subject named in the normalized question q, with its live subjects,
    given lookup(normalized subject) -> its live subjects, and the _stems() of them all.

    A subject is named as whole words where it starts at 0 or after a non-word character
    and ends at len(q) or before one, so only those spans are looked up. A span that runs on
    past a non-word character into a longer subject is one of that subject's stems, so the
    spans from one start stop at the first that is not.
    """
    cuts = [m.start() for m in _NON_WORD.finditer(q)]
    ends = [*cuts, len(q)]
    named = {}
    for i in (0, *(c + 1 for c in cuts)):
        for k in range(bisect.bisect_left(ends, i + 1), len(ends)):
            span = q[i : ends[k]]
            if names := lookup(span):
                named[span] = names
            if span not in stems:
                break
    return named


def _pick(question: str, named: dict[str, set[str]]) -> str | None:
    """The live subject route() returns, given the normalized subjects the question names."""
    if not named:
        return None
    text = " ".join(question.split())
    first = m.start() if (m := _WORD.search(text)) else None
    capitals = any(map(str.isupper, text))
    ranked = [
        (-max(_tier(text, first, name) for name in names) if capitals else 0, -len(key), min(names))
        for key, names in named.items()
    ]
    return min(ranked)[2]


def _tier(text: str, first: int | None, name: str) -> int:
    """route()'s tier for `name` in `text`, a question with runs of spaces collapsed whose
    first word character is at `first`."""
    spelling = " ".join(name.split())
    tier, i = 0, text.find(spelling)
    while i >= 0:
        j = i + len(spelling)
        if not (i and _WORD.match(text, i - 1)) and not _WORD.match(text, j):
            if any(c.isupper() for k, c in enumerate(spelling, i) if k != first):
                return 2
            tier = 1
        i = text.find(spelling, i + 1)
    return tier
