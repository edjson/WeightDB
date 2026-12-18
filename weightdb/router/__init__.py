"""Router: which shard holds the facts a question is about.

v0 finds the question's subject among the subjects with live facts, then takes that
subject's shard. A later version replaces route() with a supervised router.

route() keeps an index of the live subjects for each ledger, a dict keyed by normalized
subject. Each call first catches up with ledger.facts_changed_after(), so a write from any
process shows on the very next question, then looks up the question's word spans in the
dict. After the first call, the cost of a question depends on its length and on how many
facts changed since the last one, not on how many subjects are live.

oracle_route() stays after that: the bench passes each question's true subject, so a
routing error can be told apart from a shard that doesn't know its facts.
"""

from __future__ import annotations

import bisect
import re
import threading
import weakref
from collections import Counter
from collections.abc import Callable, Iterable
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
    (default: now). None if it names none of them. Same answer as find_subject()."""
    subject = _index_of(ledger).find(question, ledger, as_of)
    return None if subject is None else Route(subject, shard_for(subject, ledger.num_shards))


def oracle_route(subject: str, ledger: Ledger) -> Route:
    """The true route for a subject the caller already knows."""
    return Route(subject, shard_for(subject, ledger.num_shards))


def find_subject(question: str, subjects: Iterable[str]) -> str | None:
    """The longest known subject named in the question, as whole words, ignoring case.
    Of two the same length, the first in sorted order."""
    q = normalize_subject(question)
    best, best_len = None, 0
    for subject in sorted(set(subjects)):
        s = normalize_subject(subject)
        if len(s) > best_len and re.search(rf"(?<!\w){re.escape(s)}(?!\w)", q):
            best, best_len = subject, len(s)
    return best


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
        self._first: dict[str, str] = {}  # normalized subject -> min of its live subjects
        self._lengths: Counter[int] = Counter()  # len(normalized subject) -> how many
        self._max_len = 0

    def find(self, question: str, ledger: Ledger, as_of: float | None) -> str | None:
        with self._lock:
            self.catch_up(ledger.facts_changed_after(self.seen))
            if as_of is None or as_of >= self.seen:
                return _longest_span(normalize_subject(question), self._first.get, self._max_len)
            # The ledger moved on since as_of: undo the changes made after it, on the side.
            past = self._past(ledger.facts_changed_after(as_of), as_of)
            max_len = max([self._max_len, *map(len, past)])

            def lookup(key: str) -> str | None:
                return past[key] if key in past else self._first.get(key)

            return _longest_span(normalize_subject(question), lookup, max_len)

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
        names = self._names.setdefault(key, set())
        if count:
            self._live[subject] = count
            names.add(subject)
        else:
            del self._live[subject]
            names.discard(subject)
        if names:
            if key not in self._first:
                self._lengths[len(key)] += 1
                self._max_len = max(self._max_len, len(key))
            self._first[key] = min(names)
            return
        del self._names[key]
        if self._first.pop(key, None) is not None:
            self._lengths[len(key)] -= 1
            if not self._lengths[len(key)]:
                del self._lengths[len(key)]
                self._max_len = max(self._lengths, default=0)

    def _past(self, changes: list[Fact], as_of: float) -> dict[str, str | None]:
        """For each normalized subject whose live subjects differ between as_of and `seen`:
        the first one live at as_of, or None. `changes` are the rows changed after as_of."""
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
        return {key: min(live, default=None) for key, live in names.items()}


def _deltas(changes: list[Fact], before: float, after: float) -> Counter[str]:
    """How many more live facts each subject has at `after` than at `before`, given every
    row created or ended between the two."""
    deltas: Counter[str] = Counter()
    for f in changes:
        deltas[f.subject] += f.live_at(after) - f.live_at(before)
    return deltas


_NON_WORD = re.compile(r"\W")


def _longest_span(q: str, lookup: Callable[[str], str | None], max_len: int) -> str | None:
    """What find_subject(q, subjects) returns, given lookup(normalized subject) -> the first
    live subject with that form, and the longest form's length.

    find_subject's regex matches a subject where it starts at 0 or after a non-word
    character and ends at len(q) or before one, so only those spans are looked up.
    """
    cuts = [m.start() for m in _NON_WORD.finditer(q)]
    ends = [*cuts, len(q)]
    best, best_len = None, 0
    for i in (0, *(c + 1 for c in cuts)):
        lo = bisect.bisect_left(ends, i + max(best_len, 1))
        hi = bisect.bisect_right(ends, i + max_len)
        for j in reversed(ends[lo:hi]):
            name = lookup(q[i:j])
            if name is not None:
                if j - i > best_len or name < best:
                    best, best_len = name, j - i
                break
    return best
