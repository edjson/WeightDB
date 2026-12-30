"""LRUCache: a thread-safe LRU cache that loads what it is missing.

A miss runs the loader outside the lock, so a slow load never holds up a hit, and calls that
miss on the same key at the same time share one load. Only the call that runs a load counts
as a miss; a call that waits on a load already in flight counts as a hit. A failed load is
not cached: every caller waiting on it gets the error, and the next call tries again. The
cache remembers why, for whoever wants to show it (failed()). An evicted value is only dropped
from the cache: whoever already holds it can keep using it. Keys marked to keep are evicted
only when no other key can go.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")
_MISSING = object()


@dataclass(frozen=True, slots=True)
class CacheStats:
    hits: int
    """get() calls that did not load: the key was cached, or another call was loading it."""
    misses: int
    """get() calls that ran the load themselves."""
    loads: int
    """Loads that finished, for get() or preload()."""
    evictions: int


class LRUCache(Generic[K, V]):
    def __init__(self, capacity: int | None, load: Callable[[K], V]) -> None:
        """capacity: how many values to keep, at least 1. None keeps every value."""
        if capacity is not None and capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {capacity}")
        self.capacity = capacity
        self._load = load
        self._lock = threading.Lock()
        self._values: OrderedDict[K, V] = OrderedDict()
        self._loading: dict[K, Future[V]] = {}
        self._failed: dict[K, str] = {}
        self._keep: frozenset[K] = frozenset()
        self._hits = self._misses = self._loads = self._evictions = 0

    def get(self, key: K) -> tuple[V, bool]:
        """(value, False) if this call loaded `key`, else (value, True): it was cached, or
        another call (a get() or a preload()) was already loading it."""
        with self._lock:
            if key in self._values:
                self._values.move_to_end(key)
                self._hits += 1
                return self._values[key], True
            future, owner = self._join_load(key)
            if owner:
                self._misses += 1
            else:
                self._hits += 1
        if owner:
            self._run_load(key, future)
        try:
            return future.result(), not owner
        finally:
            del future  # see _run_load

    def preload(self, key: K) -> bool:
        """Load `key` if it is missing, and make it the most recently used. True if this
        call did the load, False if the key was cached or another call was loading it."""
        with self._lock:
            if key in self._values:
                self._values.move_to_end(key)
                return False
            future, owner = self._join_load(key)
        if owner:
            self._run_load(key, future)
        try:
            future.result()
        finally:
            del future  # see _run_load
        return owner

    def discard(self, key: K) -> bool:
        """Drop `key` from the cache, and forget that its load failed. True if it was cached.
        Whoever holds its value keeps it, and a load of `key` already in flight still lands in
        the cache."""
        with self._lock:
            self._failed.pop(key, None)
            return self._values.pop(key, _MISSING) is not _MISSING

    def keep(self, keys: Iterable[K]) -> None:
        """Evict these keys only when every other cached key is one of them or the key just
        loaded. Replaces the keys marked before."""
        keep = frozenset(keys)
        with self._lock:
            self._keep = keep

    def keys(self) -> list[K]:
        """Cached keys, least recently used first."""
        with self._lock:
            return list(self._values)

    def items(self) -> list[tuple[K, V]]:
        """Cached (key, value) pairs, least recently used first, as one snapshot."""
        with self._lock:
            return list(self._values.items())

    def failed(self) -> dict[K, str]:
        """Every key whose last load failed, and why: the error's type and text."""
        with self._lock:
            return dict(self._failed)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._values

    def __len__(self) -> int:
        with self._lock:
            return len(self._values)

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(self._hits, self._misses, self._loads, self._evictions)

    def _join_load(self, key: K) -> tuple[Future[V], bool]:
        """The load in flight for `key`, or a new one this caller must run. Holds the lock."""
        future = self._loading.get(key)
        if future is not None:
            return future, False
        future = self._loading[key] = Future()
        return future, True

    def _run_load(self, key: K, future: Future[V]) -> None:
        try:
            value = self._load(key)
        except BaseException as e:
            with self._lock:
                del self._loading[key]
                self._failed[key] = f"{type(e).__name__}: {e}"
            future.set_exception(e)
            # The error's traceback holds this frame and its callers', and with them what the load had
            # read. If one of them held the future too, only the garbage collector could free it all.
            del future
            return
        with self._lock:
            del self._loading[key]
            self._failed.pop(key, None)
            self._values[key] = value
            self._loads += 1
            while self.capacity is not None and len(self._values) > self.capacity:
                others = [k for k in self._values if k != key]
                victim = next((k for k in others if k not in self._keep), others[0])
                del self._values[victim]
                self._evictions += 1
        future.set_result(value)
