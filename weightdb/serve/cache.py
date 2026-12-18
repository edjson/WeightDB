"""LRUCache: a thread-safe LRU cache that loads what it is missing.

A miss runs the loader outside the lock, so a slow load never holds up a hit, and calls that
miss on the same key at the same time share one load. A failed load is not cached: every
caller waiting on it gets the error, and the next call tries again. An evicted value is
only dropped from the cache: whoever already holds it can keep using it.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass(frozen=True, slots=True)
class CacheStats:
    hits: int
    """get() calls that found the key cached."""
    misses: int
    """get() calls that had to wait for a load, their own or one already in flight."""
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
        self._hits = self._misses = self._loads = self._evictions = 0

    def get(self, key: K) -> tuple[V, bool]:
        """(value, True) if `key` was cached, else (value, False) once it has loaded."""
        with self._lock:
            if key in self._values:
                self._values.move_to_end(key)
                self._hits += 1
                return self._values[key], True
            self._misses += 1
            future, owner = self._join_load(key)
        if owner:
            self._run_load(key, future)
        return future.result(), False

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
        future.result()
        return owner

    def keys(self) -> list[K]:
        """Cached keys, least recently used first."""
        with self._lock:
            return list(self._values)

    def items(self) -> list[tuple[K, V]]:
        """Cached (key, value) pairs, least recently used first, as one snapshot."""
        with self._lock:
            return list(self._values.items())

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
            future.set_exception(e)
            return
        with self._lock:
            del self._loading[key]
            self._values[key] = value
            self._loads += 1
            while self.capacity is not None and len(self._values) > self.capacity:
                self._values.popitem(last=False)
                self._evictions += 1
        future.set_result(value)
