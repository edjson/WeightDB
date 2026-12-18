"""The LRU cache behind the inference worker: order, eviction, shared loads, failed loads."""

import threading
import time

import pytest

from weightdb.serve.cache import CacheStats, LRUCache

TIMEOUT = 10


def test_a_miss_evicts_the_least_recently_used():
    loaded = []

    def load(key):
        loaded.append(key)
        return key.upper()

    cache = LRUCache(2, load)
    assert cache.get("a") == ("A", False)
    assert cache.get("b") == ("B", False)
    assert cache.get("a") == ("A", True)
    assert cache.get("c") == ("C", False)
    assert cache.keys() == ["a", "c"]
    assert cache.get("b") == ("B", False)
    assert cache.items() == [("c", "C"), ("b", "B")]
    assert loaded == ["a", "b", "c", "b"]
    assert cache.stats() == CacheStats(hits=1, misses=4, loads=4, evictions=2)


def test_preload_loads_once_and_counts_as_a_use():
    cache = LRUCache(2, str.upper)
    assert cache.preload("a") is True
    assert cache.preload("a") is False
    cache.preload("b")
    cache.preload("a")
    cache.preload("c")
    assert cache.keys() == ["a", "c"]
    assert cache.get("a") == ("A", True)


def test_capacity_none_keeps_everything_and_zero_is_refused():
    cache = LRUCache(None, str.upper)
    for k in "abcdefgh":
        cache.get(k)
    assert len(cache) == 8
    with pytest.raises(ValueError):
        LRUCache(0, str.upper)


def test_calls_that_miss_on_one_key_share_one_load():
    release = threading.Event()
    calls = []

    def slow(key):
        calls.append(key)
        assert release.wait(TIMEOUT)
        return object()

    cache = LRUCache(4, slow)
    results = []
    threads = [threading.Thread(target=lambda: results.append(cache.get("k"))) for _ in range(4)]
    for t in threads:
        t.start()
    deadline = time.monotonic() + TIMEOUT
    while cache.stats().misses < 4 and time.monotonic() < deadline:
        time.sleep(0.001)
    release.set()
    for t in threads:
        t.join(TIMEOUT)
    assert calls == ["k"]
    assert len({id(value) for value, _ in results}) == 1
    assert [hit for _, hit in results] == [False] * 4


def test_a_slow_load_never_holds_up_a_hit():
    release = threading.Event()

    def load(key):
        if key == "slow":
            assert release.wait(TIMEOUT)
        return key

    cache = LRUCache(4, load)
    cache.get("fast")
    loader = threading.Thread(target=cache.preload, args=("slow",))
    loader.start()
    try:
        assert cache.get("fast") == ("fast", True)
        assert "slow" not in cache
    finally:
        release.set()
        loader.join(TIMEOUT)
    assert cache.keys() == ["fast", "slow"]


def test_a_failed_load_reaches_the_caller_and_is_not_cached():
    attempts = []

    def flaky(key):
        attempts.append(key)
        if len(attempts) == 1:
            raise OSError("disk hiccup")
        return key

    cache = LRUCache(2, flaky)
    with pytest.raises(OSError, match="disk hiccup"):
        cache.get("k")
    assert len(cache) == 0
    assert cache.get("k") == ("k", False)
    assert attempts == ["k", "k"]
