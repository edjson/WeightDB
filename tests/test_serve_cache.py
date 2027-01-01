"""The LRU cache behind the inference worker: order, eviction, shared loads, failed loads."""

import gc
import threading
import time
import weakref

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


def test_a_load_evicts_keys_marked_to_keep_only_when_nothing_else_can_go():
    cache = LRUCache(3, str.upper)
    for k in "abc":
        cache.get(k)
    cache.keep({"a", "c"})
    cache.get("d")
    assert cache.keys() == ["a", "c", "d"]
    cache.get("e")
    assert cache.keys() == ["a", "c", "e"]
    cache.keep({"a", "c", "e", "f"})
    cache.preload("f")
    assert cache.keys() == ["c", "e", "f"]
    assert cache.stats().evictions == 3


def test_capacity_none_keeps_everything_and_zero_is_refused():
    cache = LRUCache(None, str.upper)
    for k in "abcdefgh":
        cache.get(k)
    assert len(cache) == 8
    with pytest.raises(ValueError):
        LRUCache(0, str.upper)


def test_discard_drops_a_key_and_the_next_get_loads_it_again():
    cache = LRUCache(2, str.upper)
    value, _ = cache.get("a")
    assert cache.discard("a") is True
    assert cache.discard("a") is False
    assert "a" not in cache and value == "A"
    assert cache.get("a") == ("A", False)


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
    wait_for_calls(cache, 4)
    release.set()
    for t in threads:
        t.join(TIMEOUT)
    assert calls == ["k"]
    assert len({id(value) for value, _ in results}) == 1
    assert sorted(hit for _, hit in results) == [False, True, True, True]
    assert cache.stats() == CacheStats(hits=3, misses=1, loads=1, evictions=0)


def test_a_call_that_waits_on_a_preload_reports_a_hit():
    started, release = threading.Event(), threading.Event()

    def slow(key):
        started.set()
        assert release.wait(TIMEOUT)
        return key.upper()

    cache = LRUCache(4, slow)
    loader = threading.Thread(target=cache.preload, args=("k",))
    loader.start()
    assert started.wait(TIMEOUT)
    results = []
    asker = threading.Thread(target=lambda: results.append(cache.get("k")))
    asker.start()
    wait_for_calls(cache, 1)
    release.set()
    loader.join(TIMEOUT)
    asker.join(TIMEOUT)
    assert results == [("K", True)]
    assert cache.stats() == CacheStats(hits=1, misses=0, loads=1, evictions=0)


def wait_for_calls(cache, n):
    """Until n get() calls have found the key or joined a load."""
    deadline = time.monotonic() + TIMEOUT
    while (s := cache.stats()).hits + s.misses < n and time.monotonic() < deadline:
        time.sleep(0.001)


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


def test_the_cache_remembers_why_a_load_failed_until_one_succeeds():
    broken = {"a", "b"}

    def load(key):
        if key in broken:
            raise OSError(f"no {key}")
        return key

    cache = LRUCache(2, load)
    for call, key in ((cache.get, "a"), (cache.preload, "b")):
        with pytest.raises(OSError):
            call(key)
    cache.get("c")
    assert cache.failed() == {"a": "OSError: no a", "b": "OSError: no b"}
    broken.clear()
    cache.preload("a")
    assert cache.failed() == {"b": "OSError: no b"}
    assert cache.discard("b") is False
    assert cache.failed() == {}


def test_a_failed_load_frees_what_it_had_read_at_once():
    class Data:
        pass

    read = []

    def load(key):
        data = Data()
        read.append(weakref.ref(data))
        raise OSError("the file ends too early")

    cache = LRUCache(2, load)
    gc.disable()  # a server that tries a damaged file at every poll cannot wait for the collector
    try:
        for call in (cache.get, cache.preload):
            try:
                call("k")
            except OSError:
                pass
        assert [data() for data in read] == [None, None]
    finally:
        gc.enable()
