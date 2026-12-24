"""The swap watcher on the tiny CPU model and an in-memory ledger: it preloads each ready
version before making it live, releases versions nothing will ask for, skips unreadable
files, and lets an answer already running finish on its old version."""

import itertools
import threading
import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import tiny_lm  # noqa: E402
from weightdb.api.read import answer  # noqa: E402
from weightdb.ledger.memory import MemoryLedger  # noqa: E402
from weightdb.prompts import student_messages  # noqa: E402
from weightdb.serve import ShardRef  # noqa: E402
from weightdb.serve.lora import lora_shapes  # noqa: E402
from weightdb.serve.random_shards import write_random_shard  # noqa: E402
from weightdb.serve.swap import Outcome, Swap, SwapWatcher  # noqa: E402
from weightdb.serve.worker import LoraGenerator  # noqa: E402
from weightdb.shards import shard_for, shard_path  # noqa: E402
from weightdb.types import AnswerSource  # noqa: E402

SLUG = tiny_lm.SLUG
SUBJECT = "Ada Lovelace"
QUESTION = "Where was Ada Lovelace born?"
NEW_TOKENS = 8
TIMEOUT = 30
B_STD = 0.05
_relations = itertools.count()


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    base = worker(tmp_path_factory.mktemp("none")).base(SLUG)
    return lora_shapes(base.targets, tiny_lm.CONFIG.lora.r)


@pytest.fixture
def root(tmp_path):
    return tmp_path / "shards"


@pytest.fixture
def ledger(root):
    return MemoryLedger(num_shards=1, active_models=(SLUG,), shard_root=root)


@pytest.fixture
def gen(root):
    return worker(root)


def worker(root):
    return LoraGenerator(root=root, cache_size=8, device="cpu", load_base=tiny_lm.load)


def new_version(ledger, root, shapes, *, subject=SUBJECT, write=True) -> ShardRef:
    """Insert a fact, then train its job the way the random-shard tool stands in for the
    trainer: write a random file at the job's target version and record it."""
    ledger.insert_fact(subject, f"relation {next(_relations)}", "London")
    return record(ledger, root, shapes, write=write)


def record(ledger, root, shapes, *, write=True) -> ShardRef:
    job = ledger.claim_job("trainer")
    if write:
        write_random_shard(tiny_lm.CONFIG, shapes, job.shard_id, job.target_version, root, b_std=B_STD)
    assert ledger.record_version(job).accepted
    return ShardRef(SLUG, job.shard_id, job.target_version)


def live(ledger, shard_id=0):
    return ledger.shard_state(SLUG, shard_id).live_version


def two_shards(root, cache_size=8):
    """A two-shard ledger, its worker, and a subject on each shard."""
    ledger = MemoryLedger(num_shards=2, active_models=(SLUG,), shard_root=root)
    gen = LoraGenerator(root=root, cache_size=cache_size, device="cpu", load_base=tiny_lm.load)
    names = (f"Person {i}" for i in itertools.count())
    subjects = [next(s for s in names if shard_for(s, 2) == shard) for shard in (0, 1)]
    return ledger, gen, subjects


def cached(gen):
    return gen.cache_info().versions


def test_a_ready_version_is_preloaded_before_it_goes_live(ledger, gen, root, shapes):
    cached_at_swap = []
    swap_in = ledger.swap_in

    def spy(model, shard_id, version):
        cached_at_swap.append(ShardRef(model, shard_id, version) in cached(gen))
        return swap_in(model, shard_id, version)

    ledger.swap_in = spy
    v1 = new_version(ledger, root, shapes)
    assert SwapWatcher(ledger, gen).step() == [Swap(v1, Outcome.SWAPPED)]
    assert cached_at_swap == [True]
    assert live(ledger) == v1.version
    assert cached(gen) == [v1]


def test_a_swap_releases_the_version_it_replaced(ledger, gen, root, shapes):
    watcher = SwapWatcher(ledger, gen)
    v1 = new_version(ledger, root, shapes)
    watcher.step()
    v2 = new_version(ledger, root, shapes)
    assert watcher.step() == [Swap(v2, Outcome.SWAPPED), Swap(v1, Outcome.RELEASED)]
    assert cached(gen) == [v2]


@pytest.mark.parametrize("during_preload", ["delete", "newer version"])
def test_a_ready_version_dropped_while_it_preloads_is_released(ledger, gen, root, shapes, during_preload):
    watcher = SwapWatcher(ledger, gen)
    v1 = new_version(ledger, root, shapes)
    watcher.step()
    v2 = new_version(ledger, root, shapes)
    preload = gen.preload
    newer = []

    def preload_then_lose_the_race(ref):
        preload(ref)
        if ref == v2 and during_preload == "delete":
            ledger.delete_fact(ledger.facts_as_of()[0].id)
        elif ref == v2:
            newer.append(new_version(ledger, root, shapes))
        return True

    gen.preload = preload_then_lose_the_race
    swaps = watcher.step()
    assert swaps[0] == Swap(v2, Outcome.DROPPED)
    assert Swap(v2, Outcome.RELEASED) in swaps
    assert live(ledger) == v1.version
    assert v2 not in cached(gen)
    if newer:
        assert watcher.step() == [Swap(newer[0], Outcome.SWAPPED), Swap(v1, Outcome.RELEASED)]
        assert cached(gen) == newer


def test_a_cold_swap_lifts_the_quarantine(ledger, gen, root, shapes):
    watcher = SwapWatcher(ledger, gen)
    v1 = new_version(ledger, root, shapes)
    watcher.step()
    ledger.delete_fact(ledger.facts_as_of()[0].id)
    assert ledger.shard_state(SLUG, 0).quarantined
    cold = record(ledger, root, shapes)
    assert watcher.step() == [Swap(cold, Outcome.SWAPPED), Swap(v1, Outcome.RELEASED)]
    state = ledger.shard_state(SLUG, 0)
    assert (state.live_version, state.quarantined) == (cold.version, False)


@pytest.mark.parametrize("file", ["missing", "garbage", "truncated"])
def test_an_unreadable_file_is_skipped_and_the_old_version_keeps_answering(ledger, gen, root, shapes, file):
    watcher = SwapWatcher(ledger, gen)
    v1 = new_version(ledger, root, shapes)
    watcher.step()
    bad = new_version(ledger, root, shapes, write=file != "missing")
    path = shard_path(SLUG, bad.shard_id, bad.version, root)
    if file == "garbage":
        path.write_bytes(b"not a shard")
    elif file == "truncated":
        path.write_bytes(path.read_bytes()[:-1000])

    [swap] = watcher.step()
    assert (swap.ref, swap.outcome) == (bad, Outcome.SKIPPED)
    assert watcher.skipped == {bad: swap.reason}
    assert watcher.step() == []
    assert (live(ledger), cached(gen)) == (v1.version, [v1])
    got = answer(QUESTION, ledger=ledger, generator=gen, subject=SUBJECT, max_new_tokens=NEW_TOKENS)
    assert (got.source, got.version) == (AnswerSource.SHARD, v1.version)

    v3 = new_version(ledger, root, shapes)
    assert watcher.step() == [Swap(v3, Outcome.SWAPPED), Swap(v1, Outcome.RELEASED)]
    assert watcher.skipped == {}


def test_a_step_finishes_whatever_an_interrupted_one_left(ledger, gen, root, shapes):
    watcher = SwapWatcher(ledger, gen)
    v1 = new_version(ledger, root, shapes)
    # Stopped after the preload, before swap_in.
    gen.preload(v1)
    assert watcher.step() == [Swap(v1, Outcome.SWAPPED)]
    # Stopped after swap_in, before the release.
    v2 = new_version(ledger, root, shapes)
    gen.preload(v2)
    assert ledger.swap_in(SLUG, 0, v2.version)
    assert watcher.step() == [Swap(v1, Outcome.RELEASED)]
    # Nothing left to do.
    assert watcher.step() == []
    assert (live(ledger), cached(gen)) == (v2.version, [v2])


def test_an_answer_running_on_the_old_version_finishes_on_it(ledger, gen, root, shapes):
    watcher = SwapWatcher(ledger, gen)
    v1 = new_version(ledger, root, shapes)
    watcher.step()
    v2 = new_version(ledger, root, shapes)
    reference = worker(root)
    want = {
        v.version: reference.generate(
            student_messages(QUESTION), base_model=SLUG, shard=v, max_new_tokens=NEW_TOKENS
        ).text
        for v in (v1, v2)
    }
    assert want[1] != want[2]

    def ask():
        return answer(QUESTION, ledger=ledger, generator=gen, subject=SUBJECT, max_new_tokens=NEW_TOKENS)

    pause = tiny_lm.Pause(gen.base(SLUG).model, TIMEOUT)
    got = {}
    old = pause.thread("old", lambda: got.update(old=ask()))
    new = threading.Thread(target=lambda: got.update(new=ask()))
    old.start()
    assert pause.reached["old"].wait(TIMEOUT)
    # Halfway through the answer on v1: v2 goes live and v1 leaves the cache.
    assert watcher.step() == [Swap(v2, Outcome.SWAPPED), Swap(v1, Outcome.RELEASED)]
    new.start()
    pause.release["old"].set()
    for t in (old, new):
        t.join(TIMEOUT)
    assert (got["old"].version, got["old"].text) == (1, want[1])
    assert (got["new"].version, got["new"].text, got["new"].cache_hit) == (2, want[2], True)


def test_the_watcher_thread_swaps_versions_in_as_they_are_recorded(ledger, gen, root, shapes):
    watcher = SwapWatcher(ledger, gen, interval_s=0.01)
    watcher.start()
    try:
        for _ in range(2):
            v = new_version(ledger, root, shapes)
            deadline = time.monotonic() + TIMEOUT
            while live(ledger) != v.version and time.monotonic() < deadline:
                time.sleep(0.01)
            assert live(ledger) == v.version
    finally:
        watcher.stop(TIMEOUT)
    assert cached(gen) == [v]
    assert not any(t.name == "swap-watcher" for t in threading.enumerate())


def test_a_failing_shard_does_not_hold_up_the_others(root, shapes):
    ledger, gen, (on_0, on_1) = two_shards(root)
    watcher = SwapWatcher(ledger, gen)
    first = [new_version(ledger, root, shapes, subject=s) for s in (on_0, on_1)]
    watcher.step()
    bad, good = (new_version(ledger, root, shapes, subject=s) for s in (on_0, on_1))
    preload = gen.preload

    def out_of_memory_on_shard_0(ref):
        if ref.shard_id == 0:
            raise torch.OutOfMemoryError("out of memory")
        return preload(ref)

    gen.preload = out_of_memory_on_shard_0
    swaps = watcher.step()
    assert swaps[0].ref == bad and swaps[0].outcome is Outcome.SKIPPED
    assert "OutOfMemoryError" in swaps[0].reason
    assert swaps[1:] == [Swap(good, Outcome.SWAPPED), Swap(first[1], Outcome.RELEASED)]
    assert (live(ledger, 0), live(ledger, 1)) == (1, 2)
    assert set(cached(gen)) == {first[0], good}


def test_a_version_that_failed_to_preload_is_tried_again_at_each_poll(ledger, gen, root, shapes):
    watcher = SwapWatcher(ledger, gen)
    v1 = new_version(ledger, root, shapes)
    watcher.step()
    v2 = new_version(ledger, root, shapes, write=False)
    [swap] = watcher.step()
    assert (swap.ref, swap.outcome) == (v2, Outcome.SKIPPED)
    # The file lands after the first poll that saw the version.
    write_random_shard(tiny_lm.CONFIG, shapes, 0, v2.version, root, b_std=B_STD)
    assert watcher.step() == [Swap(v2, Outcome.SWAPPED), Swap(v1, Outcome.RELEASED)]
    assert (live(ledger), cached(gen), watcher.skipped) == (v2.version, [v2], {})


def test_a_base_model_that_fails_to_load_is_not_blamed_on_the_shard(ledger, root, shapes):
    fail = [OSError("the model hub is unreachable")]

    def load_base(slug, device):
        if fail:
            raise fail.pop()
        return tiny_lm.load(slug, device)

    gen = LoraGenerator(root=root, cache_size=8, device="cpu", load_base=load_base)
    watcher = SwapWatcher(ledger, gen)
    v1 = new_version(ledger, root, shapes)
    assert watcher.step() == []
    assert (live(ledger), watcher.skipped) == (None, {})
    assert watcher.step() == [Swap(v1, Outcome.SWAPPED)]


def test_a_step_loads_a_live_version_that_left_the_cache(ledger, root, shapes):
    gen = LoraGenerator(root=root, cache_size=1, device="cpu", load_base=tiny_lm.load)
    watcher = SwapWatcher(ledger, gen)
    v1 = new_version(ledger, root, shapes)
    watcher.step()
    v2 = new_version(ledger, root, shapes)
    watcher.step()
    # An answer that read v1 as live just before the swap loads it again, pushing v2 out.
    gen.generate(student_messages(QUESTION), base_model=SLUG, shard=v1, max_new_tokens=1)
    assert cached(gen) == [v1]
    assert watcher.step() == [Swap(v1, Outcome.RELEASED)]
    assert cached(gen) == [v2]


def test_a_swap_keeps_the_other_shards_live_versions_cached(root, shapes):
    ledger, gen, subjects = two_shards(root, cache_size=2)
    watcher = SwapWatcher(ledger, gen)
    first = [new_version(ledger, root, shapes, subject=s) for s in subjects]
    watcher.step()
    for v in reversed(first):  # Shard 1's version becomes the least recently used.
        gen.generate(student_messages(QUESTION), base_model=SLUG, shard=v, max_new_tokens=1)
    new = new_version(ledger, root, shapes, subject=subjects[0])
    cached_at_swap = []
    swap_in = ledger.swap_in

    def spy(model, shard_id, version):
        cached_at_swap.append(set(cached(gen)))
        return swap_in(model, shard_id, version)

    ledger.swap_in = spy
    loads = gen.cache_info().stats.loads
    assert watcher.step() == [Swap(new, Outcome.SWAPPED)]
    assert cached_at_swap == [{first[1], new}]
    assert set(cached(gen)) == {first[1], new}
    assert gen.cache_info().stats.loads == loads + 1
