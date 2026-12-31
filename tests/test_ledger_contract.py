"""Behavior every Ledger implementation must have. Each one in LEDGERS runs every test."""

import random
import threading
from collections.abc import Iterator

import pytest

from weightdb.ledger import DuplicateFact, FactNotFound, LeaseLost, Ledger
from weightdb.ledger.memory import MemoryLedger
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.shards import shard_for
from weightdb.types import JobKind, JobState

MODELS = ("model-a", "model-b")
NUM_SHARDS = 4

LEDGERS = {
    "memory": lambda clock, tmp_path: MemoryLedger(
        num_shards=NUM_SHARDS, active_models=MODELS, clock=clock, retry_base_s=1, retry_max_s=5
    ),
    "sqlite": lambda clock, tmp_path: SQLiteLedger(
        tmp_path / "ledger.db",
        num_shards=NUM_SHARDS,
        active_models=MODELS,
        clock=clock,
        retry_base_s=1,
        retry_max_s=5,
    ),
}


@pytest.fixture(params=sorted(LEDGERS))
def ledger(request, clock, tmp_path) -> Iterator[Ledger]:
    ledger = LEDGERS[request.param](clock, tmp_path)
    yield ledger
    if hasattr(ledger, "close"):
        ledger.close()


def subject_in(shard_id: int, tag: str = "") -> str:
    """A subject whose facts live in `shard_id`."""
    for i in range(10_000):
        subject = f"Person {tag}{i}"
        if shard_for(subject, NUM_SHARDS) == shard_id:
            return subject
    raise AssertionError(f"no subject found for shard {shard_id}")


def claim(ledger, worker="w", **kwargs):
    return ledger.claim_job(worker, base_model="model-a", **kwargs)


def test_satisfies_the_protocol(ledger):
    assert isinstance(ledger, Ledger)
    assert ledger.active_models == MODELS and ledger.num_shards == NUM_SHARDS


def test_insert_queues_one_warm_job_per_model_and_coalesces(ledger):
    a = ledger.insert_fact(subject_in(0), "born in", "Paris")
    b = ledger.insert_fact(subject_in(0, "x"), "born in", "Rome")
    assert a.shard_id == b.shard_id == 0
    pending = ledger.jobs(state=JobState.PENDING)
    assert sorted((j.base_model, j.shard_id, j.kind) for j in pending) == [
        ("model-a", 0, JobKind.WARM),
        ("model-b", 0, JobKind.WARM),
    ]
    assert ledger.shard_state("model-a", 0).pending is JobKind.WARM


def test_timestamps_strictly_increase_even_if_the_clock_stands_still(ledger):
    a = ledger.insert_fact(subject_in(0), "r", "o")
    b = ledger.insert_fact(subject_in(1), "r", "o")
    assert a.created_at < b.created_at < ledger.now()


def test_live_subject_and_relation_are_unique(ledger):
    f = ledger.insert_fact("Ada", "born in", "London")
    with pytest.raises(DuplicateFact):
        ledger.insert_fact("Ada", "born in", "Paris")
    ledger.delete_fact(f.id)
    assert ledger.insert_fact("Ada", "born in", "Paris").object == "Paris"


def test_update_ends_the_old_row_and_keeps_history(ledger):
    old = ledger.insert_fact("Ada", "born in", "London")
    before = ledger.now()
    new = ledger.update_fact(old.id, "Paris")
    ended = ledger.get_fact(old.id)
    assert new.id != old.id and (new.subject, new.relation, new.object) == ("Ada", "born in", "Paris")
    assert ended.deleted_at == new.created_at and ended.replaced_by == new.id
    assert [f.object for f in ledger.facts_as_of(subject="Ada")] == ["Paris"]
    assert [f.object for f in ledger.facts_as_of(before, subject="Ada")] == ["London"]
    assert not ledger.shard_state("model-a", old.shard_id).quarantined


def test_fact_history_keeps_every_row_of_one_fact(ledger):
    first = ledger.insert_fact("Ada", "born in", "London")
    ledger.insert_fact("Ada", "died in", "London")
    moved = ledger.update_fact(first.id, "Marylebone")
    ledger.delete_fact(moved.id)
    back = ledger.insert_fact("Ada", "born in", "Paddington")
    history = ledger.fact_history("ADA", "born  in")
    assert [(f.object, f.replaced_by) for f in history] == [
        ("London", moved.id),
        ("Marylebone", None),
        ("Paddington", None),
    ]
    assert [f.deleted_at is None for f in history] == [False, False, True]
    assert history[-1] == back
    assert ledger.fact_history("Ada", "lived in") == []


def test_update_and_delete_need_a_live_fact(ledger):
    f = ledger.insert_fact("Ada", "born in", "London")
    ledger.delete_fact(f.id)
    for missing in (f.id, 999):
        with pytest.raises(FactNotFound):
            ledger.update_fact(missing, "Paris")
        with pytest.raises(FactNotFound):
            ledger.delete_fact(missing)
    assert ledger.get_fact(f.id).deleted_at is not None
    assert ledger.get_fact(999) is None


def test_a_snapshot_sees_one_moment_and_holds_writes_until_it_ends(ledger):
    ledger.insert_fact("Ada", "born in", "London")
    written = threading.Event()

    def write():
        ledger.insert_fact("Bob", "born in", "Paris")
        written.set()

    def view():
        return ledger.facts_as_of(), ledger.jobs(), ledger.shard_states("model-a")

    with ledger.snapshot():
        seen = view()
        writer = threading.Thread(target=write)
        writer.start()
        assert not written.wait(0.2)
        assert view() == seen
    writer.join(5)
    assert written.is_set()
    assert [f.subject for f in ledger.facts_as_of()] == ["Ada", "Bob"]


def test_a_write_that_fails_inside_a_snapshot_changes_nothing(ledger):
    ada = ledger.insert_fact("Ada", "born in", "London")
    with ledger.snapshot():
        with pytest.raises(DuplicateFact):
            ledger.insert_fact("ada", "born in", "Paris")
        with pytest.raises(FactNotFound):
            ledger.update_fact(999, "Paris")
        bob = ledger.insert_fact("Bob", "born in", "Paris")
    assert ledger.facts_as_of() == [ada, bob]


@pytest.mark.parametrize("fact_id", [2**63, -(2**63) - 1, 10**30])
def test_an_id_outside_64_bits_is_no_fact(ledger, fact_id):
    ledger.insert_fact("Ada", "born in", "London")
    assert ledger.get_fact(fact_id) is None
    with pytest.raises(FactNotFound):
        ledger.update_fact(fact_id, "Paris")
    with pytest.raises(FactNotFound):
        ledger.delete_fact(fact_id)


def test_delete_quarantines_every_model_and_turns_the_waiting_job_cold(ledger):
    f = ledger.insert_fact(subject_in(2), "r", "o")
    ended = ledger.delete_fact(f.id)
    for model in MODELS:
        state = ledger.shard_state(model, 2)
        assert state.quarantined and state.pending is JobKind.COLD
        assert state.last_delete_at == ended.deleted_at
    assert len(ledger.jobs(state=JobState.PENDING)) == 2
    assert ledger.facts_as_of(shard_id=2) == []


def test_a_write_to_a_quarantined_shard_queues_a_cold_job(ledger):
    f = ledger.insert_fact(subject_in(0), "r", "o")
    ledger.delete_fact(f.id)
    claim(ledger)  # the cold rebuild is running, so the next write needs a job of its own
    ledger.insert_fact(subject_in(0, "n"), "r", "o")
    assert ledger.shard_state("model-a", 0).pending is JobKind.COLD


def test_claim_takes_cold_first_then_oldest_and_one_running_job_per_shard(ledger, clock):
    ledger.insert_fact(subject_in(0), "r", "o")
    clock.advance(1)
    ledger.insert_fact(subject_in(1), "r", "o")
    clock.advance(1)
    ledger.delete_fact(ledger.insert_fact(subject_in(2), "r", "o").id)

    first, second = claim(ledger), claim(ledger)
    assert (first.shard_id, first.kind) == (2, JobKind.COLD)
    assert (second.shard_id, second.kind) == (0, JobKind.WARM)
    ledger.insert_fact(subject_in(0, "y"), "r", "o")  # shard 0 is busy: this waits
    assert claim(ledger, "w2").shard_id == 1
    assert claim(ledger, "w2") is None


def test_a_recorded_version_waits_for_the_swap(ledger):
    f = ledger.insert_fact(subject_in(1), "r", "o")
    job = claim(ledger)
    assert (job.kind, job.base_version, job.target_version, job.attempts) == (JobKind.WARM, None, 1, 1)
    assert ledger.facts_as_of(job.started_at, shard_id=1) == [f]

    result = ledger.record_version(job)
    assert result.accepted and result.version == 1
    state = ledger.shard_state("model-a", 1)
    assert (state.live_version, state.ready_version, state.pending) == (None, 1, None)

    assert ledger.swap_in("model-a", 1, 1)
    state = ledger.shard_state("model-a", 1)
    assert (state.live_version, state.live_snapshot_at, state.ready_version) == (1, job.started_at, None)
    assert ledger.shard_state("model-b", 1).live_version is None
    [version] = ledger.versions("model-a", 1)
    assert (version.version, version.job_id, version.snapshot_at) == (1, job.id, job.started_at)
    assert version.live_at is not None
    assert not ledger.swap_in("model-a", 1, 1)  # only the ready version can be swapped in


def record(ledger, swap=True):
    """Run the next job. Returns it."""
    job = claim(ledger)
    assert ledger.record_version(job).accepted
    if swap:
        assert ledger.swap_in("model-a", job.shard_id, job.target_version)
    return job


@pytest.mark.parametrize("swap", [True, False])
def test_warm_jobs_start_from_the_last_version_trained_from_a_fresh_lora(ledger, swap):
    held = [ledger.insert_fact(subject_in(1), f"r{i}", "o") for i in range(4)]
    assert record(ledger, swap).base_version is None  # version 1
    for relations in ("r1",), ("r2", "r3"):  # another shard's versions 1 and 2, both from a fresh LoRA
        for relation in relations:
            ledger.insert_fact(subject_in(2), relation, "o")
        assert record(ledger, swap).base_version is None
    for i in range(4):
        ledger.insert_fact(subject_in(1), f"new{i}", "o")
        job = record(ledger, swap)  # never from the version before it, live or not
        assert (job.kind, job.base_version, job.target_version) == (JobKind.WARM, 1, i + 2)
    ledger.update_fact(held[0].id, "o2")
    job = record(ledger, swap)  # version 1 now holds 3 of the shard's 8 facts, less than half
    assert (job.kind, job.base_version, job.target_version) == (JobKind.WARM, None, 6)
    for version in (7, 8):
        ledger.insert_fact(subject_in(1), f"r{version}", "o")
        assert record(ledger, swap).base_version == 6


def test_updates_of_the_same_fact_never_make_a_shard_start_over(ledger):
    fact, _ = [ledger.insert_fact(subject_in(1), relation, "o") for relation in ("r1", "r2")]
    record(ledger)
    for i in range(5):
        fact = ledger.update_fact(fact.id, f"o{i}")
        assert record(ledger).base_version == 1  # it holds one of the two live facts each time


def test_after_a_delete_warm_jobs_start_from_the_cold_rebuild(ledger):
    facts = [ledger.insert_fact(subject_in(1), f"r{i}", "o") for i in range(4)]
    record(ledger)
    ledger.delete_fact(facts[0].id)
    assert record(ledger).kind is JobKind.COLD
    ledger.update_fact(facts[1].id, "o2")
    job = record(ledger)
    assert (job.kind, job.base_version, job.target_version) == (JobKind.WARM, 2, 3)


def test_a_warm_job_never_starts_from_a_version_that_was_not_recorded(ledger, clock):
    ledger.insert_fact(subject_in(1), "r", "o")
    ledger.fail_job(claim(ledger), "out of memory")
    clock.advance(1.01)
    job = claim(ledger)
    assert (job.base_version, job.target_version) == (None, 2)
    assert ledger.record_version(job).accepted
    ledger.insert_fact(subject_in(1), "r2", "o")
    assert claim(ledger).base_version == 2


def test_each_models_warm_jobs_start_from_its_own_versions(ledger, clock):
    ledger.insert_fact(subject_in(1), "r1", "o")
    record(ledger)  # version 1 of model-a
    ledger.fail_job(ledger.claim_job("w", base_model="model-b"), "out of memory")
    clock.advance(1.01)
    assert ledger.record_version(ledger.claim_job("w", base_model="model-b")).accepted  # its version 2
    ledger.insert_fact(subject_in(1), "r2", "o")
    assert [ledger.claim_job("w", base_model=m).base_version for m in MODELS] == [1, 2]


def test_warm_jobs_start_from_the_version_of_a_job_that_started_fresh_after_all(ledger):
    for i in range(4):
        ledger.insert_fact(subject_in(1), f"r{i}", "o")
    record(ledger)  # version 1, whose file is lost now
    ledger.insert_fact(subject_in(1), "new", "o")
    job = claim(ledger)
    assert job.base_version == 1
    fresh = ledger.start_fresh(job)
    changed = {name for name in job.__slots__ if getattr(fresh, name) != getattr(job, name)}
    assert changed == {"base_version"} and fresh.base_version is None  # same kind, same facts, same lease
    assert ledger.jobs(state=JobState.RUNNING) == [fresh]
    assert ledger.record_version(fresh).accepted
    for i in range(3):
        ledger.insert_fact(subject_in(1), f"later{i}", "o")
        assert record(ledger).base_version == 2


@pytest.mark.parametrize("end", ["lose the lease", "fail", "delete", "record, then delete"])
def test_no_warm_job_goes_back_to_a_lost_version_whatever_becomes_of_the_fresh_start(ledger, clock, end):
    facts = [ledger.insert_fact(subject_in(1), f"r{i}", "o") for i in range(6)]
    record(ledger)  # version 1, whose file is lost now
    ledger.insert_fact(subject_in(1), "new", "o")
    first = ledger.start_fresh(claim(ledger, lease_s=10))
    if end == "lose the lease":
        clock.advance(11)
        with pytest.raises(LeaseLost):
            ledger.start_fresh(first)
        assert ledger.shard_state("model-a", 1).pending is JobKind.WARM
    elif end == "fail":
        ledger.fail_job(first, "out of memory")
        clock.advance(1.01)
    else:
        if end == "record, then delete":
            assert ledger.record_version(first).accepted
        ledger.delete_fact(facts[0].id)
        assert not ledger.renew_lease(first)

    job = claim(ledger)
    if job.kind is JobKind.WARM:  # no version came of the first attempt, so this one has to start fresh again
        with pytest.raises(LeaseLost):
            ledger.start_fresh(first)
        assert job.base_version == 1 and ledger.jobs(state=JobState.RUNNING) == [job]
        job = ledger.start_fresh(job)
    assert job.base_version is None
    assert ledger.record_version(job).accepted and ledger.swap_in("model-a", 1, job.target_version)
    for i in range(3):
        ledger.insert_fact(subject_in(1), f"later{i}", "o")
        assert record(ledger).base_version == job.target_version


def test_a_version_does_not_hold_facts_written_while_it_trained(ledger):
    ledger.insert_fact(subject_in(1), "r1", "o")
    job = claim(ledger)
    for relation in ("r2", "r3"):
        ledger.insert_fact(subject_in(1), relation, "o")
    assert ledger.record_version(job).accepted
    assert claim(ledger).base_version is None  # version 1 holds one of the three live facts


def test_a_delete_drops_a_version_that_is_not_live_yet(ledger):
    f = ledger.insert_fact(subject_in(0), "r", "o")
    job = claim(ledger)
    assert ledger.record_version(job).accepted
    ledger.delete_fact(f.id)
    state = ledger.shard_state("model-a", 0)
    assert state.ready_version is None and state.quarantined
    assert not ledger.swap_in("model-a", 0, job.target_version)
    [dropped] = ledger.jobs(base_model="model-a", state=JobState.DISCARDED)
    assert dropped.id == job.id and "deleted" in dropped.error


def test_a_delete_during_a_warm_build_discards_it_and_only_a_cold_rebuild_lifts_quarantine(ledger):
    keep = ledger.insert_fact(subject_in(3), "r1", "o1")
    gone = ledger.insert_fact(subject_in(3, "z"), "r2", "o2")
    warm = claim(ledger)
    ledger.delete_fact(gone.id)

    result = ledger.record_version(warm)
    assert not result.accepted and "deleted" in result.reason
    assert ledger.jobs(base_model="model-a", state=JobState.DISCARDED)[0].id == warm.id
    assert ledger.versions("model-a", 3) == []
    state = ledger.shard_state("model-a", 3)
    assert state.quarantined and state.live_version is None and state.pending is JobKind.COLD

    cold = claim(ledger)
    assert (cold.kind, cold.base_version, cold.target_version) == (JobKind.COLD, None, 2)
    assert ledger.facts_as_of(cold.started_at, shard_id=3) == [keep]
    assert ledger.record_version(cold).accepted
    assert ledger.shard_state("model-a", 3).quarantined  # until the clean version is swapped in
    assert ledger.swap_in("model-a", 3, 2)
    state = ledger.shard_state("model-a", 3)
    assert not state.quarantined and state.live_version == 2
    assert ledger.shard_state("model-b", 3).quarantined


@pytest.mark.parametrize("kind", [JobKind.WARM, JobKind.COLD])
def test_a_delete_ends_the_running_job_at_its_next_heartbeat_and_the_rebuild_can_start(ledger, kind):
    first, second = [ledger.insert_fact(subject_in(2), relation, "o") for relation in ("r1", "r2")]
    if kind is JobKind.COLD:
        ledger.delete_fact(first.id)
    job = claim(ledger)
    ledger.insert_fact(subject_in(2), "r3", "o")
    ledger.delete_fact(ledger.insert_fact(subject_in(1), "r", "o").id)
    assert job.kind is kind and ledger.renew_lease(job)  # its own shard lost no fact

    ledger.delete_fact(second.id)
    assert claim(ledger, "w2").shard_id == 1  # shard 2 still has a running job
    assert not ledger.renew_lease(job)
    [ended] = ledger.jobs(state=JobState.DISCARDED)
    assert ended.id == job.id and "deleted" in ended.error
    assert ended.finished_at is not None and ended.lease_expires_at is None
    with pytest.raises(LeaseLost):
        ledger.record_version(job)
    rebuild = record(ledger)
    assert (rebuild.shard_id, rebuild.kind, rebuild.attempts) == (2, JobKind.COLD, 1)
    assert not ledger.shard_state("model-a", 2).quarantined


def test_a_rebuild_goes_on_counting_the_failures_before_the_one_that_a_delete_stopped(ledger, clock):
    first, second = [ledger.insert_fact(subject_in(2), relation, "o") for relation in ("r1", "r2")]
    ledger.delete_fact(first.id)
    for delay in (1, 2):
        ledger.fail_job(claim(ledger), "out of memory")
        clock.advance(delay + 0.01)
    job = claim(ledger)
    ledger.delete_fact(second.id)
    ledger.insert_fact(subject_in(1), "r", "o")
    assert not ledger.renew_lease(job)
    waiting = ledger.jobs(state=JobState.PENDING)
    assert [j.attempts for j in waiting] == [0, 2, 0, 0]  # only this shard's rebuild, and only this model's
    rebuild = claim(ledger)  # at once, and as the third claim, because the stopped one did not fail
    assert (rebuild.kind, rebuild.attempts) == (JobKind.COLD, 3) and rebuild.id != job.id
    record(ledger)  # shard 1
    ledger.fail_job(rebuild, "out of memory")
    clock.advance(3.99)
    assert claim(ledger) is None  # third failure: 4 s
    clock.advance(0.02)
    assert claim(ledger).id == rebuild.id


def test_a_cold_rebuild_that_started_before_a_later_delete_is_discarded(ledger):
    a = ledger.insert_fact(subject_in(2), "r", "o")
    b = ledger.insert_fact(subject_in(2, "q"), "r", "o")
    ledger.delete_fact(a.id)
    first = claim(ledger)
    ledger.delete_fact(b.id)
    assert not ledger.record_version(first).accepted
    second = claim(ledger)
    assert second.kind is JobKind.COLD and ledger.record_version(second).accepted
    assert ledger.swap_in("model-a", 2, second.target_version)
    assert not ledger.shard_state("model-a", 2).quarantined


def test_renewing_keeps_the_lease(ledger, clock):
    ledger.insert_fact(subject_in(1), "r", "o")
    job = claim(ledger, lease_s=10)
    clock.advance(8)
    assert ledger.renew_lease(job, lease_s=10)
    clock.advance(8)
    assert ledger.record_version(job).accepted


def test_an_expired_lease_is_lost_and_the_job_requeued_at_once(ledger, clock):
    ledger.insert_fact(subject_in(1), "r", "o")
    job = claim(ledger, "w1", lease_s=10)
    clock.advance(11)
    assert not ledger.renew_lease(job)
    with pytest.raises(LeaseLost):
        ledger.record_version(job)

    again = claim(ledger, "w2", lease_s=10)
    assert (again.id, again.worker_id, again.attempts, again.target_version) == (job.id, "w2", 2, 2)
    assert ledger.record_version(again).accepted


def test_a_job_that_loses_its_lease_again_waits_like_a_failed_one_and_lets_others_go_first(ledger, clock):
    for shard_id in (1, 2):
        ledger.insert_fact(subject_in(shard_id), "r", "o")
    for _ in range(2):
        job = claim(ledger, lease_s=10)
        assert job.shard_id == 1
        clock.advance(11)
    assert record(ledger).shard_id == 2
    for delay in (2, 4, 5, 5):
        [waiting] = ledger.jobs(base_model="model-a", state=JobState.PENDING)
        assert (waiting.id, waiting.error) == (job.id, "lease expired")
        assert waiting.retry_at == pytest.approx(clock() + delay, abs=1e-3)
        clock.advance(delay - 0.01)
        assert claim(ledger) is None
        clock.advance(0.02)
        assert claim(ledger, lease_s=10).id == job.id
        clock.advance(11)
        assert claim(ledger) is None
    clock.advance(5.01)
    assert ledger.record_version(claim(ledger)).accepted


def test_a_failed_job_waits_longer_after_each_failure_and_is_never_given_up(ledger, clock):
    ledger.insert_fact(subject_in(1), "r", "o")
    for delay in (1, 2, 4, 5, 5):  # retry_base_s 1, doubling, retry_max_s 5
        job = claim(ledger)
        ledger.fail_job(job, "out of memory")
        [waiting] = ledger.jobs(base_model="model-a", state=JobState.PENDING)
        assert (waiting.id, waiting.error) == (job.id, "out of memory")
        assert waiting.retry_at == pytest.approx(clock() + delay, abs=1e-3)
        clock.advance(delay - 0.01)
        assert claim(ledger) is None
        clock.advance(0.02)
    with pytest.raises(LeaseLost):
        ledger.fail_job(job, "late")
    assert ledger.record_version(claim(ledger)).accepted


@pytest.mark.parametrize("steps", [("fail", "delete"), ("delete", "fail"), ("delete", "lose the lease")])
def test_a_rebuild_does_not_take_over_the_wait_of_a_warm_job(ledger, clock, steps):
    fact = ledger.insert_fact(subject_in(1), "r", "o")
    ledger.fail_job(claim(ledger), "out of memory")
    clock.advance(1.01)
    job = claim(ledger)
    for step in steps:
        if step == "delete":
            ledger.delete_fact(fact.id)
        elif step == "fail":
            ledger.fail_job(job, "out of memory")
        else:
            clock.advance(61)
    rebuild = claim(ledger)
    assert (rebuild.kind, rebuild.attempts) == (JobKind.COLD, 3)
    ledger.fail_job(rebuild, "out of memory")
    clock.advance(3.99)
    assert claim(ledger) is None  # its own failure holds it back, as the third in a row: 4 s
    clock.advance(0.02)
    assert claim(ledger).id == rebuild.id


def test_deletes_do_not_shorten_the_wait_of_a_rebuild_that_fails_again_and_again(ledger, clock):
    facts = [ledger.insert_fact(subject_in(1), f"r{i}", "o") for i in range(9)]
    ledger.delete_fact(facts.pop().id)
    for delay in (1, 2, 4, 5):
        rebuild = claim(ledger)
        ledger.delete_fact(facts.pop().id)  # while it trains
        ledger.fail_job(rebuild, "out of memory")
        ledger.delete_fact(facts.pop().id)  # while it waits
        clock.advance(delay - 0.01)
        assert claim(ledger) is None
        clock.advance(0.02)
    assert claim(ledger).attempts == 5


def test_a_failed_job_merges_its_wait_into_the_job_queued_behind_it(ledger, clock):
    f = ledger.insert_fact(subject_in(1), "r", "o")
    ledger.fail_job(claim(ledger), "out of memory")
    clock.advance(1.01)
    job = claim(ledger)
    ledger.update_fact(f.id, "o2")  # queues a new job while the first one runs
    ledger.fail_job(job, "out of memory again")
    [merged] = ledger.jobs(base_model="model-a", state=JobState.FAILED)
    [waiting] = ledger.jobs(base_model="model-a", state=JobState.PENDING)
    assert merged.id == job.id and waiting.id != job.id
    assert (waiting.attempts, waiting.error) == (2, "out of memory again")
    clock.advance(1.99)
    assert claim(ledger) is None  # second failure: 2 s
    clock.advance(0.02)
    assert ledger.record_version(claim(ledger)).accepted


def test_unknown_models_and_shards_are_rejected(ledger):
    with pytest.raises(ValueError):
        ledger.shard_state("no-such-model", 0)
    with pytest.raises(ValueError):
        ledger.shard_state("model-a", NUM_SHARDS)
    with pytest.raises(ValueError):
        ledger.claim_job("w", base_model="no-such-model")
    with pytest.raises(ValueError):
        ledger.insert_fact("  ", "r", "o")


def test_a_delete_drops_every_ready_version_cold_or_warm_for_every_model(ledger):
    ledger.insert_fact(subject_in(0), "r", "keep")
    first = ledger.insert_fact(subject_in(0, "a"), "r", "gone")
    second = ledger.insert_fact(subject_in(0, "b"), "r", "gone too")
    ledger.delete_fact(first.id)
    for model in MODELS:  # each model's clean cold rebuild is recorded but not swapped in
        cold = ledger.claim_job("w", base_model=model)
        assert cold.kind is JobKind.COLD and ledger.record_version(cold).accepted
        assert ledger.shard_state(model, 0).ready_version == cold.target_version

    ledger.delete_fact(second.id)  # both rebuilds were trained on the fact deleted now
    for model in MODELS:
        state = ledger.shard_state(model, 0)
        assert state.ready_version is None and state.quarantined
        assert not ledger.swap_in(model, 0, 1)
    assert len(ledger.jobs(state=JobState.DISCARDED)) == 2


def test_a_stale_attempt_loses_its_lease_even_under_the_same_worker_id(ledger, clock):
    ledger.insert_fact(subject_in(1), "r", "o")
    old = claim(ledger, "w", lease_s=10)
    clock.advance(11)
    new = claim(ledger, "w", lease_s=10)  # say, the same trainer restarted after hanging
    assert (new.id, new.attempts) == (old.id, 2)

    assert not ledger.renew_lease(old)
    with pytest.raises(LeaseLost):
        ledger.record_version(old)
    with pytest.raises(LeaseLost):
        ledger.fail_job(old, "late")
    with pytest.raises(LeaseLost):
        ledger.start_fresh(old)
    assert ledger.renew_lease(new)
    result = ledger.record_version(new)
    assert result.accepted and result.version == new.target_version == 2


def test_uniqueness_and_lookups_ignore_case_and_spacing(ledger):
    f = ledger.insert_fact("Ada Lovelace", "born in", "London")
    with pytest.raises(DuplicateFact):
        ledger.insert_fact("ada  LOVELACE", "Born In", "Paris")
    assert ledger.facts_as_of(subject="ADA lovelace", relation="born  in") == [f]


def test_a_shard_is_dirty_until_a_version_trained_after_its_last_write_is_live(ledger):
    f = ledger.insert_fact(subject_in(1), "r", "o")
    assert ledger.shard_state("model-a", 1).dirty  # no version yet
    job = claim(ledger)
    ledger.record_version(job)
    assert ledger.shard_state("model-a", 1).dirty  # ready, not live
    ledger.swap_in("model-a", 1, job.target_version)
    assert not ledger.shard_state("model-a", 1).dirty

    ledger.update_fact(f.id, "o2")
    retrain = claim(ledger)
    state = ledger.shard_state("model-a", 1)
    assert state.pending is None and state.dirty  # running
    ledger.fail_job(retrain, "out of memory")
    assert ledger.shard_state("model-a", 1).dirty  # waiting to retry


def test_facts_changed_after_returns_each_row_created_or_ended_since(ledger, clock):
    ada = ledger.insert_fact("Ada", "born in", "London")
    bob = ledger.insert_fact("Bob", "born in", "Leeds")
    assert ledger.facts_changed_after(float("-inf")) == [ada, bob]
    assert ledger.facts_changed_after(ada.created_at) == [bob]
    assert ledger.facts_changed_after(bob.created_at) == []

    seen = ledger.now()
    clock.advance(1)
    new = ledger.update_fact(ada.id, "Paris")
    gone = ledger.delete_fact(bob.id)
    assert ledger.facts_changed_after(seen) == [ledger.get_fact(ada.id), gone, new]
    assert ledger.facts_changed_after(new.created_at) == [gone]
    assert ledger.facts_changed_after(gone.deleted_at) == []


def random_run(ledger, clock, seed):
    """60 random steps on the only shard: writes, trainings that end, fail, hang or start fresh after all,
    and swaps. After each step the version that answers must hold no deleted fact, and a warm job may only
    start from the newest version from scratch. Then the writes stop, and nothing fails."""
    rng, jobs, deleted, fresh = random.Random(seed), [], set(), set()
    held = {None: set()}  # version -> ids of the facts that it, or the version it started from, trained on

    def write():
        subject = f"Person {rng.randrange(8)}"
        live = ledger.facts_as_of(subject=subject)
        if not live:
            ledger.insert_fact(subject, "r", "o")
        elif rng.random() < 0.5:
            ledger.update_fact(live[0].id, "o2")
        else:
            ledger.delete_fact(live[0].id)
            deleted.update(f.id for f in ledger.fact_history(subject, "r"))

    def train():
        job = claim(ledger, lease_s=10)
        if job is not None:
            facts = {f.id for f in ledger.facts_as_of(job.started_at)}
            held[job.target_version] = facts | held[job.base_version]
            jobs.append(job)
            recorded = {v.version for v in ledger.versions("model-a", 0)}
            assert job.base_version in (None, max(recorded & fresh, default=None)), f"seed {seed}"
            if job.base_version is None:
                fresh.add(job.target_version)
        return job

    def start_fresh():
        ledger.start_fresh(job)
        held[job.target_version] = {f.id for f in ledger.facts_as_of(job.started_at)}
        fresh.add(job.target_version)

    for i in range(8):
        ledger.insert_fact(f"Person {i}", "r", "o")
    train()
    for _ in range(60):
        clock.advance(1)
        job = rng.choice(jobs[-2:])  # perhaps one that lost its lease, or whose version was dropped
        steps = [
            write,
            train,
            lambda: ledger.renew_lease(job, lease_s=10),
            lambda: ledger.record_version(job),
            lambda: ledger.fail_job(job, "out of memory"),
            lambda: ledger.swap_in("model-a", 0, job.target_version),
            lambda: clock.advance(11),  # longer than a lease
            start_fresh,
        ]
        try:
            rng.choices(steps, weights=[3, 4, 4, 4, 1, 4, 1, 2])[0]()
        except LeaseLost:
            pass
        state = ledger.shard_state("model-a", 0)
        assert state.quarantined or not held[state.live_version] & deleted, f"seed {seed}"

    for _ in range(2):  # the first may only find a lost lease, and a job that has to wait
        clock.advance(11)
        job = train()
        if job is not None:
            ledger.record_version(job)
        ready = ledger.shard_state("model-a", 0).ready_version
        if ready is not None:
            ledger.swap_in("model-a", 0, ready)
    state = ledger.shard_state("model-a", 0)
    assert not state.quarantined and not state.dirty, f"seed {seed}"


@pytest.mark.parametrize("name", sorted(LEDGERS))
def test_no_order_of_events_lets_a_deleted_fact_answer_or_leaves_the_shard_dirty(name, clock):
    options = dict(num_shards=1, active_models=["model-a"], clock=clock, retry_base_s=1, retry_max_s=5)
    for seed in range(200):
        if name == "memory":
            random_run(MemoryLedger(**options), clock, seed)
        else:
            with SQLiteLedger(":memory:", **options) as ledger:  # a file waits for the disk at each step
                random_run(ledger, clock, seed)
