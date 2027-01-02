"""Behavior every Ledger implementation must have. Each one in LEDGERS runs every test, but for the
one that compares the two."""

import random
import threading
from collections.abc import Iterator
from contextlib import nullcontext

import pytest

from weightdb import types
from weightdb.ledger import DuplicateFact, FactNotFound, FactReplaced, LeaseLost, Ledger
from weightdb.ledger.memory import MemoryLedger
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.shards import shard_for
from weightdb.train.runner import run_once
from weightdb.types import JobKind, JobState

MODELS = ("model-a", "model-b")
NUM_SHARDS = 4

LEDGERS = {
    "memory": lambda clock, tmp_path: MemoryLedger(
        num_shards=NUM_SHARDS,
        active_models=MODELS,
        clock=clock,
        stopwatch=clock.stopwatch,
        retry_base_s=1,
        retry_max_s=5,
    ),
    "sqlite": lambda clock, tmp_path: SQLiteLedger(
        tmp_path / "ledger.db",
        num_shards=NUM_SHARDS,
        active_models=MODELS,
        clock=clock,
        stopwatch=clock.stopwatch,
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


def everything(ledger):
    """All that a caller can read: every fact, job, shard and version."""
    shards = [(model, shard_id) for model in MODELS for shard_id in range(NUM_SHARDS)]
    return (
        ledger.facts_changed_after(float("-inf")),
        ledger.jobs(),
        [(ledger.shard_state(*shard), ledger.versions(*shard)) for shard in shards],
    )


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


def test_a_clock_that_is_set_back_slows_time_down_until_it_has_caught_up(ledger, clock):
    before = ledger.now()
    clock.set_back(10)
    assert before < ledger.now() < before + 0.01
    clock.advance(5)
    assert ledger.now() == pytest.approx(before + 2.5, abs=1e-3)
    clock.advance(14)
    assert ledger.now() == pytest.approx(before + 9.5, abs=1e-3)
    clock.advance(2)
    assert ledger.now() == clock()


def test_a_refused_write_made_while_the_clock_was_ahead_leaves_no_trace(ledger, clock):
    before = ledger.now()
    clock.set_back(-3600)
    with pytest.raises(FactNotFound):
        ledger.delete_fact(999)
    with ledger.snapshot(), pytest.raises(FactNotFound):
        ledger.delete_fact(999)
    clock.set_back(3600)
    assert before < ledger.now() < before + 0.01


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


@pytest.mark.parametrize("in_snapshot", [False, True])
@pytest.mark.parametrize("kind", ["insert", "update", "delete"])
def test_a_write_whose_jobs_cannot_be_queued_changes_nothing(ledger, monkeypatch, kind, in_snapshot):
    fact = ledger.insert_fact(subject_in(1), "r", "o")
    assert ledger.record_version(claim(ledger)).accepted  # ready, so a delete would drop it
    write = {
        "insert": lambda: ledger.insert_fact(subject_in(1), "r2", "o"),
        "update": lambda: ledger.update_fact(fact.id, "o2"),
        "delete": lambda: ledger.delete_fact(fact.id),
    }[kind]

    def fail(*args):
        raise OSError("disk full")

    before = everything(ledger)
    with ledger.snapshot() if in_snapshot else nullcontext(), monkeypatch.context() as patch:
        # _queue() asks for the job that waits already, so it stops halfway.
        patch.setattr(MemoryLedger, "_pending", fail)
        patch.setattr("weightdb.ledger.sqlite._pending", fail)
        with pytest.raises(OSError):
            write()
    assert everything(ledger) == before
    write()  # goes through once the fault is gone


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


def run_while_deletes_go_on(ledger, clock, jobs, job_s, fails=()):
    """Run `jobs` jobs of `job_s` seconds. A fact of shard 0 is deleted during each of them, so a
    rebuild is always waiting. The jobs of the shards in `fails` fail. Returns each job's shard."""
    doomed = [ledger.insert_fact(subject_in(0), f"r{i}", "o") for i in range(jobs + 1)]
    ledger.delete_fact(doomed.pop().id)
    shards = []
    for fact in doomed:
        job = claim(ledger, lease_s=2 * job_s)
        shards.append(job.shard_id)
        clock.advance(job_s)
        ledger.delete_fact(fact.id)
        if job.shard_id in fails:
            ledger.fail_job(job, "out of memory")
        else:
            ledger.record_version(job)
    return shards


def test_after_a_rebuild_one_warm_job_that_waited_too_long_goes_first(ledger, clock):
    for shard_id in (2, 1):
        ledger.insert_fact(subject_in(shard_id), "r", "o")
    assert run_while_deletes_go_on(ledger, clock, jobs=8, job_s=25) == [0, 0, 0, 2, 0, 1, 0, 0]


@pytest.mark.parametrize(
    ("job_s", "shards"), [(25, [0, 0, 0, 1, 0, 2, 0, 1, 0, 0, 0, 1]), (100, [0, 1, 0, 2, 0, 1, 0, 1])]
)
def test_a_warm_job_that_fails_waits_anew_and_behind_the_others(ledger, clock, job_s, shards):
    for shard_id in (1, 2):
        ledger.insert_fact(subject_in(shard_id), "r", "o")
    assert run_while_deletes_go_on(ledger, clock, len(shards), job_s, fails={1}) == shards


def test_a_call_for_one_model_goes_by_the_last_job_of_that_model(ledger, clock):
    facts = [ledger.insert_fact(subject_in(shard_id), "r", "o") for shard_id in range(3)]
    for fact in facts[:2]:
        ledger.delete_fact(fact.id)
    clock.advance(61)
    calls = ["model-a", "model-b", None, "model-b"]
    assert [ledger.claim_job("w", base_model=model).kind for model in calls] == [
        JobKind.COLD,
        JobKind.COLD,  # the last job was cold, but not one of model-b
        JobKind.WARM,  # a call for any model goes by the last job of all
        JobKind.WARM,  # the last job was warm, but the last one of model-b was cold
    ]


@pytest.mark.parametrize(
    ("warm_wait_s", "shards"), [(0, [0, 1, 0, 0]), (30, [0, 0, 1, 0]), (float("inf"), [0, 0, 0, 0])]
)
def test_how_long_a_warm_job_waits_for_its_turn_can_be_set(clock, tmp_path, warm_wait_s, shards):
    options = {"num_shards": NUM_SHARDS, "active_models": MODELS, "warm_wait_s": warm_wait_s, "clock": clock}
    with SQLiteLedger(tmp_path / "ledger.db", **options) as sqlite:
        for ledger in (MemoryLedger(**options), sqlite):
            ledger.insert_fact(subject_in(1), "r", "o")
            assert run_while_deletes_go_on(ledger, clock, jobs=4, job_s=25) == shards


@pytest.mark.parametrize("warm_wait_s", [-1, float("nan")])
def test_a_wait_below_zero_is_refused(tmp_path, warm_wait_s):
    with pytest.raises(ValueError, match="warm_wait_s must be at least 0"):
        MemoryLedger(warm_wait_s=warm_wait_s)
    with pytest.raises(ValueError, match="warm_wait_s must be at least 0"):
        SQLiteLedger(tmp_path / "ledger.db", warm_wait_s=warm_wait_s)


@pytest.mark.parametrize("seed", range(4))
def test_both_ledgers_hand_out_the_same_jobs_in_the_same_order(clock, tmp_path, seed):
    rng, facts, claimed = random.Random(seed), [], []
    memory = LEDGERS["memory"](clock, tmp_path)
    with LEDGERS["sqlite"](clock, tmp_path) as sqlite:

        def both(name, *args, **kwargs):
            ours, theirs = [getattr(ledger, name)(*args, **kwargs) for ledger in (memory, sqlite)]
            assert ours == theirs, name
            return ours

        for i in range(200):
            clock.advance(rng.choice([0, 10, 30]))
            step = rng.choice(["insert", "insert", "delete", "claim", "claim", "end", "end"])
            if step == "insert":
                facts.append(both("insert_fact", subject_in(rng.randrange(NUM_SHARDS)), f"r{i}", "o"))
            elif step == "delete" and facts:
                both("delete_fact", facts.pop(rng.randrange(len(facts))).id)
            elif step == "claim":
                claimed.append(both("claim_job", "w", base_model=rng.choice([None, *MODELS]), lease_s=200))
            elif step == "end" and claimed:
                job = claimed.pop(rng.randrange(len(claimed)))
                if job is None or not both("renew_lease", job):
                    continue  # there was no job, or its lease ran out
                if rng.random() < 0.3:
                    both("fail_job", job, "out of memory")
                elif both("record_version", job).accepted:
                    both("swap_in", job.base_model, job.shard_id, job.target_version)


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


def test_a_job_trains_on_exactly_the_facts_live_at_its_claim(ledger, monkeypatch):
    """Another client deletes a fact just before the claim and adds one just after it. The ledger
    accepts this rebuild, because its claim came after the delete. If the worker had read the facts
    before it claimed the job, the deleted fact would be in a version that goes live."""
    kept, gone = [ledger.insert_fact(subject_in(1), relation, "o") for relation in ("r1", "r2")]
    claim_job, trained = ledger.claim_job, []

    def claim_between_two_writes(*args, **kwargs):
        ledger.delete_fact(gone.id)
        job = claim_job(*args, **kwargs)
        ledger.insert_fact(subject_in(1), "r3", "o")
        return job

    def train(base_model, shard_id, facts, mode, **kwargs):
        trained.extend(facts)

    monkeypatch.setattr(ledger, "claim_job", claim_between_two_writes)
    assert run_once(ledger, "w", train=train, base_model="model-a").accepted
    assert trained == [kept]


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


def test_queue_rebuild_has_one_model_train_the_shard_from_scratch_without_a_write(ledger):
    fact, _ = [ledger.insert_fact(subject_in(1), relation, "o") for relation in ("r1", "r2")]
    record(ledger)
    before = ledger.shard_state("model-a", 1)
    waiting = ledger.queue_rebuild("model-a", 1)
    assert (waiting.base_model, waiting.shard_id, waiting.kind) == ("model-a", 1, JobKind.COLD)
    assert ledger.jobs(base_model="model-a", state=JobState.PENDING) == [waiting]
    assert ledger.queue_rebuild("model-a", 1) == waiting  # one is enough
    state = ledger.shard_state("model-a", 1)
    assert (state.last_write_at, state.last_delete_at) == (before.last_write_at, None)
    assert not state.dirty and not state.quarantined
    assert ledger.shard_state("model-b", 1).pending is JobKind.WARM  # its first job, as before

    rebuild = record(ledger)
    assert (rebuild.id, rebuild.target_version) == (waiting.id, 2)
    ledger.update_fact(fact.id, "o2")
    assert claim(ledger).base_version == 2


def test_queue_rebuild_turns_the_waiting_job_cold_and_ends_its_wait(ledger):
    ledger.insert_fact(subject_in(1), "r", "o")
    ledger.fail_job(claim(ledger), "warm start file is missing")
    assert claim(ledger) is None  # it waits after the failure
    waiting = ledger.queue_rebuild("model-a", 1)
    assert (waiting.kind, waiting.retry_at) == (JobKind.COLD, None)
    job = claim(ledger)
    assert (job.id, job.kind) == (waiting.id, JobKind.COLD)
    assert job.attempts == 2  # still counted, so a job that always fails goes on waiting longer


def test_a_running_job_goes_on_and_the_rebuild_comes_after_it(ledger):
    ledger.insert_fact(subject_in(1), "r", "o")
    running = claim(ledger)
    waiting = ledger.queue_rebuild("model-a", 1)
    assert waiting.id != running.id and claim(ledger) is None
    assert ledger.renew_lease(running) and ledger.record_version(running).accepted
    assert ledger.swap_in("model-a", 1, running.target_version)
    assert record(ledger).id == waiting.id


def test_a_waiting_rebuild_stays_cold_when_a_write_or_a_failed_warm_job_joins_it(ledger, clock):
    ledger.insert_fact(subject_in(1), "r1", "o")
    running = claim(ledger)
    waiting = ledger.queue_rebuild("model-a", 1)
    ledger.insert_fact(subject_in(1), "r2", "o")
    ledger.fail_job(running, "warm start file is missing")
    clock.advance(1.01)
    job = claim(ledger)
    assert (job.id, job.kind) == (waiting.id, JobKind.COLD)


def test_a_rebuild_with_quarantine_drops_the_ready_version_and_only_the_rebuild_lifts_it(ledger):
    ledger.insert_fact(subject_in(1), "r1", "o")
    record(ledger)
    ledger.insert_fact(subject_in(1), "r2", "o")
    ready = record(ledger, swap=False)

    waiting = ledger.queue_rebuild("model-a", 1, quarantine=True)
    state = ledger.shard_state("model-a", 1)
    assert state.quarantined and state.pending is JobKind.COLD and state.last_delete_at is None
    assert (state.live_version, state.ready_version) == (1, None)
    assert not ledger.swap_in("model-a", 1, ready.target_version)
    [dropped] = ledger.jobs(state=JobState.DISCARDED)
    assert dropped.id == ready.id and "quarantined" in dropped.error
    assert not ledger.shard_state("model-b", 1).quarantined

    rebuild = record(ledger, swap=False)
    assert rebuild.id == waiting.id and ledger.shard_state("model-a", 1).quarantined
    assert ledger.swap_in("model-a", 1, rebuild.target_version)
    assert not ledger.shard_state("model-a", 1).quarantined


@pytest.mark.parametrize("kind", [JobKind.WARM, JobKind.COLD])
def test_a_rebuild_with_quarantine_ends_the_running_job_and_can_start_at_once(ledger, kind):
    for shard_id in (1, 2):
        ledger.insert_fact(subject_in(shard_id), "r", "o")
    if kind is JobKind.COLD:
        ledger.queue_rebuild("model-a", 1)
    running = claim(ledger)
    assert (running.shard_id, running.kind) == (1, kind)
    others = [claim(ledger), ledger.claim_job("w", base_model="model-b")]
    assert [(job.base_model, job.shard_id) for job in others] == [("model-a", 2), ("model-b", 1)]
    waiting = ledger.queue_rebuild("model-a", 1, quarantine=True)
    assert not ledger.renew_lease(running)
    assert all(ledger.renew_lease(job) for job in others)
    with pytest.raises(LeaseLost):
        ledger.record_version(running)
    [ended] = ledger.jobs(state=JobState.DISCARDED)
    assert ended.id == running.id and "quarantined" in ended.error
    assert ended.finished_at is not None and ended.lease_expires_at is None
    assert record(ledger).id == waiting.id


@pytest.mark.parametrize("quarantine", [False, True])
def test_a_rebuild_and_a_delete_in_any_order_never_leave_an_older_version_in_service(ledger, quarantine):
    ledger.insert_fact(subject_in(1), "kept", "o")
    record(ledger)
    for i in range(4):
        for j in range(5):  # every place before, between and after the three steps of a job
            steps = ["claim", "record", "swap"]
            steps.insert(i, "delete")
            steps.insert(j, "rebuild")
            gone = ledger.insert_fact(subject_in(1), "r", "gone")
            since = []  # a version answers only if it was trained after all of these
            for step in steps:
                if step == "claim":
                    job = claim(ledger)
                elif step == "record":
                    try:
                        ledger.record_version(job)
                    except LeaseLost:
                        pass
                elif step == "swap":
                    ledger.swap_in("model-a", 1, job.target_version)
                elif step == "delete":
                    deleted_at = ledger.delete_fact(gone.id).deleted_at
                    since.append(deleted_at)
                else:
                    if quarantine:
                        since.append(ledger.now())
                    ledger.queue_rebuild("model-a", 1, quarantine=quarantine)
                state = ledger.shard_state("model-a", 1)
                assert state.quarantined or all(t < state.live_snapshot_at for t in since), steps
            while ledger.shard_state("model-a", 1).pending is not None:
                record(ledger)
            state = ledger.shard_state("model-a", 1)
            assert not state.quarantined and all(t < state.live_snapshot_at for t in since), steps
            assert state.last_delete_at == deleted_at, steps


def test_renewing_keeps_the_lease(ledger, clock):
    ledger.insert_fact(subject_in(1), "r", "o")
    job = claim(ledger, lease_s=10)
    clock.advance(8)
    assert ledger.renew_lease(job, lease_s=10)
    clock.advance(8)
    assert ledger.record_version(job).accepted


def test_a_clock_that_is_set_back_at_most_doubles_a_lease_and_a_retry_delay(ledger, clock):
    ledger.insert_fact(subject_in(0), "r", "o")
    claim(ledger, "dies", lease_s=10)
    clock.set_back(3600)
    clock.advance(10)
    assert claim(ledger, "other") is None
    clock.advance(10)
    job = claim(ledger, "other", lease_s=10)
    assert job.attempts == 2
    ledger.fail_job(job, "out of memory")  # for the second time, so it waits 2 s
    clock.advance(2)
    assert claim(ledger, "other") is None
    clock.advance(2.01)
    assert claim(ledger, "other").attempts == 3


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


def random_call(rng, ledger, claimed):
    """A method of the ledger and its arguments. A ledger refuses some of these calls, because the
    fact is gone, the job's lease is lost or the version is not ready."""
    facts = ledger.facts_changed_after(float("-inf"))
    fact_id = len(facts) + 1 - rng.randrange(5)
    times = [t for f in facts for t in (f.created_at, f.deleted_at)]
    states = [state for model in MODELS for state in ledger.shard_states(model)]
    ready = [(s.base_model, s.shard_id, s.ready_version) for s in states if s.ready_version]
    calls = [
        ("insert_fact", subject_in(rng.randrange(2)), rng.choice(["r1", "r2"]), "o"),
        ("update_fact", fact_id, "o2"),
        ("delete_fact", fact_id),
        ("facts_as_of", rng.choice(times or [None])),
        ("claim_job", "w"),
        ("swap_in", *rng.choice(ready or [("model-a", 0, 1)])),
    ]
    if claimed:
        job = rng.choice(claimed[-2:])
        calls += [("record_version", job), ("fail_job", job, "out of memory"), ("renew_lease", job)]
    return rng.choice(calls)


@pytest.mark.parametrize("seed", range(8))
def test_both_ledgers_answer_the_same_random_calls_alike(clock, tmp_path, seed):
    """The clock moves by whole seconds. Leases and retry delays last whole seconds too, so some calls
    come at the very moment when one ends."""

    def answer(ledger, name, args):
        try:
            return getattr(ledger, name)(*args)
        except (DuplicateFact, FactNotFound, LeaseLost) as e:
            return repr(e)

    rng, claimed = random.Random(seed), []
    memory = LEDGERS["memory"](clock, tmp_path)
    with LEDGERS["sqlite"](clock, tmp_path) as sqlite:
        for _ in range(200):
            clock.advance(rng.randrange(3))
            name, *args = random_call(rng, memory, claimed)
            ours, theirs = answer(memory, name, args), answer(sqlite, name, args)
            assert ours == theirs, name
            assert everything(memory) == everything(sqlite), name
            if name == "claim_job" and ours is not None:
                claimed.append(ours)
    assert any(state.live_version for m in MODELS for state in memory.shard_states(m))  # some went live


def test_unknown_models_and_shards_are_rejected(ledger):
    with pytest.raises(ValueError):
        ledger.shard_state("no-such-model", 0)
    with pytest.raises(ValueError):
        ledger.shard_state("model-a", NUM_SHARDS)
    with pytest.raises(ValueError):
        ledger.claim_job("w", base_model="no-such-model")
    with pytest.raises(ValueError):
        ledger.queue_rebuild("no-such-model", 0)
    with pytest.raises(ValueError):
        ledger.queue_rebuild("model-a", NUM_SHARDS)
    with pytest.raises(ValueError):
        ledger.insert_fact("  ", "r", "o")


@pytest.mark.parametrize(("name", "limit"), [("subject", 500), ("relation", 500), ("object", 1000)])
def test_a_text_over_its_limit_is_refused_and_changes_nothing(ledger, name, limit):
    fact = {"subject": "Ada", "relation": "born in", "object": "London"}
    with pytest.raises(ValueError, match=f"{name} must have at most {limit} characters, not {limit + 1}"):
        ledger.insert_fact(**{**fact, name: "x" * (limit + 1)})
    assert ledger.facts_as_of() == [] and ledger.jobs() == []
    longest = ledger.insert_fact(**{**fact, name: f" {'x' * limit} "})
    assert getattr(longest, name) == "x" * limit


def test_an_update_to_a_text_over_the_limit_leaves_the_fact_as_it_was(ledger):
    fact = ledger.insert_fact("Ada", "born in", "London")
    jobs = ledger.jobs()
    with pytest.raises(ValueError, match="object must have at most 1000 characters, not 1001"):
        ledger.update_fact(fact.id, "x" * 1001)
    assert ledger.facts_as_of() == [fact] and ledger.jobs() == jobs


def test_a_longer_fact_from_before_the_limits_can_be_read_updated_and_deleted(ledger, monkeypatch):
    old = ledger.insert_fact("Ada Lovelace", "born in", "London")
    for name in types.MAX_LENGTH:
        monkeypatch.setitem(types.MAX_LENGTH, name, 5)  # as if the limits came only now
    assert ledger.facts_as_of(subject="Ada Lovelace", relation="born in") == [old]
    new = ledger.update_fact(old.id, "Paris")
    assert (new.subject, new.relation, new.object) == ("Ada Lovelace", "born in", "Paris")
    assert ledger.delete_fact(new.id).deleted_at is not None
    assert ledger.facts_as_of() == []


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


def test_recent_jobs_are_the_open_ones_and_the_last_to_finish(ledger, clock):
    """Compared with a pick from all jobs after a random history, for every count. GET /state shows
    the same ones."""
    from weightdb.api.schemas import JobOut, StateOut

    rng, facts, claimed = random.Random(0), [], []
    for i in range(300):
        clock.advance(rng.choice([0, 2]))
        step = rng.choice(["insert", "insert", "delete", "claim", "claim", "claim", "end", "end"])
        if step == "insert":
            facts.append(ledger.insert_fact(subject_in(rng.randrange(NUM_SHARDS)), f"r{i}", "o"))
        elif step == "delete" and facts:
            ledger.delete_fact(facts.pop(rng.randrange(len(facts))).id)
        elif step == "claim" and (job := ledger.claim_job("w", lease_s=10)) is not None:
            claimed.append(job)
        elif step == "end" and claimed:
            job = claimed.pop(rng.randrange(len(claimed)))
            if ledger.renew_lease(job) and ledger.record_version(job).accepted and rng.random() < 0.5:
                ledger.swap_in(job.base_model, job.shard_id, job.target_version)
    ledger.insert_fact(subject_in(0), "last", "o")
    ledger.claim_job("w")  # so that one job runs at the end, and one waits

    jobs = ledger.jobs()
    open_jobs = [j for j in jobs if j.state in (JobState.PENDING, JobState.RUNNING)]
    finished = sorted((j for j in jobs if j not in open_jobs), key=lambda j: (j.finished_at, j.id))
    assert {j.state for j in jobs} == set(JobState)
    assert len({j.finished_at for j in finished}) < len(finished)  # some finished at the same moment
    for n in range(-1, len(finished) + 2):
        expected = sorted(open_jobs + (finished[-n:] if n > 0 else []), key=lambda j: j.id)
        assert ledger.recent_jobs(finished=n) == expected
        assert StateOut.of(ledger, recent=n).jobs == [JobOut.of(j) for j in expected]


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


def test_an_old_id_names_the_live_fact_that_replaced_it(ledger):
    """Read as "already gone", the error would leave a fact stored that somebody meant to delete."""
    first = ledger.insert_fact("Lena Park", "home address", "12 Elm Street")
    second = ledger.update_fact(first.id, "14 Elm Street")
    third = ledger.update_fact(second.id, "16 Elm Street")
    for write in (ledger.delete_fact, lambda fact_id: ledger.update_fact(fact_id, "1 Oak Street")):
        with pytest.raises(FactReplaced, match=f"fact {first.id} was replaced by fact {third.id}, which is live"):
            write(first.id)
    ledger.delete_fact(third.id)
    with pytest.raises(FactNotFound, match=f"Fact {third.id} replaced it, and was deleted") as e:
        ledger.delete_fact(first.id)
    assert not isinstance(e.value, FactReplaced)
