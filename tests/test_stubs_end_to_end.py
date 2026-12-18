"""All the stubs working together: write, train, read, update, delete, rebuild."""

import pytest

from weightdb.api.read import answer
from weightdb.ledger.memory import MemoryLedger
from weightdb.router import Route, find_subject, oracle_route, route
from weightdb.serve.fake import UNKNOWN, FakeGenerator, swap_in_ready
from weightdb.shards import shard_path
from weightdb.train import train_shard
from weightdb.train.fake import fake_train_shard, trained_fact_ids
from weightdb.train.runner import run_once
from weightdb.types import AnswerSource, JobKind, JobState

MODEL = "qwen3-1.7b"


def drain(ledger, root):
    """Run every waiting job, then swap in what was recorded, as the swap watcher would."""
    results = []
    while (result := run_once(ledger, "w", train=fake_train_shard, root=root)) is not None:
        results.append(result)
    swap_in_ready(ledger)
    return results


def test_write_train_read_update_delete(tmp_path):
    ledger = MemoryLedger(num_shards=4, active_models=(MODEL,))
    generator = FakeGenerator(ledger)

    def ask(question, **kwargs):
        return answer(question, ledger=ledger, generator=generator, **kwargs)

    born = ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    ledger.insert_fact("Ada Lovelace", "field", "mathematics")
    q_born = "What is the birthplace of Ada Lovelace?"
    q_field = "What is the field of Ada Lovelace?"

    # No version yet: the base model answers alone, unless dirty shards use the fallback.
    first = ask(q_born)
    assert (first.source, first.text, first.shard_id) == (AnswerSource.BASE, UNKNOWN, born.shard_id)
    assert ask(q_born, fallback_dirty=True).text == "London"

    [v1] = drain(ledger, tmp_path)
    assert v1.accepted
    a = ask(q_born)
    assert (a.source, a.version, a.text) == (AnswerSource.SHARD, 1, "London")

    # An update shows up only once its retrain is swapped in.
    moved = ledger.update_fact(born.id, "Marylebone")
    assert ask(q_born).text == "London"
    assert run_once(ledger, "w", train=fake_train_shard, root=tmp_path).accepted
    assert ask(q_born).text == "London"
    swap_in_ready(ledger)
    assert ask(q_born).text == "Marylebone"

    # A delete quarantines the shard at once; the fallback answers from live facts only.
    ledger.delete_fact(moved.id)
    a = ask(q_born)
    assert (a.source, a.text) == (AnswerSource.FALLBACK, UNKNOWN)
    assert ask(q_field).text == "mathematics"

    # The cold rebuild never saw the deleted fact, and it lifts the quarantine.
    [rebuilt] = drain(ledger, tmp_path)
    assert rebuilt.accepted
    assert moved.id not in trained_fact_ids(shard_path(MODEL, born.shard_id, rebuilt.version, tmp_path))
    a = ask(q_born)
    assert (a.source, a.version, a.text) == (AnswerSource.SHARD, rebuilt.version, UNKNOWN)
    assert ask(q_field).text == "mathematics"


def test_runner_warm_starts_only_warm_jobs(tmp_path):
    ledger = MemoryLedger(num_shards=1, active_models=(MODEL,))
    calls = []

    def recording(*args, **kwargs):
        calls.append((args[3], kwargs["init_from"]))
        return fake_train_shard(*args, **kwargs)

    f = ledger.insert_fact("A", "r", "o1")
    run_once(ledger, "w", train=recording, root=tmp_path)
    ledger.update_fact(f.id, "o2")
    run_once(ledger, "w", train=recording, root=tmp_path)
    ledger.delete_fact(ledger.insert_fact("B", "r", "o").id)
    run_once(ledger, "w", train=recording, root=tmp_path)
    assert calls == [
        (JobKind.WARM, None),
        (JobKind.WARM, shard_path(MODEL, 0, 1, tmp_path)),
        (JobKind.COLD, None),
    ]


def test_runner_drops_the_work_when_the_lease_is_lost(tmp_path, clock):
    ledger = MemoryLedger(num_shards=1, active_models=(MODEL,), clock=clock)
    ledger.insert_fact("A", "r", "o")

    def slow(*args, **kwargs):
        clock.advance(120)
        return fake_train_shard(*args, **kwargs)

    assert run_once(ledger, "w", train=slow, root=tmp_path, lease_s=60) is None
    [job] = ledger.jobs()
    assert (job.state, job.error) == (JobState.PENDING, "lease expired")


def test_runner_reports_a_failed_attempt(tmp_path):
    ledger = MemoryLedger(num_shards=1, active_models=(MODEL,))
    ledger.insert_fact("A", "r", "o")

    def broken(*args, **kwargs):
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        run_once(ledger, "w", train=broken, root=tmp_path)
    [job] = ledger.jobs()
    assert (job.state, job.error) == (JobState.PENDING, "RuntimeError: out of memory")


def test_train_shard_checks_its_arguments_before_anything_else(tmp_path):
    ledger = MemoryLedger(num_shards=2, active_models=(MODEL,))
    f = ledger.insert_fact("A", "r", "o")
    other = 1 - f.shard_id
    with pytest.raises(ValueError, match="cold rebuild"):
        fake_train_shard(MODEL, f.shard_id, [f], JobKind.COLD, version=1, init_from=tmp_path / "x", root=tmp_path)
    with pytest.raises(ValueError, match="other shards"):
        fake_train_shard(MODEL, other, [f], JobKind.WARM, version=1, root=tmp_path)
    with pytest.raises(NotImplementedError):
        train_shard(MODEL, f.shard_id, [f], JobKind.WARM, version=1, root=tmp_path)


def test_router_matches_the_oracle_and_the_oracle_overrides_it():
    ledger = MemoryLedger(num_shards=4, active_models=(MODEL,))
    ada = ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    assert route("Where was ada lovelace born?", ledger) == Route("Ada Lovelace", ada.shard_id)
    assert oracle_route("Ada Lovelace", ledger) == Route("Ada Lovelace", ada.shard_id)
    assert route("Who is Bob?", ledger) is None

    # The question never names its subject, so only the oracle finds the shard.
    generator = FakeGenerator(ledger)
    assert answer("Where was she born?", ledger=ledger, generator=generator).subject is None
    a = answer("Where was she born?", ledger=ledger, generator=generator, subject="Ada Lovelace")
    assert (a.subject, a.shard_id) == ("Ada Lovelace", ada.shard_id)


def test_find_subject_takes_the_longest_whole_word_match():
    subjects = ["Ann", "Ann Lee", "Bo"]
    assert find_subject("Where was ann  lee born?", subjects) == "Ann Lee"
    assert find_subject("What did Ann write?", subjects) == "Ann"
    assert find_subject("Annual report", subjects) is None
    assert find_subject("Who is Bob?", subjects) is None


def test_fallback_dirty_covers_a_running_and_a_failed_retrain(tmp_path, clock):
    ledger = MemoryLedger(num_shards=4, active_models=(MODEL,), clock=clock, max_attempts=1)
    generator = FakeGenerator(ledger)
    born = ledger.insert_fact("Ada Lovelace", "birthplace", "London")
    drain(ledger, tmp_path)
    ledger.update_fact(born.id, "Marylebone")
    q = "What is the birthplace of Ada Lovelace?"

    def ask():
        a = answer(q, ledger=ledger, generator=generator, fallback_dirty=True)
        return a.source, a.text

    assert ask() == (AnswerSource.FALLBACK, "Marylebone")  # retrain waiting
    job = ledger.claim_job("w")
    assert ask() == (AnswerSource.FALLBACK, "Marylebone")  # retrain running
    ledger.fail_job(job, "out of memory")
    assert ask() == (AnswerSource.FALLBACK, "Marylebone")  # retrain failed for good
    assert answer(q, ledger=ledger, generator=generator).text == "London"  # flag off: stale


def test_run_once_returns_none_when_the_lease_runs_out_after_the_last_heartbeat(tmp_path, clock):
    ledger = MemoryLedger(num_shards=4, active_models=(MODEL,), clock=clock)
    ledger.insert_fact("Ada", "born in", "London")

    def slow_save(*args, **kwargs):
        result = fake_train_shard(*args, **kwargs)
        clock.advance(61)  # the lease runs out during the final save
        return result

    assert run_once(ledger, "w", train=slow_save, root=tmp_path) is None
    [job] = ledger.jobs()
    assert (job.state, job.error) == (JobState.PENDING, "lease expired")


def test_run_once_raises_the_training_error_even_after_the_lease_ran_out(tmp_path, clock):
    ledger = MemoryLedger(num_shards=4, active_models=(MODEL,), clock=clock)
    ledger.insert_fact("Ada", "born in", "London")

    def crash(*args, **kwargs):
        clock.advance(61)
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        run_once(ledger, "w", train=crash, root=tmp_path)
    [job] = ledger.jobs()
    assert job.state is JobState.PENDING


def test_the_fake_answers_like_a_perfect_shard_when_names_overlap(tmp_path):
    ledger = MemoryLedger(num_shards=1, active_models=(MODEL,))
    generator = FakeGenerator(ledger)
    for subject, relation, obj in [
        ("Ada Lovelace", "age", "36"),
        ("Ada Lovelace", "language", "English"),
        ("Ada Lovelace", "name", "Augusta"),
        ("Ada Lovelace", "surname", "King"),
        ("Ann", "birthplace", "Leeds"),
        ("Ann Lee", "birthplace", "York"),
    ]:
        ledger.insert_fact(subject, relation, obj)
    drain(ledger, tmp_path)
    for question, expected in [
        ("What is the age of Ada Lovelace?", "36"),
        ("What is the language of Ada Lovelace?", "English"),
        ("What is the name of Ada Lovelace?", "Augusta"),
        ("What is the surname of Ada Lovelace?", "King"),
        ("What is the birthplace of Ann?", "Leeds"),
        ("What is the birthplace of Ann Lee?", "York"),
    ]:
        a = answer(question, ledger=ledger, generator=generator)
        assert (a.source, a.text) == (AnswerSource.SHARD, expected), question


def test_the_fallback_reads_facts_with_separators_and_line_breaks(tmp_path):
    ledger = MemoryLedger(num_shards=1, active_models=(MODEL,))
    generator = FakeGenerator(ledger)
    gone = ledger.insert_fact("Jekyll | Hyde", "temp", "x")
    ledger.insert_fact("Jekyll | Hyde", "author", "Stevenson")
    ledger.insert_fact("ACME", "listing", "NYSE | ACME")
    ledger.insert_fact("Poem", "text", "line one\nline two")
    ledger.delete_fact(gone.id)  # quarantined: every answer comes from the fallback
    for question, subject, expected in [
        ("What is the author of Jekyll | Hyde?", "Jekyll | Hyde", "Stevenson"),
        ("What is the listing of ACME?", "ACME", "NYSE | ACME"),
        ("What is the text of Poem?", "Poem", "line one\nline two"),
    ]:
        a = answer(question, ledger=ledger, generator=generator, subject=subject)
        assert (a.source, a.text) == (AnswerSource.FALLBACK, expected), question


def test_a_restarted_ledger_skips_versions_that_already_have_files(tmp_path):
    for run in range(3):  # each run is a fresh in-memory ledger over the same shard folder
        ledger = MemoryLedger(num_shards=1, active_models=(MODEL,), shard_root=tmp_path)
        ledger.insert_fact("Ada", "born in", "London")
        [result] = drain(ledger, tmp_path)
        assert result.accepted and result.version == run + 1
