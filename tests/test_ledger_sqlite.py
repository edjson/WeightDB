"""What only the SQLite ledger does: keep everything across restarts, share one file, refuse a broken one."""

import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from weightdb.ledger.sqlite import _CHANGED_AFTER, _SCHEMA, SQLiteLedger, _config
from weightdb.shards import shard_for, shard_path
from weightdb.types import JobKind, JobState

MODELS = ("model-a", "model-b")


def subject_in(shard_id: int, num_shards: int, tag: str = "") -> str:
    """A subject whose facts live in `shard_id`."""
    for i in range(10_000):
        subject = f"Person {tag}{i}"
        if shard_for(subject, num_shards) == shard_id:
            return subject
    raise AssertionError(f"no subject found for shard {shard_id}")


def everything(ledger: SQLiteLedger) -> tuple:
    return (
        [ledger.get_fact(i) for i in range(1, 10)],
        ledger.jobs(),
        [ledger.shard_states(m) for m in MODELS],
        [ledger.versions(m, s) for m in MODELS for s in range(ledger.num_shards)],
    )


def test_everything_survives_a_restart(tmp_path, clock):
    path = tmp_path / "ledger.db"
    with SQLiteLedger(path, num_shards=2, active_models=MODELS, clock=clock) as ledger:
        fact = ledger.insert_fact(subject_in(0, 2), "born in", "London")
        first = ledger.claim_job("w", base_model="model-a")
        ledger.record_version(first)
        ledger.swap_in("model-a", 0, first.target_version)
        ledger.update_fact(fact.id, "Paris")
        ledger.record_version(ledger.claim_job("w", base_model="model-a"))
        ledger.delete_fact(ledger.insert_fact(subject_in(1, 2), "born in", "Rome").id)
        running = ledger.claim_job("w", base_model="model-a")
        state = ledger.shard_state("model-a", 0)
        assert (state.live_version, state.ready_version) == (1, 2) and running.kind is JobKind.COLD
        before = everything(ledger)

    with SQLiteLedger(path, clock=clock) as ledger:
        assert everything(ledger) == before
        assert [f.object for f in ledger.facts_as_of(first.started_at, shard_id=0)] == ["London"]
        assert ledger.renew_lease(running)
        assert ledger.record_version(running).accepted
        ledger.insert_fact(subject_in(0, 2, "n"), "born in", "Oslo")
        assert ledger.claim_job("w", base_model="model-a").target_version == 3


def test_a_restart_with_a_clock_that_went_back_still_moves_time_forward(tmp_path, clock):
    path = tmp_path / "ledger.db"
    with SQLiteLedger(path, num_shards=1, active_models=MODELS, clock=clock) as ledger:
        fact = ledger.insert_fact("Ada", "born in", "London")
        last = ledger.now()

    clock.advance(-3600)
    with SQLiteLedger(path, clock=clock) as ledger:
        new = ledger.update_fact(fact.id, "Paris")
        assert new.created_at > last
        assert [f.object for f in ledger.facts_as_of(subject="Ada")] == ["Paris"]
        assert ledger.claim_job("w").started_at > new.created_at


def test_the_lease_of_a_dead_worker_ends_after_a_restart_with_a_clock_that_went_back(tmp_path, clock):
    path = tmp_path / "ledger.db"
    with SQLiteLedger(path, num_shards=1, active_models=MODELS[:1], clock=clock) as ledger:
        ledger.insert_fact("Ada", "born in", "London")
        assert ledger.claim_job("dies", lease_s=60)

    clock.set_back(3600)
    with SQLiteLedger(path, clock=clock, stopwatch=clock.stopwatch) as ledger:
        assert ledger.claim_job("other") is None
        clock.advance(120)
        assert ledger.claim_job("other").attempts == 2


def test_two_ledgers_that_take_turns_keep_time_going_while_the_clock_is_behind(tmp_path, clock):
    path, own = tmp_path / "ledger.db", {"clock": clock, "stopwatch": clock.stopwatch}
    with SQLiteLedger(path, **own) as api, SQLiteLedger(path, **own) as trainer:
        api.now()
        before = trainer.now()
        clock.set_back(3600)
        for _ in range(10):
            clock.advance(1)
            api.now()
            clock.advance(1)
            last = trainer.now()
        assert last == pytest.approx(before + 10, abs=1e-3)


def test_the_real_clock_goes_on_after_a_call_made_while_it_was_ahead(tmp_path):
    path = tmp_path / "ledger.db"
    with SQLiteLedger(path, clock=lambda: time.time() + 3600) as ledger:
        ahead = ledger.now()
    with SQLiteLedger(path) as ledger:
        began, first = time.monotonic(), ledger.now()
        time.sleep(0.2)
        assert ahead < first and 0.1 <= ledger.now() - first <= time.monotonic() - began


def test_a_reopened_ledger_keeps_the_shards_and_models_it_was_created_with(tmp_path):
    with SQLiteLedger(tmp_path / "new.db") as ledger:
        assert (ledger.num_shards, ledger.active_models) == (10, ("qwen3-1.7b",))

    path = tmp_path / "ledger.db"
    SQLiteLedger(path, num_shards=4, active_models=MODELS).close()
    for wrong in ({"num_shards": 5}, {"active_models": ["model-a"]}, {"active_models": MODELS[::-1]}):
        with pytest.raises(ValueError, match="cannot be changed.*never held a fact"):
            SQLiteLedger(path, **wrong)
    with SQLiteLedger(path) as ledger:
        assert (ledger.num_shards, ledger.active_models) == (4, MODELS)
        ledger.delete_fact(ledger.insert_fact("Ada", "born in", "London").id)
    with pytest.raises(ValueError, match="leave it out, or name a new file$"):  # its deletes would go with it
        SQLiteLedger(path, num_shards=5)
    with SQLiteLedger(path, num_shards=4, active_models=list(MODELS)) as ledger:
        assert ledger.active_models == MODELS


def test_a_main_file_copied_without_its_wal_file_is_refused_and_stays_as_it_is(tmp_path):
    alone, both = tmp_path / "alone.db", tmp_path / "both.db"
    with SQLiteLedger(tmp_path / "ledger.db", num_shards=2) as ledger:
        ledger.insert_fact("Ada", "born in", "London")
        for copy in (alone, both):
            copy.write_bytes((tmp_path / "ledger.db").read_bytes())
        (tmp_path / "both.db-wal").write_bytes((tmp_path / "ledger.db-wal").read_bytes())
    held = alone.read_bytes()
    with pytest.raises(ValueError, match="alone.db holds neither settings nor facts.* -wal file"):
        SQLiteLedger(alone)
    assert alone.read_bytes() == held and not list(tmp_path.glob("alone.db-*"))
    with SQLiteLedger(both) as ledger:
        assert [f.object for f in ledger.facts_as_of()] == ["London"]


@pytest.mark.parametrize(
    "table", ["notes (text)", "meta (version)", "meta AS SELECT 'schema_version' AS key, 5 AS value"]
)
def test_another_programs_database_is_refused_and_stays_as_it_is(tmp_path, table):
    path, wal = tmp_path / "notes.db", tmp_path / "notes.db-wal"
    notes = sqlite3.connect(tmp_path / "live.db")
    notes.execute("PRAGMA journal_mode = WAL")
    notes.execute(f"CREATE TABLE {table}")
    path.write_bytes((tmp_path / "live.db").read_bytes())
    wal.write_bytes((tmp_path / "live.db-wal").read_bytes())
    notes.close()
    held = path.read_bytes(), wal.read_bytes()
    with pytest.raises(ValueError, match="notes.db is another program's database"):
        SQLiteLedger(path)
    assert (path.read_bytes(), wal.read_bytes()) == held


@pytest.mark.parametrize(
    "damage, problem",
    [
        (lambda whole: whole[:-4096] + bytes(4096), "btreeInitPage"),  # the last page is lost
        (lambda whole: whole[:-4096], "malformed"),
        (lambda whole: b"no database" * 1000, "not a database"),
        (lambda whole: b"eve".join(whole.rsplit(b"ada", 1)), "missing from index"),
    ],
)
def test_a_damaged_ledger_is_refused_with_its_first_problem_on_one_line(tmp_path, damage, problem):
    path = tmp_path / "ledger.db"
    with SQLiteLedger(path) as ledger:
        ledger.insert_fact("Ada", "born in", "London")
    damaged = damage(path.read_bytes())
    path.write_bytes(damaged)
    with pytest.raises(ValueError, match=f"ledger.db is damaged: .*{problem}.* restore a backup$") as refused:
        SQLiteLedger(path)
    assert "\n" not in str(refused.value)
    assert path.read_bytes() == damaged and list(tmp_path.iterdir()) == [path]


def test_a_backup_put_beside_an_old_wal_file_is_refused_and_stays_whole(tmp_path):
    path, wal = tmp_path / "ledger.db", tmp_path / "ledger.db-wal"
    SQLiteLedger(path).close()
    backup = path.read_bytes()
    with SQLiteLedger(path) as ledger:
        for i in range(100):
            ledger.insert_fact(f"Person {i}", "born in", "London")
        fold = sqlite3.connect(path)
        fold.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # as SQLite does it by itself now and then
        fold.close()
        ledger.insert_fact("Ada", "born in", "London")
        left = wal.read_bytes()
    path.write_bytes(backup)
    wal.write_bytes(left)
    link = tmp_path / "link.db"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="is damaged: .* old -wal file"):
        SQLiteLedger(link)
    assert path.read_bytes() == backup
    wal.unlink()
    with SQLiteLedger(path) as ledger:
        assert ledger.facts_as_of() == []


def test_a_ledger_that_another_process_has_locked_is_not_called_damaged(tmp_path, monkeypatch):
    path, connect = tmp_path / "ledger.db", sqlite3.connect
    with SQLiteLedger(path) as ledger, ledger.snapshot():
        monkeypatch.setattr(sqlite3, "connect", lambda *args, **kw: connect(*args, **kw | {"timeout": 0}))
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            SQLiteLedger(path)


@pytest.mark.parametrize(
    "kind, warned",
    [("nfs4", True), ("cifs", True), ("fuse.sshfs", True), ("ext4", False), ("fuseblk", False)],
)
def test_a_ledger_on_a_network_file_system_gives_a_warning(tmp_path, monkeypatch, caplog, kind, warned):
    device, mounts = tmp_path.stat().st_dev, tmp_path / "mountinfo"
    mounts.write_text(
        "22 1 0:0 / / rw - nfs4 other:/ rw\n"
        f"36 22 {os.major(device)}:{os.minor(device)} / /data rw,noatime shared:1 - {kind} host:/data rw\n"
    )
    monkeypatch.setattr("weightdb.ledger.sqlite._MOUNTS", mounts)
    with SQLiteLedger(tmp_path / "ledger.db", num_shards=4) as ledger:
        assert ledger.num_shards == 4
    assert (f"is on a file system that other machines may share ({kind})" in caplog.text) == warned


def test_the_warning_about_a_network_file_system_comes_once(tmp_path, monkeypatch, caplog):
    device, mounts = tmp_path.stat().st_dev, tmp_path / "mountinfo"
    mounts.write_text(f"36 22 {os.major(device)}:{os.minor(device)} / /data rw - nfs4 host:/data rw\n")
    monkeypatch.setattr("weightdb.ledger.sqlite._MOUNTS", mounts)
    for _ in range(2):
        SQLiteLedger(tmp_path / "ledger.db").close()
    assert caplog.text.count("other machines may share") == 1


def test_a_file_system_whose_type_cannot_be_found_out_gives_no_warning(tmp_path, monkeypatch, caplog):
    mounts = tmp_path / "mountinfo"
    monkeypatch.setattr("weightdb.ledger.sqlite._MOUNTS", mounts)
    SQLiteLedger(tmp_path / "ledger.db").close()  # there is no list of mounts, as outside Linux
    mounts.write_text("22 1 0:0 / / rw - nfs4 other:/ rw\n")
    SQLiteLedger(tmp_path / "ledger.db").close()  # the list lacks the ledger's
    assert not caplog.records


def test_an_empty_file_is_a_new_ledger(tmp_path):
    path = tmp_path / "ledger.db"
    path.touch()
    with SQLiteLedger(path, num_shards=4) as ledger:
        assert ledger.num_shards == 4


def test_opening_waits_while_another_connection_stores_the_settings(tmp_path, monkeypatch):
    path, making, go_on = tmp_path / "ledger.db", threading.Event(), threading.Event()

    def config(*args):
        making.set()
        assert go_on.wait(10)
        return _config(*args)

    monkeypatch.setattr("weightdb.ledger.sqlite._config", config)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(SQLiteLedger, path, num_shards=4)
        assert making.wait(10)  # the file is not empty any more, and has no settings yet
        second = pool.submit(SQLiteLedger, path)
        with pytest.raises(TimeoutError):
            second.result(0.2)
        go_on.set()
        for opened in (first, second):
            with opened.result(10) as ledger:
                assert ledger.num_shards == 4


def test_opening_gives_another_process_a_moment_to_store_the_settings(tmp_path, monkeypatch):
    path = tmp_path / "ledger.db"
    making = sqlite3.connect(path, isolation_level=None)
    making.execute("PRAGMA journal_mode = WAL")  # the file is not empty any more, and has no settings yet

    def store(seconds):
        for statement in _SCHEMA:
            making.execute(statement)
        _config(making, str(path), 4, None)

    monkeypatch.setattr("weightdb.ledger.sqlite.time.sleep", store)
    with SQLiteLedger(path) as ledger:
        assert ledger.num_shards == 4
    making.close()


def test_a_model_given_twice_is_refused_before_a_file_is_made(tmp_path):
    with pytest.raises(ValueError, match="given twice"):
        SQLiteLedger(tmp_path / "ledger.db", active_models=("model-a", "model-a"))
    assert not list(tmp_path.iterdir())


def test_two_ledgers_on_one_file_share_facts_claims_and_the_clock(tmp_path, clock):
    path = tmp_path / "ledger.db"
    with (
        SQLiteLedger(path, num_shards=1, active_models=MODELS, clock=clock) as api,
        SQLiteLedger(path, clock=clock) as trainer,
    ):
        fact = api.insert_fact("Ada", "born in", "London")
        assert trainer.facts_as_of(subject="Ada") == [fact]
        job = trainer.claim_job("trainer", base_model="model-a")
        assert api.claim_job("api", base_model="model-a") is None
        assert trainer.record_version(job).accepted
        assert api.swap_in("model-a", 0, job.target_version)
        assert trainer.shard_state("model-a", 0).live_version == job.target_version
        [version] = trainer.versions("model-a", 0)
        # The test clock never moved, so only the stored last timestamp keeps these apart.
        assert fact.created_at < job.started_at < version.created_at < version.live_at


def test_ledgers_on_one_file_share_whose_turn_it_is(tmp_path, clock):
    path = tmp_path / "ledger.db"
    with SQLiteLedger(path, num_shards=4, active_models=MODELS[:1], clock=clock) as one:
        facts = [one.insert_fact(subject_in(shard_id, 4), "born in", "London") for shard_id in range(4)]
        for fact in facts[:2]:
            one.delete_fact(fact.id)
        clock.advance(61)
        assert one.claim_job("w1").kind is JobKind.COLD
        with SQLiteLedger(path, clock=clock) as other:  # as after a restart
            assert other.claim_job("w2").kind is JobKind.WARM
            assert one.claim_job("w1").kind is JobKind.COLD


def test_a_snapshot_holds_off_a_writer_on_another_connection(tmp_path):
    with SQLiteLedger(tmp_path / "l.db") as reader, SQLiteLedger(tmp_path / "l.db") as writer:
        written = threading.Event()

        def write():
            writer.insert_fact("Bob", "born in", "Paris")
            written.set()

        with reader.snapshot():
            thread = threading.Thread(target=write)
            thread.start()
            assert not written.wait(0.2)
            assert reader.facts_as_of() == [] and reader.jobs() == []
        thread.join(5)
        assert written.is_set()
        assert [f.subject for f in reader.facts_as_of()] == ["Bob"]


def test_racing_claims_never_hand_out_a_job_twice_or_run_two_jobs_on_one_shard(tmp_path):
    path = tmp_path / "ledger.db"
    num_shards, total = 6, 60
    ledgers = [SQLiteLedger(path, num_shards=num_shards, active_models=MODELS) for _ in range(2)]
    subjects = [subject_in(s, num_shards) for s in range(num_shards)]
    for subject in subjects:
        ledgers[0].insert_fact(subject, "r", "o")
    claimed: list[int] = []
    running: set[tuple[str, int]] = set()
    guard = threading.Lock()

    def work(ledger: SQLiteLedger, worker: str) -> None:
        while (job := ledger.claim_job(worker)) is not None:
            shard = (job.base_model, job.shard_id)
            with guard:
                assert shard not in running, f"two running jobs on {shard}"
                running.add(shard)
                claimed.append(job.id)
                write = len(claimed) < total
            if write:  # queues the shard's next job while this one runs
                ledger.insert_fact(subjects[job.shard_id], f"r{job.id}", "o")
            with guard:
                running.remove(shard)
            assert ledger.record_version(job).accepted

    with ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(work, ledgers[i % 2], f"w{i}") for i in range(8)]
    for future in futures:
        future.result()

    jobs = ledgers[1].jobs()
    assert len(jobs) > total and sorted(claimed) == [j.id for j in jobs]
    assert {j.state for j in jobs} == {JobState.DONE}
    for ledger in ledgers:
        ledger.close()


def test_a_fresh_database_never_hands_out_version_numbers_that_have_files(tmp_path):
    root = tmp_path / "shards"
    for version in (1, 2, 5):
        path = shard_path("model-a", 0, version, root)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    db = tmp_path / "ledger.db"
    with SQLiteLedger(db, num_shards=1, active_models=("model-a",), shard_root=root) as ledger:
        ledger.insert_fact("Ada", "born in", "London")
        job = ledger.claim_job("w")
        assert job.target_version == 6
        assert ledger.record_version(job).accepted
    with SQLiteLedger(db, shard_root=root) as ledger:  # the database's own numbers still count
        ledger.insert_fact("Bob", "born in", "Paris")
        assert ledger.claim_job("w").target_version == 7


def test_the_schema_itself_allows_one_live_fact_per_key_and_one_waiting_or_running_job(tmp_path):
    path = tmp_path / "ledger.db"
    with SQLiteLedger(path, num_shards=1, active_models=("model-a",)) as ledger:
        ledger.insert_fact("Ada", "born in", "London")

    db = sqlite3.connect(path, isolation_level=None)
    add_fact = (
        "INSERT INTO facts (subject, relation, object, subject_key, relation_key, shard_id, created_at,"
        " deleted_at) VALUES ('ADA', 'Born in', 'Paris', 'ada', 'born in', 0, 2000.0, ?)"
    )
    db.execute(add_fact, (2001.0,))  # an ended row may share the key
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(add_fact, (None,))

    add_job = (
        "INSERT INTO jobs (base_model, shard_id, kind, state, created_at)"
        " VALUES ('model-a', 0, 'warm', ?, 2000.0)"
    )
    db.execute(add_job, ("done",))
    db.execute(add_job, ("running",))
    for state in ("pending", "running"):  # insert_fact queued a pending job
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(add_job, (state,))
    db.close()


def test_facts_changed_after_reads_the_time_indexes_not_every_row(tmp_path):
    with SQLiteLedger(tmp_path / "ledger.db", num_shards=2, active_models=MODELS) as ledger:
        plan = ledger._db.execute(f"EXPLAIN QUERY PLAN {_CHANGED_AFTER}", {"t": 0}).fetchall()
    details = " | ".join(row["detail"] for row in plan)
    assert "facts_by_created_at" in details and "facts_by_deleted_at" in details, details


def test_finished_jobs_add_no_work_to_a_heartbeat_a_claim_or_get_state(tmp_path, clock):
    """Counted in steps of SQLite's virtual machine, which takes several for each row that it scans."""
    from weightdb.api.schemas import StateOut

    with SQLiteLedger(tmp_path / "l.db", num_shards=2, active_models=("model-a",), clock=clock) as ledger:
        ledger.insert_fact(subject_in(1, 2), "born in", "London")
        running = ledger.claim_job("w")

        def finish_jobs(n: int) -> None:
            with ledger.snapshot():  # one transaction for all of them
                for i in range(n):
                    ledger.insert_fact(subject_in(0, 2), f"r{n}-{i}", "o")
                    ledger.record_version(ledger.claim_job("w"))

        def steps(call) -> int:
            call()  # preparing a statement, at its first use, takes steps as well
            taken = []
            ledger._db.set_progress_handler(lambda: taken.append(1), 1)
            call()
            ledger._db.set_progress_handler(None, 1)
            return len(taken)

        calls = [
            lambda: ledger.renew_lease(running),
            lambda: ledger.claim_job("w"),
            lambda: StateOut.of(ledger, recent=5),
        ]
        finish_jobs(10)
        before = [steps(call) for call in calls]
        finish_jobs(200)
        assert [steps(call) for call in calls] == before


def test_a_file_from_before_retry_at_opens_and_its_failed_jobs_wait(tmp_path, clock):
    path = tmp_path / "ledger.db"
    with SQLiteLedger(path, num_shards=2, active_models=MODELS, clock=clock) as ledger:
        ledger.insert_fact(subject_in(0, 2), "born in", "London")
    old = sqlite3.connect(path)
    with old:
        old.execute("ALTER TABLE jobs DROP COLUMN retry_at")
        old.execute("UPDATE meta SET value = 1 WHERE key = 'schema_version'")
    old.close()

    with SQLiteLedger(path, clock=clock) as ledger:
        ledger.fail_job(ledger.claim_job("w", base_model="model-a"), "out of memory")
        assert ledger.claim_job("w", base_model="model-a") is None
        clock.advance(1.01)
        assert ledger.claim_job("w", base_model="model-a") is not None


def test_a_file_from_before_the_index_on_finished_jobs_gets_it_when_it_is_opened(tmp_path):
    path = tmp_path / "ledger.db"
    SQLiteLedger(path, num_shards=2, active_models=MODELS).close()
    old = sqlite3.connect(path)
    old.execute("DROP INDEX jobs_by_finished_at")
    old.close()

    with SQLiteLedger(path) as ledger:
        indexes = [row["name"] for row in ledger._db.execute("PRAGMA index_list(jobs)")]
    assert "jobs_by_finished_at" in indexes
