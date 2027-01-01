from dataclasses import fields

import pytest
from pydantic import ValidationError

from weightdb.api.schemas import AnswerOut, AskIn, FactIn, FactOut, JobOut, ShardStateOut, StateOut
from weightdb.ledger.memory import MemoryLedger
from weightdb.serve import ShardRef
from weightdb.types import Answer, AnswerSource, Fact, Job, JobKind, JobState, ShardState


def test_request_bodies_strip_and_reject_bad_input():
    assert FactIn(subject=" Ada ", relation="born in", object="London").subject == "Ada"
    with pytest.raises(ValidationError):
        FactIn(subject="  ", relation="born in", object="London")
    with pytest.raises(ValidationError):
        FactIn(subject="Ada", relation="born in", object="London", shard_id=3)
    assert AskIn(question="Where?", subject=" Ada ").subject == "Ada"
    with pytest.raises(ValidationError):
        AskIn(question="Where?", subject=" ")


def test_response_shapes_cover_every_record_field():
    assert set(FactOut.model_fields) == {f.name for f in fields(Fact)}
    assert set(AnswerOut.model_fields) == {f.name for f in fields(Answer)}
    assert set(ShardStateOut.model_fields) == {f.name for f in fields(ShardState)} | {"dirty", "load_error"}
    assert set(JobOut.model_fields) == {f.name for f in fields(Job)}


def test_responses_serialize_to_plain_json():
    fact = Fact(1, "Ada", "born in", "London", 2, 10.0)
    assert FactOut.of(fact).model_dump(mode="json") == {
        "id": 1,
        "subject": "Ada",
        "relation": "born in",
        "object": "London",
        "shard_id": 2,
        "created_at": 10.0,
        "deleted_at": None,
        "replaced_by": None,
    }
    ans = Answer("London", AnswerSource.SHARD, "qwen3-1.7b", "Ada", 2, 1, 11.0, 5.0, cache_hit=True)
    assert AnswerOut.of(ans).model_dump(mode="json")["source"] == "shard"
    state = ShardState(
        "qwen3-1.7b", 2, live_version=None, live_snapshot_at=None, ready_version=None,
        quarantined=True, last_delete_at=9.0, last_write_at=9.0, pending=JobKind.COLD,
    )
    out = ShardStateOut.of(state).model_dump(mode="json")
    assert (out["pending"], out["dirty"]) == ("cold", True)


def test_a_shards_load_error_is_about_its_live_version_first_then_its_ready_one():
    state = ShardState(
        "qwen3-1.7b", 2, live_version=5, live_snapshot_at=8.0, ready_version=6,
        quarantined=False, last_delete_at=None, last_write_at=9.0, pending=None,
    )

    def load_error(*failed):
        return ShardStateOut.of(state, {ShardRef(*f): "it is damaged" for f in failed}).load_error

    old, live, ready = (("qwen3-1.7b", 2, v) for v in (4, 5, 6))
    assert load_error(old, ("qwen3-1.7b", 3, 5), ("another-model", 2, 5)) is None
    assert load_error(old, ready) == "version 6: it is damaged"
    assert load_error(ready, live) == "version 5: it is damaged"


def test_state_shows_every_shard_and_the_open_then_recent_jobs():
    ledger = MemoryLedger(num_shards=2, active_models=("model-a", "model-b"))
    ledger.insert_fact("Ada", "born in", "London")  # one warm job per model
    done = ledger.claim_job("w", base_model="model-a")
    ledger.record_version(done)

    state = StateOut.of(ledger)
    assert (state.active_models, state.num_shards) == (["model-a", "model-b"], 2)
    assert [(s.base_model, s.shard_id) for s in state.shards] == [
        ("model-a", 0), ("model-a", 1), ("model-b", 0), ("model-b", 1)
    ]
    assert [(j.base_model, j.state) for j in state.jobs] == [
        ("model-a", JobState.DONE), ("model-b", JobState.PENDING)
    ]
    assert [j.state for j in StateOut.of(ledger, recent=0).jobs] == [JobState.PENDING]
    assert StateOut.of(ledger).model_dump(mode="json")["jobs"][0]["kind"] == "warm"
