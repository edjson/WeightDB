"""HTTP JSON shapes. Times are seconds since the epoch on the ledger's clock. If the server wants a
token, a request without it gets a 401 (see api.access).

    POST   /facts            FactIn      -> 201 FactOut          insert
    PUT    /facts/{id}       FactUpdate  -> 200 FactOut          update; returns the new row
    DELETE /facts/{id}                   -> 200 FactOut          delete; returns the ended row
    GET    /facts/{id}                   -> 200 FactOut          any row, live or ended
    GET    /facts?subject=&relation=&shard_id=&as_of=&search=&limit=
                                         -> 200 list[FactOut]    live as of `as_of` (default now), by id.
                                                                 search: every word of it is somewhere in
                                                                 the fact. limit: only the newest ones
    POST   /ask              AskIn       -> 200 AnswerOut
    GET    /state                        -> 200 StateOut         what the dashboard polls
    GET    /health                       -> 200 or 503 HealthOut what a monitor polls

A body is JSON that gives each field once, in at most MAX_BODY_BYTES bytes. A longer one gets a 413.

Errors use FastAPI's {"detail": "..."}: 404 no such (live) fact, 409 a live fact already
has that subject and relation, 422 invalid body or parameters, 503 too many questions are
waiting for the model, or the server is stopping.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict

from pydantic import BaseModel, ConfigDict, Field, field_validator

from weightdb import types
from weightdb.ledger import Ledger
from weightdb.serve import ShardRef
from weightdb.types import Answer, AnswerSource, Fact, Job, JobKind, JobState, ShardState

MAX_QUESTION = 2000
"""The most characters of a question. The bench's longest has 258. A longer question takes more of the
model's memory and holds the router's lock for longer."""

MAX_BODY_BYTES = 64 * 1024
"""The most bytes of a request body, so that no request can fill the memory. A fact or a question at
its limits takes about 24 KB if every character is escaped."""


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("*", mode="before")
    @classmethod
    def _strip(cls, value: object) -> object:
        # str.strip(), as the ledger strips: pydantic's str_strip_whitespace keeps \x1c-\x1f.
        return value.strip() if isinstance(value, str) else value


class FactIn(_Body):
    subject: str = Field(min_length=1, max_length=types.MAX_LENGTH["subject"])
    relation: str = Field(min_length=1, max_length=types.MAX_LENGTH["relation"])
    object: str = Field(min_length=1, max_length=types.MAX_LENGTH["object"])


class FactUpdate(_Body):
    object: str = Field(min_length=1, max_length=types.MAX_LENGTH["object"])


class AskIn(_Body):
    question: str = Field(min_length=1, max_length=MAX_QUESTION)
    base_model: str | None = None
    """Default: the server's first active model."""
    subject: str | None = Field(
        default=None, min_length=1,
        description="Picks the shard in place of the router. The shard's model sees the question alone, "
        "so the question should name the subject too. When the ledger answers in place of the shard, as after "
        "a delete, the model gets this subject's facts.",
    )
    """Oracle routing: the question's true subject, used in place of the router. It may be longer than
    a new fact's, because the ledger may hold a longer one from before there was a limit."""
    max_new_tokens: int = Field(default=64, ge=1, le=512)
    """The bench takes its default from the dataset whose answers it grades
    (Dataset.answer_tokens). The server answers questions about any fact, with no dataset to
    read a length from, so it keeps 64 and callers who want longer answers ask for them."""


class FactOut(BaseModel):
    id: int
    subject: str
    relation: str
    object: str
    shard_id: int
    created_at: float
    deleted_at: float | None
    replaced_by: int | None

    @classmethod
    def of(cls, fact: Fact) -> FactOut:
        return cls(**asdict(fact))


class AnswerOut(BaseModel):
    text: str
    source: AnswerSource
    base_model: str
    subject: str | None
    shard_id: int | None
    version: int | None
    asked_at: float
    latency_ms: float
    cache_hit: bool | None
    cut: bool
    """The answer stopped at the request's max_new_tokens before the model had ended it."""
    outdated: bool
    """A fact about the subject was written and is not live yet, so the answer does not know it."""

    @classmethod
    def of(cls, answer: Answer) -> AnswerOut:
        return cls(**asdict(answer))


class ShardStateOut(BaseModel):
    base_model: str
    shard_id: int
    live_version: int | None
    live_snapshot_at: float | None
    ready_version: int | None
    quarantined: bool
    last_delete_at: float | None
    last_write_at: float | None
    pending: JobKind | None
    dirty: bool
    load_error: str | None = None
    """Which of the live and the ready version the server could not load the last time it tried, and
    why. While that is the live one, the fallback answers the shard's questions. If more versions are
    live than fit the cache, the server tries one only when a question needs it."""

    @classmethod
    def of(cls, state: ShardState, load_errors: Mapping[ShardRef, str] | None = None) -> ShardStateOut:
        failed = load_errors or {}
        wanted = [v for v in (state.live_version, state.ready_version) if v is not None]
        refs = [ShardRef(state.base_model, state.shard_id, v) for v in wanted]
        load_error = next((f"version {r.version}: {failed[r]}" for r in refs if r in failed), None)
        return cls(**asdict(state), dirty=state.dirty, load_error=load_error)


class JobOut(BaseModel):
    id: int
    base_model: str
    shard_id: int
    kind: JobKind
    state: JobState
    created_at: float
    worker_id: str | None
    started_at: float | None
    lease_expires_at: float | None
    finished_at: float | None
    base_version: int | None
    target_version: int | None
    attempts: int
    error: str | None
    retry_at: float | None = None

    @classmethod
    def of(cls, job: Job) -> JobOut:
        return cls(**asdict(job))


class StateOut(BaseModel):
    """Everything the dashboard shows, in one read."""

    now: float
    active_models: list[str]
    num_shards: int
    shards: list[ShardStateOut]
    """Every shard of every active model, by model, then shard id."""
    jobs: list[JobOut]
    """Every pending and running job, plus the `recent` most recently finished, by id."""
    stand_in: bool = False
    """Whether a stand-in answers in place of the model (--generator fake)."""

    @classmethod
    def of(
        cls,
        ledger: Ledger,
        *,
        recent: int = 50,
        load_errors: Mapping[ShardRef, str] | None = None,
        stand_in: bool = False,
    ) -> StateOut:
        with ledger.snapshot():
            now = ledger.now()
            shards = [s for m in ledger.active_models for s in ledger.shard_states(m)]
            jobs = ledger.recent_jobs(finished=recent)
        return cls(
            now=now,
            active_models=list(ledger.active_models),
            num_shards=ledger.num_shards,
            shards=[ShardStateOut.of(s, load_errors) for s in shards],
            jobs=[JobOut.of(j) for j in jobs],
            stand_in=stand_in,
        )


class HealthOut(BaseModel):
    ok: bool
    problems: list[str]
    """What keeps the server from its work, or soon will. Empty if it is ok."""
    free_mib: dict[str, int]
    """Free space on the disk of the "ledger" and of the "shards"."""
