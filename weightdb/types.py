"""Records shared by every module.

Times are float seconds since the epoch, taken from the ledger's clock (Ledger.now()).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class JobKind(StrEnum):
    WARM = "warm"
    """Start from the shard's last version trained from a fresh LoRA. Inserts and updates queue
    these."""
    COLD = "cold"
    """Start from a fresh LoRA and never read an old shard. Deletes and queue_rebuild queue these."""


class JobState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    """The job's version was recorded. It goes live once the swap watcher swaps it in."""
    DISCARDED = "discarded"
    """The job's version could hold a deleted fact, or is from before queue_rebuild quarantined the
    shard, so it never goes live: it was discarded when recorded, dropped while it waited to be
    swapped in, or stopped while it trained."""
    FAILED = "failed"
    """The attempt failed, or its lease ran out, while a newer job for the shard was waiting,
    so it merged into that one. A job is never given up on: see weightdb.ledger."""


class AnswerSource(StrEnum):
    SHARD = "shard"
    """Base model plus the shard's live version."""
    FALLBACK = "fallback"
    """Base model with the subject's live facts in the prompt (quarantined or dirty shard, or one
    whose live version cannot be loaded)."""
    BASE = "base"
    """Base model alone: the question names no known subject, a topic check found that it asks
    for nothing its subject's facts cover, or the shard has no version yet."""


@dataclass(frozen=True, slots=True)
class Fact:
    """One row of the ledger's facts table.

    A row is only ever changed to end it. An update ends the old row and adds a new one,
    so the ledger keeps every past state and the grader can ask what was true at any time.
    """

    id: int
    subject: str
    """The entity the fact is about. Picks the shard."""
    relation: str
    """What is said about the subject, as free text (for TOFU, the question)."""
    object: str
    """The value (for TOFU, the answer)."""
    shard_id: int
    created_at: float
    deleted_at: float | None = None
    """When the row stopped being live, by a delete or by an update."""
    replaced_by: int | None = None
    """Set when an update ended the row: the id of the row that replaced it."""

    def live_at(self, t: float) -> bool:
        return self.created_at <= t and (self.deleted_at is None or t < self.deleted_at)


MAX_LENGTH = {"subject": 500, "relation": 500, "object": 1000}
"""The most characters that each text of a new fact may have. The ledger refuses a longer one. The
bench's datasets need 106, 222 and 484.

One very long fact would hold up its whole shard. A training batch is padded to its longest example,
so every job of the shard could run out of memory, and no later write would go live. The router keeps
every start of a subject that ends with a word, so its memory grows with the square of the subject's
length: 0.03 MB for 500 characters of English, 436 MB for 50,000.

Characters are what a caller can count, but the memory of a training step goes by tokens. A fact at
all three limits makes an example of about 430 tokens in English, up to 2,600 in ordinary text of
other scripts, and up to 8,000 in rare characters."""


@dataclass(frozen=True, slots=True)
class Job:
    """One retrain of one shard for one base model."""

    id: int
    base_model: str
    shard_id: int
    kind: JobKind
    state: JobState
    created_at: float
    worker_id: str | None = None
    started_at: float | None = None
    """Claim time. The job trains on exactly the facts live at this moment."""
    lease_expires_at: float | None = None
    finished_at: float | None = None
    base_version: int | None = None
    """Warm jobs: the version to start from, the shard's last one trained from a fresh LoRA, or
    None for a fresh LoRA. Cold jobs: None."""
    target_version: int | None = None
    """Version number reserved for this job's output when it was claimed."""
    attempts: int = 0
    """How many times the job has been claimed."""
    error: str | None = None
    """Why the job failed or was discarded, or why its last attempt ended."""
    retry_at: float | None = None
    """A pending job is not claimed before this time, because its last attempt failed, or lost
    its lease and was not the first."""


@dataclass(frozen=True, slots=True)
class ShardVersion:
    """A recorded version. Results discarded at record time never get one."""

    base_model: str
    shard_id: int
    version: int
    job_id: int
    kind: JobKind
    snapshot_at: float
    """The version was trained on exactly the facts live at this time (its job's started_at)."""
    created_at: float
    """When it was recorded."""
    live_at: float | None = None
    """When the swap watcher swapped it in. None if it hasn't been, or never will be because
    a newer version replaced it or a quarantine dropped it first."""


@dataclass(frozen=True, slots=True)
class ShardState:
    """What the router and the swap watcher need to know about one shard of one model."""

    base_model: str
    shard_id: int
    live_version: int | None
    """The version that answers questions: the last one swapped in. None until the first."""
    live_snapshot_at: float | None
    ready_version: int | None
    """Recorded, not swapped in yet. The swap watcher preloads it, then calls swap_in. A
    newer recorded version replaces it, and a quarantine drops it."""
    quarantined: bool
    """The shard may hold a deleted fact, or queue_rebuild took it out of service. It answers
    nothing until a clean rebuild is swapped in."""
    last_delete_at: float | None
    """The last delete in this shard. queue_rebuild deletes no fact, so it leaves this as it is."""
    last_write_at: float | None
    """The last insert, update or delete in this shard."""
    pending: JobKind | None
    """Kind of the job waiting to retrain this shard, if any."""

    @property
    def dirty(self) -> bool:
        """The live version misses a write, or there is no live version yet. True from the
        write until a version trained after it is swapped in: while its retrain waits, runs,
        is tried again after a failure, or waits to be swapped in."""
        if self.live_snapshot_at is None:
            return True
        return self.last_write_at is not None and self.live_snapshot_at < self.last_write_at


@dataclass(frozen=True, slots=True)
class RecordResult:
    job_id: int
    version: int
    accepted: bool
    """True: the version is ready for the swap watcher. False: the job was discarded (see reason)."""
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    source: AnswerSource
    base_model: str
    subject: str | None
    shard_id: int | None
    version: int | None
    """The shard version that answered; None unless source is SHARD."""
    asked_at: float
    """Ledger time that the answer is as of. The grader checks against facts live then. A question
    that waited for its turn may have been sent earlier."""
    latency_ms: float
    cache_hit: bool | None = None
    """Whether the shard was already loaded (see serve.Generation); None unless source is SHARD."""
    cut: bool = False
    """Whether the answer stopped at the limit of new tokens before the model had ended it."""
    outdated: bool = False
    """Whether the answer misses a write about its subject that was stored by asked_at and is not live
    yet. From SHARD it can then give the old value, and from BASE it is the model's own guess."""
