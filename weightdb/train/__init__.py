"""Shard training: train_shard() turns one shard's facts into one new LoRA file.

train_shard never touches the ledger. The trainer worker (train.runner) claims a job, reads
the facts the job may see, calls train_shard while renewing the lease, and records the
result. train_shard gets its training examples from the data builder (weightdb.bench.data).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from weightdb.shards import DEFAULT_ROOT
from weightdb.types import Fact, JobKind


class TrainingAborted(RuntimeError):
    """The heartbeat returned False: the job's lease was lost, or a delete made its result
    useless, so the work was dropped."""


class UnusableStart(ValueError):
    """The version in init_from cannot be started from: its file is missing or damaged, it belongs to
    another database, or it does not fit the base model or the system prompt. The text says which. No
    training step has been taken, and the same call without init_from works."""


@dataclass(frozen=True, slots=True)
class TrainResult:
    path: Path
    base_model: str
    shard_id: int
    version: int
    mode: JobKind
    num_facts: int
    num_examples: int
    steps: int
    final_loss: float
    seconds: float
    tokens_per_s: float
    peak_mem_bytes: int

    def __str__(self) -> str:
        """How the training went, for the log. It names no fact: a log would keep it after a delete."""
        return (
            f"{self.steps} steps, final loss {self.final_loss:.4f}, {self.tokens_per_s:.0f} tokens/s, "
            f"peak GPU memory {self.peak_mem_bytes / 2**30:.2f} GiB, {self.seconds:.1f} s"
        )


class TrainShard(Protocol):
    """The signature train_shard and its stub share, for code that takes either."""

    def __call__(
        self,
        base_model: str,
        shard_id: int,
        facts: Sequence[Fact],
        mode: JobKind,
        *,
        version: int,
        init_from: Path | None = None,
        root: Path = DEFAULT_ROOT,
        heartbeat: Callable[[], bool] | None = None,
        seed: int = 0,
    ) -> TrainResult: ...


def train_shard(
    base_model: str,
    shard_id: int,
    facts: Sequence[Fact],
    mode: JobKind,
    *,
    version: int,
    init_from: Path | None = None,
    root: Path = DEFAULT_ROOT,
    heartbeat: Callable[[], bool] | None = None,
    seed: int = 0,
) -> TrainResult:
    """Train one shard version and write it to shard_path(base_model, shard_id, version, root).

    base_model: model slug (configs/models/<slug>.toml). Loaded once per process and reused.
    facts: every fact the version must hold, and nothing else: the shard's live facts at
        the job's started_at.
    mode: WARM starts from init_from, the file of the job's base_version, or from a fresh LoRA
        if None. If that file cannot be used, UnusableStart is raised before any training. COLD
        starts from a fresh LoRA and must not be given init_from.
    version: the job's target_version. The output file must not exist yet.
    heartbeat: called between steps. When it returns False, stop and raise TrainingAborted.

    How it trains is the [train] table of the model's config file (weightdb.train.trainer).
    """
    check_train_args(shard_id, facts, mode, init_from)
    return _process_trainer().train_shard(
        base_model, shard_id, facts, mode,
        version=version, init_from=init_from, root=root, heartbeat=heartbeat, seed=seed,
    )


def load_base_model(base_model: str) -> None:
    """Load `base_model` and ask it the anchor prompts now, as train_shard would on its first
    job, and keep both for the process. The trainer worker calls it before claiming a job, so
    that job does not spend its lease loading the model before its first heartbeat."""
    _process_trainer().prepare(base_model)


def _process_trainer():
    """The process's Trainer, which keeps each base model it has loaded (weightdb.train.trainer)."""
    from weightdb.train.trainer import Trainer

    global _trainer
    with _trainer_lock:
        if _trainer is None:
            _trainer = Trainer()
        return _trainer


_trainer = None
_trainer_lock = threading.Lock()


def check_train_args(
    shard_id: int, facts: Sequence[Fact], mode: JobKind | str, init_from: Path | None
) -> JobKind:
    """The argument rules every train_shard implementation enforces first."""
    mode = JobKind(mode)
    if mode is JobKind.COLD and init_from is not None:
        raise ValueError("a cold rebuild starts from a fresh LoRA, never from an old shard")
    strays = sorted(f.id for f in facts if f.shard_id != shard_id)
    if strays:
        raise ValueError(f"facts {strays} belong to other shards, not shard {shard_id}")
    if init_from is not None and not Path(init_from).exists():
        raise UnusableStart(f"{init_from} is missing")
    return mode
