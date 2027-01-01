"""Inference worker: the base model, an LRU cache of loaded shards, and a swap watcher.

The read path calls Generator.generate(). The worker finds shard files by name
(weightdb.shards). Its swap watcher polls Ledger.shard_states() for ready versions, preloads
each one, then calls Ledger.swap_in() to make it live, so a swap never stalls a question.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class ShardRef:
    base_model: str
    shard_id: int
    version: int


class ShardLoadError(RuntimeError):
    """The shard version that a question needs cannot be loaded: its file is missing, damaged or not
    readable, belongs to another database, does not fit the base model, or the device has no memory
    left for it. Everything it was trained on is still in the ledger."""

    def __init__(self, ref: ShardRef, error: Exception) -> None:
        super().__init__(f"cannot load {ref}: {type(error).__name__}: {error}")
        self.ref = ref


LoadErrors = Callable[[], Mapping[ShardRef, str]]
"""Returns the shard versions that a generator could not load the last time it tried, and why."""


@dataclass(frozen=True, slots=True)
class Generation:
    text: str
    new_tokens: int
    latency_ms: float
    cache_hit: bool | None = None
    """True if the shard was already loaded, False if this call loaded it. None without a
    shard, or if the generator doesn't keep a cache."""
    cut: bool = False
    """True if the answer stopped at max_new_tokens before the model had ended it."""


@runtime_checkable
class Generator(Protocol):
    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        base_model: str,
        shard: ShardRef | None = None,
        max_new_tokens: int = 64,
        on_turn: Callable[[], None] | None = None,
    ) -> Generation:
        """Greedy answer to `messages` (built by weightdb.prompts) from the base model, plus
        the given shard version if any. Loads the shard file on a cache miss, and raises
        ShardLoadError if that fails.

        on_turn: called once, when the question has the model and before anything is generated.
        An exception that it raises ends the call."""
        ...
