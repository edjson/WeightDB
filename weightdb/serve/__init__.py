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
        the given shard version if any. Loads the shard file on a cache miss.

        on_turn: called once, when the question has the model and before anything is generated.
        An exception that it raises ends the call."""
        ...
