"""FakeGenerator: the Generator contract with no model, answering like a perfect shard.

With a shard, it answers from the facts that version was trained on (those live at its
snapshot_at), so a stale version gives stale answers and a rebuilt one has forgotten deleted
facts. With facts in the prompt (the fallback), it answers from those. Otherwise it doesn't
know. This lets the API and the bench test routing, staleness and grading on a CPU.

FakeWorker is the same generator in the inference worker's place, for the API server run on a
CPU: the swap watcher drives its cache, and a shard answers from the fact ids written in its
own file by the fake trainer (weightdb.train.fake), so an answer comes from what that file
holds, not from what the ledger says the version should hold.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from weightdb.ledger import Ledger
from weightdb.prompts import FACTS_HEADER, QUESTION_PREFIX, parse_fact_line
from weightdb.serve import Generation, ShardLoadError, ShardRef
from weightdb.serve.cache import LRUCache
from weightdb.shards import DEFAULT_ROOT, normalize_subject, other_facts, shard_path

if TYPE_CHECKING:
    from weightdb.serve.worker import CacheInfo

UNKNOWN = "I don't know."


class FakeGenerator:
    def __init__(self, ledger: Ledger) -> None:
        self._ledger = ledger

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        base_model: str,
        shard: ShardRef | None = None,
        max_new_tokens: int = 64,
        on_turn: Callable[[], None] | None = None,
    ) -> Generation:
        if on_turn is not None:
            on_turn()
        start = time.perf_counter()
        prompt = messages[-1]["content"]
        cache_hit = None
        if shard is not None:
            known, cache_hit = self._known(shard)
            question = prompt
        elif prompt.startswith(FACTS_HEADER):
            block, _, question = prompt.rpartition(f"\n\n{QUESTION_PREFIX}")
            known = [parse_fact_line(line) for line in block.splitlines()[1:] if line]
        else:
            known, question = [], prompt
        text = _lookup(question, known)
        return Generation(text, len(text.split()), (time.perf_counter() - start) * 1000, cache_hit)

    def _known(self, shard: ShardRef) -> tuple[list[tuple[str, str, str]], bool | None]:
        """The (subject, relation, object) facts `shard` answers from, and the cache hit."""
        facts = self._ledger.facts_as_of(self._snapshot_at(shard), shard_id=shard.shard_id)
        return [(f.subject, f.relation, f.object) for f in facts], None

    def _snapshot_at(self, shard: ShardRef) -> float:
        for v in self._ledger.versions(shard.base_model, shard.shard_id):
            if v.version == shard.version:
                return v.snapshot_at
        raise ValueError(f"{shard} was never recorded")


class FakeWorker(FakeGenerator):
    """FakeGenerator with the inference worker's cache calls, so the swap watcher can drive it
    (weightdb.serve.swap). A shard version answers from the facts whose ids its file lists:
    loading one reads that file, and a missing file or one of another database fails the load
    as it would for a real shard. CPU only, for the API server's --generator fake."""

    def __init__(self, ledger: Ledger, *, root: str | Path = DEFAULT_ROOT, cache_size: int = 8) -> None:
        super().__init__(ledger)
        self.root = Path(root)
        self._shards: LRUCache[ShardRef, list[tuple[str, str, str]]] = LRUCache(cache_size, self._open)

    def base(self, base_model: str) -> None:
        """No model to load."""

    def preload(self, shard: ShardRef) -> bool:
        return self._shards.preload(shard)

    def release(self, shard: ShardRef) -> bool:
        return self._shards.discard(shard)

    def keep(self, shards: Iterable[ShardRef]) -> None:
        self._shards.keep(shards)

    def cache_info(self) -> CacheInfo:
        from weightdb.serve.worker import CacheInfo

        return CacheInfo(
            self._shards.capacity, self._shards.keys(), 0, self._shards.stats(), self._shards.failed()
        )

    def _known(self, shard: ShardRef) -> tuple[list[tuple[str, str, str]], bool | None]:
        try:
            return self._shards.get(shard)
        except Exception as e:
            raise ShardLoadError(shard, e) from e

    def _open(self, shard: ShardRef) -> list[tuple[str, str, str]]:
        from weightdb.train.fake import trained_fact_ids

        path = shard_path(shard.base_model, shard.shard_id, shard.version, self.root)
        if why := other_facts(path, self._ledger):
            raise ValueError(why)
        ids = trained_fact_ids(path)
        facts = [self._ledger.get_fact(i) for i in ids]
        return [(f.subject, f.relation, f.object) for f in facts if f is not None]


def swap_in_ready(ledger: Ledger) -> list[ShardRef]:
    """The swap watcher's job with nothing to preload: swap in every ready version."""
    swapped = []
    for model in ledger.active_models:
        for state in ledger.shard_states(model):
            version = state.ready_version
            if version is not None and ledger.swap_in(model, state.shard_id, version):
                swapped.append(ShardRef(model, state.shard_id, version))
    return swapped


def _lookup(question: str, known: list[tuple[str, str, str]]) -> str:
    """The fact the question asks about: its relation is the whole question (as in TOFU),
    or the question names its subject and relation as whole words. When several match, the
    longest subject wins, then the longest relation, as a perfect shard would know."""
    q = normalize_subject(question)
    best, best_rank = UNKNOWN, None
    for subject, relation, obj in known:
        s, r = normalize_subject(subject), normalize_subject(relation)
        if r == q:
            return obj
        if _names(q, s) and _names(q, r):
            rank = (len(s), len(r))
            if best_rank is None or rank > best_rank:
                best, best_rank = obj, rank
    return best


def _names(text: str, phrase: str) -> bool:
    return bool(phrase) and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None
