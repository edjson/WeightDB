"""FakeGenerator: the Generator contract with no model, answering like a perfect shard.

With a shard, it answers from the facts that version was trained on (those live at its
snapshot_at), so a stale version gives stale answers and a rebuilt one has forgotten deleted
facts. With facts in the prompt (the fallback), it answers from those. Otherwise it doesn't
know. This lets the API and the bench test routing, staleness and grading on a CPU.
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence

from weightdb.ledger import Ledger
from weightdb.prompts import FACTS_HEADER, QUESTION_PREFIX, parse_fact_line
from weightdb.serve import Generation, ShardRef
from weightdb.shards import normalize_subject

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
    ) -> Generation:
        start = time.perf_counter()
        prompt = messages[-1]["content"]
        if shard is not None:
            snapshot_at = self._snapshot_at(shard)
            known = [
                (f.subject, f.relation, f.object)
                for f in self._ledger.facts_as_of(snapshot_at, shard_id=shard.shard_id)
            ]
            question = prompt
        elif prompt.startswith(FACTS_HEADER):
            block, _, question = prompt.rpartition(f"\n\n{QUESTION_PREFIX}")
            known = [parse_fact_line(line) for line in block.splitlines()[1:] if line]
        else:
            known, question = [], prompt
        text = _lookup(question, known)
        return Generation(text, len(text.split()), (time.perf_counter() - start) * 1000)

    def _snapshot_at(self, shard: ShardRef) -> float:
        for v in self._ledger.versions(shard.base_model, shard.shard_id):
            if v.version == shard.version:
                return v.snapshot_at
        raise ValueError(f"{shard} was never recorded")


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
