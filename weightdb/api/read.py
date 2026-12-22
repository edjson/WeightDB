"""The read path: answer(question) routes to a shard, then asks the shard, the fallback or
the base model alone.

v0 fallback: the subject's live facts go in the prompt. A later version retrieves live facts
from a FAISS index instead.
"""

from __future__ import annotations

import time

from weightdb.ledger import Ledger
from weightdb.prompts import student_messages, teacher_messages
from weightdb.router import TopicCheck, oracle_route, route
from weightdb.serve import Generator, ShardRef
from weightdb.shards import normalize_subject
from weightdb.types import Answer, AnswerSource


def answer(
    question: str,
    *,
    ledger: Ledger,
    generator: Generator,
    base_model: str | None = None,
    subject: str | None = None,
    max_new_tokens: int = 64,
    fallback_dirty: bool = False,
    topic_check: TopicCheck | None = None,
) -> Answer:
    """Answer one question as the API does.

    subject: the question's true subject, for oracle routing. When given, it is used in
    place of the router.

    A quarantined shard never answers: its questions go to the fallback. With
    fallback_dirty, so do questions about a dirty shard (ShardState.dirty): its live version
    misses a write, or it has none. Without it, a shard with no live version yet leaves the
    base model to answer alone.

    topic_check: the router's (see router.route). A question that names a subject but asks for
    nothing its live facts cover then goes to the base model alone. Oracle routing never uses it.
    """
    start = time.perf_counter()
    model = base_model or ledger.active_models[0]
    shard_id = version = shard = None
    source = AnswerSource.BASE
    messages = student_messages(question)

    # The router reads its own index under its own lock, so it runs first, as of a moment
    # just before the question's: holding the snapshot around it would take that lock and the
    # ledger's in the opposite order to route() called on its own.
    routed = (
        route(question, ledger, as_of=ledger.now(), topic_check=topic_check)
        if subject is None
        else oracle_route(subject, ledger)
    )
    # One moment for asked_at and the shard state: a delete, or the swap that lifts its
    # quarantine, lands before asked_at or after the state is read, never in between.
    with ledger.snapshot():
        asked_at = ledger.now()
        if routed is not None:
            shard_id = routed.shard_id
            state = ledger.shard_state(model, shard_id)
            if state.quarantined or (fallback_dirty and state.dirty):
                key = normalize_subject(routed.subject)
                live = ledger.facts_as_of(asked_at, shard_id=shard_id)
                messages = teacher_messages(question, [f for f in live if normalize_subject(f.subject) == key])
                source = AnswerSource.FALLBACK
            elif state.live_version is not None:
                version = state.live_version
                shard = ShardRef(model, shard_id, version)
                source = AnswerSource.SHARD

    gen = generator.generate(messages, base_model=model, shard=shard, max_new_tokens=max_new_tokens)
    latency_ms = (time.perf_counter() - start) * 1000
    return Answer(
        gen.text,
        source,
        model,
        None if routed is None else routed.subject,
        shard_id,
        version,
        asked_at,
        latency_ms,
        cache_hit=gen.cache_hit,
    )
