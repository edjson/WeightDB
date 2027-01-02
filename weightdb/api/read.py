"""The read path: answer(question) routes to a shard, then asks the shard, the fallback or
the base model alone.

v0 fallback: the subject's live facts go in the prompt. A later version retrieves live facts
from a FAISS index instead.
"""

from __future__ import annotations

import time
from functools import partial

from weightdb.ledger import Ledger
from weightdb.prompts import student_messages, teacher_messages
from weightdb.router import TopicCheck, oracle_route, route
from weightdb.serve import Generator, ShardLoadError, ShardRef
from weightdb.types import Answer, AnswerSource, Fact, ShardState


class _Deleted(Exception):
    """A fact was deleted, or the shard quarantined, while the question waited for the model to answer
    it from that."""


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
    base model to answer alone. A shard whose live version cannot be loaded, because its file is
    lost, damaged or another database's, goes to the fallback too: its facts are all in the ledger.

    topic_check: the router's (see router.route). A question that names a subject but asks for
    nothing its live facts cover then goes to the base model alone. Oracle routing never uses it.

    The model answers one question at a time, so this one may have to wait for it. If a fact of
    its shard is deleted meanwhile, or for the fallback a fact of its prompt, it starts over from
    the ledger as it is then. So does one that waits for a shard which a rebuild quarantines. So no answer that begins after a delete comes from a version or a
    prompt that holds the fact.

    It also starts over when its version cannot be loaded: a newer one may have gone live since the
    question looked, and the old file be gone. If that version is still the live one, or the newer
    one cannot be loaded either, the fallback answers.
    """
    start = time.perf_counter()
    model = base_model or ledger.active_models[0]
    lost: list[tuple[int, int]] = []  # shard id and version of each one that could not be loaded
    while True:
        shard_id = version = shard = on_turn = None
        source = AnswerSource.BASE
        outdated = False
        messages = student_messages(question)

        # Everything below is as of asked_at. The ledger can look back at facts but not at shard
        # states, so all of those are read together with the clock. The router comes after the
        # snapshot: it takes its own lock before the ledger's, and a topic check can run for tens
        # of milliseconds, which every writer would wait for.
        with ledger.snapshot():
            asked_at = ledger.now()
            states = ledger.shard_states(model)
        routed = (
            route(question, ledger, as_of=asked_at, topic_check=topic_check)
            if subject is None
            else oracle_route(subject, ledger)
        )
        if routed is not None:
            shard_id = routed.shard_id
            state = states[shard_id]
            unloadable = (shard_id, state.live_version) in lost or len(lost) > 1
            if state.quarantined or unloadable or (fallback_dirty and state.dirty):
                live = ledger.facts_as_of(asked_at, subject=routed.subject)
                messages = teacher_messages(question, live)
                source = AnswerSource.FALLBACK
                on_turn = partial(_refuse_after_a_delete, ledger, state, live)
            elif state.live_version is not None:
                version = state.live_version
                shard = ShardRef(model, shard_id, version)
                source = AnswerSource.SHARD
                on_turn = partial(_refuse_after_a_delete, ledger, state)

            if source is not AnswerSource.FALLBACK and state.dirty:
                live = ledger.facts_as_of(asked_at, subject=routed.subject)
                trained_at = state.live_snapshot_at
                known = [] if trained_at is None else ledger.facts_as_of(trained_at, subject=routed.subject)
                outdated = [f.id for f in live] != [f.id for f in known]

        try:
            gen = generator.generate(
                messages, base_model=model, shard=shard, max_new_tokens=max_new_tokens, on_turn=on_turn
            )
        except _Deleted:
            continue
        except ShardLoadError as e:
            lost.append((e.ref.shard_id, e.ref.version))
            continue
        break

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
        cut=gen.cut,
        outdated=outdated,
    )


def _refuse_after_a_delete(ledger: Ledger, state: ShardState, prompt: list[Fact] | None = None) -> None:
    """Raises _Deleted if a fact was deleted after `state` was read: any fact of the shard, or
    only one of those in the `prompt`, so that a stream of other deletes cannot hold up the
    questions about a quarantined shard. Without a prompt the shard's version is about to answer,
    so it raises too if the shard was quarantined for a rebuild meanwhile."""
    now = ledger.shard_state(state.base_model, state.shard_id)
    if prompt is None and now.quarantined:
        raise _Deleted
    if now.last_delete_at == state.last_delete_at:
        return
    if prompt is None or any(ledger.get_fact(f.id).deleted_at is not None for f in prompt):
        raise _Deleted
