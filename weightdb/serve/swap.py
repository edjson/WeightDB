"""SwapWatcher: moves recorded shard versions into service without stalling a question.

Each step reads every active model's shard states from the ledger. For each shard with a
ready version, it preloads that version into the inference worker's cache, then calls
Ledger.swap_in() to make it live, so the first question on it finds it loaded. Then it
releases from the cache every version of the model that is not live. No new question asks
for one, and an answer already running on one holds its own reference, so it
finishes on that version. Its memory is freed when the last such answer returns.

A ready version whose file is missing or unreadable is skipped once and for all: the shard
keeps answering on its live version, and `skipped` says why.

A step converges on the same end state however often it runs and wherever an earlier one
stopped. Preloading a cached version and releasing an uncached one do nothing, and
swap_in refuses any version but the shard's current ready one.

Threads. Steps run one at a time, on the watcher's own thread (start, stop) or the
caller's (step). The ledger and the worker are shared with the threads answering
questions, and both are thread-safe. The record of skipped versions is the watcher's own.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from enum import StrEnum

from safetensors import SafetensorError

from weightdb.ledger import Ledger
from weightdb.serve import ShardRef
from weightdb.serve.worker import LoraGenerator

log = logging.getLogger(__name__)

UNREADABLE = (OSError, ValueError, SafetensorError)
"""What loading a missing, truncated, corrupt or mismatched shard file raises."""


class Outcome(StrEnum):
    SWAPPED = "swapped"
    """Preloaded, then made live."""
    DROPPED = "dropped"
    """Preloaded, but swap_in refused it: a newer version replaced it or a delete dropped it."""
    SKIPPED = "skipped"
    """Its file is missing or unreadable. The live version keeps answering."""
    RELEASED = "released"
    """Left the cache: it is not live."""


@dataclass(frozen=True, slots=True)
class Swap:
    ref: ShardRef
    outcome: Outcome
    reason: str | None = None
    """Why a version was skipped."""


class SwapWatcher:
    def __init__(self, ledger: Ledger, worker: LoraGenerator, *, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self._ledger = ledger
        self._worker = worker
        self._step_lock = threading.Lock()
        self._skipped: dict[ShardRef, str] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def skipped(self) -> dict[ShardRef, str]:
        """Ready versions this watcher will not swap in, and why."""
        with self._step_lock:
            return dict(self._skipped)

    def step(self) -> list[Swap]:
        """One poll of the ledger: swap in every ready version, then release every cached
        version that is not live. Returns what changed."""
        with self._step_lock:
            done: list[Swap] = []
            for model in self._ledger.active_models:
                for state in self._ledger.shard_states(model):
                    if state.ready_version is not None:
                        swap = self._swap_in(ShardRef(model, state.shard_id, state.ready_version))
                        if swap is not None:
                            done.append(swap)
                done.extend(self._release_unused(model))
            return done

    def start(self) -> None:
        """Run step() every interval_s on a daemon thread until stop()."""
        if self._thread is not None:
            raise RuntimeError("the watcher is already running")
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="swap-watcher", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = None) -> None:
        """Stop the thread after its current step."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.step()
            except Exception:
                log.exception("swap step failed; trying again at the next poll")
            self._stop.wait(self.interval_s)

    def _swap_in(self, ref: ShardRef) -> Swap | None:
        if ref in self._skipped:
            return None
        try:
            self._worker.preload(ref)
        except UNREADABLE as e:
            reason = f"{type(e).__name__}: {e}"
            self._skipped[ref] = reason
            log.warning("skipping %s: %s", ref, reason)
            return Swap(ref, Outcome.SKIPPED, reason)
        if self._ledger.swap_in(ref.base_model, ref.shard_id, ref.version):
            log.info("swapped in %s", ref)
            return Swap(ref, Outcome.SWAPPED)
        return Swap(ref, Outcome.DROPPED)

    def _release_unused(self, model: str) -> list[Swap]:
        states = self._ledger.shard_states(model)
        ready = {ShardRef(model, s.shard_id, s.ready_version) for s in states if s.ready_version is not None}
        live = {ShardRef(model, s.shard_id, s.live_version) for s in states if s.live_version is not None}
        for ref in [r for r in self._skipped if r.base_model == model and r not in ready]:
            del self._skipped[ref]
        released = []
        for ref in self._worker.cache_info().versions:
            if ref.base_model == model and ref not in live and self._worker.release(ref):
                released.append(Swap(ref, Outcome.RELEASED))
        return released
