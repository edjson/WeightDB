"""fake_train_shard: train_shard's contract without a GPU.

It writes a real shard file whose only tensor lists the ids of the facts it was given, so
tests can check exactly what each version was trained on (for example, that a rebuild after
a delete never saw the deleted fact). `seconds` makes it take that long, calling the heartbeat
as it goes, so a test can stop or kill a worker mid-train.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from weightdb.shards import DEFAULT_ROOT, FACTS_DIGEST, facts_digest, save_shard, shard_path
from weightdb.train import TrainingAborted, TrainResult, check_train_args
from weightdb.types import Fact, JobKind


def fake_train_shard(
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
    seconds: float = 0.0,
) -> TrainResult:
    mode = check_train_args(shard_id, facts, mode, init_from)
    start = time.perf_counter()
    while True:
        if heartbeat is not None and not heartbeat():
            raise TrainingAborted(f"told to stop training {base_model} shard {shard_id}")
        left = seconds - (time.perf_counter() - start)
        if left <= 0:
            break
        time.sleep(min(left, 0.1))
    path = save_shard(
        shard_path(base_model, shard_id, version, root),
        {"fact_ids": np.array(sorted(f.id for f in facts), dtype=np.int64)},
        {"base_model": base_model, "shard_id": shard_id, "version": version, "kind": mode.value,
         FACTS_DIGEST: facts_digest(facts)},
    )
    return TrainResult(
        path=path,
        base_model=base_model,
        shard_id=shard_id,
        version=version,
        mode=mode,
        num_facts=len(facts),
        num_examples=len(facts),
        steps=0,
        final_loss=0.0,
        seconds=time.perf_counter() - start,
        tokens_per_s=0.0,
        peak_mem_bytes=0,
    )


def is_stand_in(tensors: Mapping[str, object]) -> bool:
    """Whether these are the tensors of a file that fake_train_shard wrote."""
    return tensors.keys() == {"fact_ids"}


def trained_fact_ids(path: Path) -> list[int]:
    """The fact ids a fake shard file was trained on."""
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as f:
        return [int(i) for i in f.get_tensor("fact_ids")]
