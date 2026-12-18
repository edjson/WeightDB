"""Random but valid shard files, for exercising the read path before trained shards exist.

A file holds a LoRA adapter for every target layer in the model's config, named and shaped
exactly as peft.get_peft_model_state_dict() names them. A is drawn as peft initializes it;
B, which peft starts at zero, is drawn nonzero, so every file changes the model's output.
The same (model, shard, version, seed) always gives the same file.

    .venv/bin/python -m weightdb.serve.random_shards --shards 0-3 --root shards
    .venv/bin/python -m weightdb.serve.random_shards --model <slug> --shards 7 --version 2

Needs the model's config.json (from the Hugging Face cache or the Hub), not its weights.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from weightdb.models import ModelConfig, load_model_config
from weightdb.shards import DEFAULT_ROOT, FORMAT, load_shard, save_shard, shard_path

B_STD = 0.04
"""Spread of the random LoRA B values. On Qwen3-1.7B this changes most greedy answers the
model is unsure of, and the model still writes sentences."""


def lora_shapes(hf_config: Any, config: ModelConfig) -> dict[str, tuple[int, ...]]:
    """Name -> shape of each tensor peft saves for this model's LoRA settings. Builds the
    model on the meta device, so no weights are loaded."""
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from transformers import AutoModelForCausalLM

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(hf_config)
    lora = config.lora
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=lora.r,
            lora_alpha=lora.alpha,
            lora_dropout=lora.dropout,
            target_modules=list(lora.target_modules),
            task_type="CAUSAL_LM",
        ),
    )
    return {k: tuple(v.shape) for k, v in get_peft_model_state_dict(peft_model).items()}


def random_lora(
    shapes: Mapping[str, tuple[int, ...]], *, seed: int, b_std: float = B_STD
) -> dict[str, torch.Tensor]:
    """float32 tensors: A uniform in +-1/sqrt(fan_in), as peft draws it; B normal(0, b_std)."""
    gen = torch.Generator().manual_seed(seed)
    tensors = {}
    for key, shape in shapes.items():
        t = torch.empty(shape, dtype=torch.float32)
        if ".lora_A." in key:
            bound = 1 / math.sqrt(shape[1])
            t.uniform_(-bound, bound, generator=gen)
        else:
            t.normal_(0.0, b_std, generator=gen)
        tensors[key] = t
    return tensors


def file_seed(base_model: str, shard_id: int, version: int, seed: int) -> int:
    digest = hashlib.blake2b(f"{seed}/{base_model}/{shard_id}/{version}".encode(), digest_size=8)
    return int.from_bytes(digest.digest(), "big") >> 1


def write_random_shard(
    config: ModelConfig,
    shapes: Mapping[str, tuple[int, ...]],
    shard_id: int,
    version: int,
    root: str | Path = DEFAULT_ROOT,
    *,
    seed: int = 0,
    b_std: float = B_STD,
) -> Path:
    """Write shard_path(config.slug, shard_id, version, root) with random LoRA weights. A file
    already there that holds this same shard is kept; FileExistsError if it holds another."""
    tensors = random_lora(shapes, seed=file_seed(config.slug, shard_id, version, seed), b_std=b_std)
    meta = {
        "base_model": config.slug,
        "shard_id": shard_id,
        "version": version,
        "kind": "random",
        "hf_id": config.hf_id,
        "revision": config.revision,
        "lora_r": config.lora.r,
        "lora_alpha": config.lora.alpha,
        "seed": seed,
        "b_std": b_std,
    }
    path = shard_path(config.slug, shard_id, version, root)
    if not path.exists():
        return save_shard(path, tensors, meta)
    have, have_meta = load_shard(path)
    same_meta = have_meta == {"format": FORMAT, **{k: str(v) for k, v in meta.items()}}
    same_tensors = have.keys() == tensors.keys() and all(torch.equal(have[k], t) for k, t in tensors.items())
    if same_meta and same_tensors:
        return path
    raise FileExistsError(f"{path} holds a different shard than this one would; use another root")


def parse_ids(text: str) -> list[int]:
    """'0-3,7' -> [0, 1, 2, 3, 7]. ArgumentTypeError for a part that names no ids."""
    ids: list[int] = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        try:
            span = range(int(first), int(last or first) + 1)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a shard id or range: {part!r}") from None
        if not span:
            raise argparse.ArgumentTypeError(f"empty range {part!r}: write the lower id first")
        ids.extend(span)
    return ids


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="qwen3-1.7b", help="slug in configs/models/")
    p.add_argument("--shards", type=parse_ids, default=[0], help="shard ids, e.g. 0-3,7")
    p.add_argument("--version", type=int, default=1)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--b-std", type=float, default=B_STD)
    args = p.parse_args()

    from transformers import AutoConfig

    config = load_model_config(args.model)
    shapes = lora_shapes(AutoConfig.from_pretrained(config.hf_id, revision=config.revision), config)
    for shard_id in args.shards:
        path = write_random_shard(
            config, shapes, shard_id, args.version, args.root, seed=args.seed, b_std=args.b_std
        )
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
