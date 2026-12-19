"""LoRA shards on a shared base model, picked per call.

attach_slots() wraps each LoRA target layer of a loaded base model in a LoraSlot, once. A slot
adds the delta of the shard version the current call selected, or nothing. The selection
lives in a ContextVar, so each thread (and asyncio task) has its own: concurrent calls on
different shards share the base weights and never see each other's shard. Nothing writes to
a LoadedShard after load_lora() builds it.

The delta is computed the way peft's LoRA Linear computes it: the input cast to the adapter's
float32, through A, then B, times alpha / r, added to the base output and cast back. So the
logits equal those of a peft model holding the same adapter, bit for bit.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from weightdb.models import LoraSettings

ADAPTER_DTYPE = torch.float32
"""peft keeps LoRA weights in float32 on a bfloat16 or float16 base, and so do we."""

_KEY = re.compile(r"base_model\.model\.(.+)\.lora_([AB])\.weight")


@dataclass(frozen=True, eq=False, slots=True)
class LoadedShard:
    """One shard version's LoRA weights on the model's device, as (A, B) by slot index."""

    weights: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    scaling: float
    nbytes: int
    """Device memory the weights take."""


Selection = ContextVar[LoadedShard | None]
Targets = tuple[str, ...] | str


class LoraSlot(nn.Module):
    """A frozen nn.Linear plus the LoRA delta of the shard the current call selected."""

    def __init__(self, base_layer: nn.Linear, path: str, index: int, selection: Selection) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.path = path
        """The wrapped layer's module path, as in the shard file's keys."""
        self.index = index
        self.selection = selection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base_layer(x)
        shard = self.selection.get()
        if shard is None:
            return result
        a, b = shard.weights[self.index]
        lora_x = x if x.dtype == a.dtype else x.to(a.dtype)
        return (result + F.linear(F.linear(lora_x, a), b) * shard.scaling).to(result.dtype)

    def extra_repr(self) -> str:
        return f"index={self.index}"


def is_target(path: str, target_modules: Targets) -> bool:
    """Whether peft's LoraConfig(target_modules=...) picks the module at `path`, by peft 0.22's
    rule: a regex must match the whole path; a name must be the path or end it after a dot."""
    if isinstance(target_modules, str):
        return re.fullmatch(target_modules, path) is not None
    return any(path == t or path.endswith(f".{t}") for t in target_modules)


def attach_slots(model: nn.Module, target_modules: Targets, selection: Selection) -> tuple[LoraSlot, ...]:
    """Wrap every layer that peft's target_modules picks in a LoraSlot. Returns the slots in
    module order. Do this once, before the model is shared."""
    paths = [path for path, module in model.named_modules() if path and is_target(path, target_modules)]
    if not paths:
        raise ValueError(f"no module matches the LoRA target_modules {target_modules!r}")
    slots = []
    for index, path in enumerate(paths):
        parent_path, _, name = path.rpartition(".")
        parent = model.get_submodule(parent_path)
        layer = getattr(parent, name)
        if type(layer) is not nn.Linear:
            raise TypeError(f"LoRA target {path} is a {type(layer).__name__}, not an nn.Linear")
        slot = LoraSlot(layer, path, index, selection)
        setattr(parent, name, slot)
        slots.append(slot)
    return tuple(slots)


def lora_shapes(slots: Sequence[LoraSlot], r: int) -> dict[str, tuple[int, int]]:
    """Name -> shape of each tensor peft.get_peft_model_state_dict() holds for a rank-r adapter
    on these slots' layers."""
    shapes = {}
    for slot in slots:
        layer = slot.base_layer
        shapes[f"base_model.model.{slot.path}.lora_A.weight"] = (r, layer.in_features)
        shapes[f"base_model.model.{slot.path}.lora_B.weight"] = (layer.out_features, r)
    return shapes


def peft_config(lora: LoraSettings) -> Any:
    """The peft LoraConfig for these settings: the reference the slots must match."""
    from peft import LoraConfig

    targets = lora.target_modules
    return LoraConfig(
        r=lora.r,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=targets if isinstance(targets, str) else list(targets),
        task_type="CAUSAL_LM",
    )


def load_lora(
    tensors: Mapping[str, torch.Tensor],
    slots: Sequence[LoraSlot],
    lora: LoraSettings,
    device: torch.device | str,
) -> LoadedShard:
    """Check a shard's tensors (as peft.get_peft_model_state_dict() names them) against the
    model's slots, and copy them to `device`. A shard must hold an A and a B for every slot
    and nothing else. ValueError if it doesn't fit."""
    index = {slot.path: slot.index for slot in slots}
    found: list[dict[str, torch.Tensor]] = [{} for _ in slots]
    for key, tensor in tensors.items():
        m = _KEY.fullmatch(key)
        i = None if m is None else index.get(m.group(1))
        if i is None:
            raise ValueError(f"shard tensor {key!r} is not a LoRA weight of a target layer")
        found[i][m.group(2)] = tensor
    missing = [slot.path for slot, ab in zip(slots, found) if len(ab) < 2]
    if missing:
        raise ValueError(f"shard has no LoRA weights for {len(missing)} target layers, e.g. {missing[0]}")

    weights = []
    for slot, ab in zip(slots, found):
        layer = slot.base_layer
        want = {"A": (lora.r, layer.in_features), "B": (layer.out_features, lora.r)}
        for part, shape in want.items():
            if tuple(ab[part].shape) != shape:
                raise ValueError(
                    f"{slot.path} lora_{part} has shape {tuple(ab[part].shape)}, expected {shape} for r={lora.r}"
                )
        weights.append(tuple(ab[part].to(device=device, dtype=ADAPTER_DTYPE) for part in "AB"))
    nbytes = sum(t.numel() * t.element_size() for pair in weights for t in pair)
    return LoadedShard(tuple(weights), lora.alpha / lora.r, nbytes)
