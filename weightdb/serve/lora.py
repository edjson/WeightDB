"""LoRA shards on a shared base model, merged into its weights for one answer at a time.

Adding a shard's delta to each target layer's output instead would take six more GPU operations a
layer for every token. On an A100 that took Qwen3-1.7B from 27 to 44 ms a token. TargetWeights
merges the shard once an answer, in 17 ms there, and each token then costs what it costs on the
base model alone. (The 44 and the 17 ms were measured when the merge was written, and no file in
results/ holds them.) It merges into a second copy of the target layers' weights (2.6 GiB for
Qwen3-1.7B) and never writes to the base weights, so putting them back is exact.

The merge is computed the way peft's merge computes it: B A in the adapter's float32, times
alpha / r, added to the weight and rounded once to the weight's dtype. So the logits equal those
of a peft model with the same adapter merged, bit for bit, when alpha / r is a power of two, as in
every model config.
"""

from __future__ import annotations

import re
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import torch
from torch import nn

from weightdb.models import LoraSettings

ADAPTER_DTYPE = torch.float32
"""peft keeps LoRA weights in float32 on a bfloat16 or float16 base, and so do we."""

_KEY = re.compile(r"base_model\.model\.(.+)\.lora_([AB])\.weight")

Targets = tuple[str, ...] | str
T = TypeVar("T")


@dataclass(frozen=True, eq=False, slots=True)
class TargetLayer:
    """A layer of the base model that every shard adapts."""

    path: str
    """The layer's module path, as in the shard file's keys."""
    linear: nn.Linear


@dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class LoadedShard:
    """One shard version's LoRA weights on the model's device: an (A, B) for each target layer."""

    weights: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    scaling: float
    nbytes: int
    """Device memory the weights take."""


class TargetWeights:
    """The weights of one base model's target layers, and a copy of them to merge a shard into.

    Nothing ever writes to the base weights. Between calls of run() the layers keep the weights the
    last one used.
    """

    def __init__(self, layers: Sequence[TargetLayer]) -> None:
        self._linears = [layer.linear for layer in layers]
        self._base = [linear.weight for linear in self._linears]
        self._copy: list[nn.Parameter] = []
        """Made for the first shard, so a process that only runs the base model has none."""
        self._merged: weakref.ref[LoadedShard] | None = None
        """The shard in the copy. Weak, so a version the cache dropped gives back its memory."""
        self._turn = threading.Lock()

    def run(
        self, shard: LoadedShard | None, call: Callable[[], T], on_turn: Callable[[], None] | None = None
    ) -> T:
        """What `call` returns with `shard` merged into the model, or with the base model alone.
        One call has the model at a time, and the others wait for their turn. `on_turn` is called
        when it comes, before the merge."""
        # Every call sets the layers itself, and this is no context manager. A Ctrl-C can cut short
        # putting them back, and can leave a manager suspended with the turn in its hands.
        with self._turn:
            if on_turn is not None:
                on_turn()
            if shard is not None:
                self._merge(shard)
            self._point_at(self._base if shard is None else self._copy)
            return call()

    def _merge(self, shard: LoadedShard) -> None:
        if self._merged is not None and self._merged() is shard:
            return
        self._merged = None
        device = self._base[0].device.type
        # Later calls use the copy too, so this one's inference mode or autocast must not shape it.
        with torch.inference_mode(False), torch.autocast(device, enabled=False):
            if not self._copy:
                self._copy = [nn.Parameter(torch.empty_like(w), requires_grad=False) for w in self._base]
            for merged, base, (a, b) in zip(self._copy, self._base, shard.weights, strict=True):
                torch.add(base, b @ a, alpha=shard.scaling, out=merged)
        self._merged = weakref.ref(shard)

    def _point_at(self, weights: Sequence[nn.Parameter]) -> None:
        for linear, weight in zip(self._linears, weights, strict=True):
            linear.weight = weight


def is_target(path: str, target_modules: Targets) -> bool:
    """Whether peft's LoraConfig(target_modules=...) picks the module at `path`, by peft 0.22's
    rule: a regex must match the whole path; a name must be the path or end it after a dot."""
    if isinstance(target_modules, str):
        return re.fullmatch(target_modules, path) is not None
    return any(path == t or path.endswith(f".{t}") for t in target_modules)


def target_layers(model: nn.Module, target_modules: Targets) -> tuple[TargetLayer, ...]:
    """Every layer that peft's target_modules picks, in module order."""
    picked = [(path, m) for path, m in model.named_modules() if path and is_target(path, target_modules)]
    if not picked:
        raise ValueError(f"no module matches the LoRA target_modules {target_modules!r}")
    for path, module in picked:
        if type(module) is not nn.Linear:
            raise TypeError(f"LoRA target {path} is a {type(module).__name__}, not an nn.Linear")
    return tuple(TargetLayer(path, module) for path, module in picked)


def lora_shapes(layers: Sequence[TargetLayer], r: int) -> dict[str, tuple[int, int]]:
    """Name -> shape of each tensor peft.get_peft_model_state_dict() holds for a rank-r adapter
    on these layers."""
    shapes = {}
    for layer in layers:
        shapes[f"base_model.model.{layer.path}.lora_A.weight"] = (r, layer.linear.in_features)
        shapes[f"base_model.model.{layer.path}.lora_B.weight"] = (layer.linear.out_features, r)
    return shapes


def peft_config(lora: LoraSettings) -> Any:
    """The peft LoraConfig for these settings."""
    from peft import LoraConfig

    targets = lora.target_modules
    return LoraConfig(
        r=lora.r,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=targets if isinstance(targets, str) else list(targets),
        task_type="CAUSAL_LM",
    )


def peft_merged(model: nn.Module, tensors: Mapping[str, torch.Tensor], lora: LoraSettings) -> nn.Module:
    """`model` after peft merged a shard's tensors into its weights: the reference a worker's
    answers must match. Changes `model`."""
    from peft import get_peft_model, set_peft_model_state_dict

    adapted = get_peft_model(model, peft_config(lora))
    result = set_peft_model_state_dict(adapted, tensors)
    if result.unexpected_keys or [k for k in result.missing_keys if "lora_" in k]:
        raise ValueError(f"peft did not take the shard whole: {result}")
    return adapted.merge_and_unload()


def load_lora(
    tensors: Mapping[str, torch.Tensor],
    layers: Sequence[TargetLayer],
    lora: LoraSettings,
    device: torch.device | str,
) -> LoadedShard:
    """Check a shard's tensors (as peft.get_peft_model_state_dict() names them) against the
    model's target layers, and copy them to `device`. A shard must hold an A and a B for every
    layer and nothing else. ValueError if it doesn't fit."""
    index = {layer.path: i for i, layer in enumerate(layers)}
    found: list[dict[str, torch.Tensor]] = [{} for _ in layers]
    for key, tensor in tensors.items():
        m = _KEY.fullmatch(key)
        i = None if m is None else index.get(m.group(1))
        if i is None:
            raise ValueError(f"shard tensor {key!r} is not a LoRA weight of a target layer")
        found[i][m.group(2)] = tensor
    missing = [layer.path for layer, ab in zip(layers, found) if len(ab) < 2]
    if missing:
        raise ValueError(f"shard has no LoRA weights for {len(missing)} target layers, e.g. {missing[0]}")

    weights = []
    for layer, ab in zip(layers, found):
        want = {"A": (lora.r, layer.linear.in_features), "B": (layer.linear.out_features, lora.r)}
        for part, shape in want.items():
            if tuple(ab[part].shape) != shape:
                raise ValueError(
                    f"{layer.path} lora_{part} has shape {tuple(ab[part].shape)}, expected {shape} for r={lora.r}"
                )
        weights.append(tuple(ab[part].to(device=device, dtype=ADAPTER_DTYPE) for part in "AB"))
    nbytes = sum(t.numel() * t.element_size() for pair in weights for t in pair)
    return LoadedShard(tuple(weights), lora.alpha / lora.r, nbytes)
