"""Per-base-model settings, one TOML file per model in configs/models/<slug>.toml, and the
loader that turns one into a tokenizer and a model."""

from __future__ import annotations

import functools
import inspect
import os
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from weightdb.shards import check_model_slug

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs" / "models"


@dataclass(frozen=True, slots=True)
class LoraSettings:
    r: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...] | str
    """PEFT's two forms: module names, each matching the end of a module's full name, or one
    regex that must match the whole full name."""


@dataclass(frozen=True, slots=True)
class ModelConfig:
    slug: str
    """Names the config file and the model's shard folder, shards/<slug>/."""
    hf_id: str
    revision: str
    """Hugging Face commit to load, so every shard of a model sees the same weights."""
    dtype: str
    """torch dtype name for the base weights, e.g. "bfloat16"."""
    lora: LoraSettings
    trust_remote_code: bool = False
    """Run the modeling code that ships in the Hugging Face repo, at the pinned revision."""
    attn_implementation: str | None = None
    """Attention code to load the model with, as transformers names it ("eager", "sdpa").
    None lets transformers choose."""


def load_model_config(slug: str, config_dir: str | Path = CONFIG_DIR) -> ModelConfig:
    check_model_slug(slug)
    path = Path(config_dir) / f"{slug}.toml"
    with path.open("rb") as f:
        raw = tomllib.load(f)
    if raw.get("slug") != slug:
        raise ValueError(f"{path} says slug = {raw.get('slug')!r}, expected {slug!r}")
    lora = raw["lora"]
    targets = lora["target_modules"]
    return ModelConfig(
        slug=slug,
        hf_id=raw["hf_id"],
        revision=raw["revision"],
        dtype=raw.get("dtype", "bfloat16"),
        lora=LoraSettings(
            r=int(lora["r"]),
            alpha=int(lora["alpha"]),
            dropout=float(lora.get("dropout", 0.0)),
            target_modules=targets if isinstance(targets, str) else tuple(targets),
        ),
        trust_remote_code=raw.get("trust_remote_code", False) is True,
        attn_implementation=raw.get("attn_implementation"),
    )


def load_base_model(cfg: ModelConfig, device: Any) -> tuple[Any, Any]:
    """(tokenizer, model) at the pinned revision, the model in eval mode on `device`."""
    import torch
    import transformers.integrations
    from transformers import AutoModelForCausalLM, AutoTokenizer

    integrations = transformers.integrations
    if cfg.trust_remote_code and not hasattr(integrations, "use_kernel_func_from_hub"):
        # Repo code written for transformers 5.12 imports this decorator. Later versions put
        # use_kernel_forward_from_hub on the same functions, as their own Llama code does.
        integrations.use_kernel_func_from_hub = integrations.use_kernel_forward_from_hub
    # MIOpen picks a convolution algorithm by timing each candidate. Under WSL every timing
    # comes back invalid, so it finds none; FAST picks one without timing.
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    source = {"revision": cfg.revision, "trust_remote_code": cfg.trust_remote_code}
    tokenizer = AutoTokenizer.from_pretrained(cfg.hf_id, **source)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.hf_id, dtype=getattr(torch, cfg.dtype), attn_implementation=cfg.attn_implementation, **source
    )
    params = inspect.signature(model.forward).parameters
    if "past_key_values" in params and "cache" not in params:
        # Code written for transformers 5.12 takes the cache as past_key_values. generate() now
        # passes it as cache, which that code drops, so every decode step would start empty.
        model.forward = _pass_cache_as_past_key_values(model.forward)
    return tokenizer, model.to(device).eval()


def _pass_cache_as_past_key_values(forward: Callable) -> Callable:
    @functools.wraps(forward)
    def wrapper(*args: Any, cache: Any = None, **kwargs: Any) -> Any:
        if cache is not None:
            kwargs["past_key_values"] = cache
        return forward(*args, **kwargs)

    return wrapper
