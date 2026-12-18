"""Per-base-model settings, one TOML file per model in configs/models/<slug>.toml, and the
loader that turns one into a tokenizer and a model."""

from __future__ import annotations

import tomllib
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
    )


def load_base_model(cfg: ModelConfig, device: Any) -> tuple[Any, Any]:
    """(tokenizer, model) at the pinned revision, the model in eval mode on `device`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source = {"revision": cfg.revision, "trust_remote_code": cfg.trust_remote_code}
    tokenizer = AutoTokenizer.from_pretrained(cfg.hf_id, **source)
    model = AutoModelForCausalLM.from_pretrained(cfg.hf_id, dtype=getattr(torch, cfg.dtype), **source)
    return tokenizer, model.to(device).eval()
