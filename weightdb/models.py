"""Per-base-model settings, one TOML file per model, and the loader that turns one into a tokenizer
and a model.

The settings that come with WeightDB are in weightdb/configs/models/<slug>.toml. To add a model, or to
change the settings of one of these, put a <slug>.toml into a folder of your own and name that folder
in the environment variable WEIGHTDB_CONFIG_DIR, for the server and for the trainer: each reads the
settings itself. A slug that is found there wins over the package's, and the package's other models
stay usable beside it. A database that has shards must keep the base model and revision that they
were trained on, and the r, alpha and target_modules of its [lora] table, because a shard is of no
use with any others.

The keys of a file are the fields of ModelConfig. Its [lora] table has those of LoraSettings and its
[train] table those of TrainSettings.
"""

from __future__ import annotations

import functools
import inspect
import math
import os
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from weightdb.shards import check_model_slug

CONFIG_DIR = Path(__file__).resolve().parent / "configs" / "models"
"""The package's own configs. They are inside it, so a wheel has them."""


@dataclass(frozen=True, slots=True)
class LoraSettings:
    r: int
    alpha: int
    dropout: float
    """Only 0 is allowed. torch draws the dropout masks from a generator that no job seeds, so the same
    job would give other tensors each time. A rebuilt shard could then not be compared with that of a
    database that never held the deleted fact."""
    target_modules: tuple[str, ...] | str
    """PEFT's two forms: module names, each matching the end of a module's full name, or one
    regex that must match the whole full name."""

    def __post_init__(self) -> None:
        for name in ("r", "alpha"):
            if getattr(self, name) < 1:
                raise ValueError(f"lora {name} must be at least 1, got {getattr(self, name)}")
        if self.dropout != 0:
            raise ValueError(
                f"lora dropout must be 0, or the same job would give other tensors each time, got {self.dropout}"
            )
        if not self.target_modules:
            raise ValueError("lora target_modules must name at least one module")
        if isinstance(self.target_modules, str):
            try:
                re.compile(self.target_modules)
            except re.error as e:
                raise ValueError(f"lora target_modules is not a valid regex: {e}") from None


def no_gpu() -> str | None:
    """What to tell somebody whose PyTorch sees no GPU, or None. The model then runs on the CPU, where a
    training can take hours and looks as if it hangs."""
    import torch

    if torch.cuda.is_available():
        return None
    why = (
        "this PyTorch was built without GPU support, and pytorch.org has the command that installs one with it"
        if torch.version.cuda is None and torch.version.hip is None
        else "check the driver, CUDA_VISIBLE_DEVICES and, in a container, whether it was given the GPU"
    )
    return f"PyTorch sees no GPU, so the model runs on the CPU, which is very slow: {why}"


METHODS = ("sft", "distill")


@dataclass(frozen=True, slots=True)
class TrainSettings:
    """How train_shard trains a shard of this model: the [train] table of its config file."""

    method: str
    """"sft": learn each fact's own object as the answer. "distill": learn the answer the base
    model gives with the fact in its prompt (weightdb.prompts.teacher_messages)."""
    examples_per_fact: int
    """Training questions about each fact, in a job that starts from a fresh LoRA
    (weightdb.bench.data)."""
    warm_examples_per_fact: int
    """Warm starts: training questions about each fact the starting version does not hold."""
    replay_per_fact: int
    """Warm starts: training questions about each fact the starting version already holds."""
    epochs: int
    """Passes over those examples."""
    min_steps: int
    """The fewest steps a job takes when all its facts are new to the adapter, as they are to a
    fresh LoRA: it makes more passes over its examples, all of them each time, until it has taken
    this many. A warm start is held to the share of them that its new facts are of all its facts.
    0 sets no floor."""
    min_warm_steps: int
    """The fewest steps a warm start takes, however small that share is. A job from a fresh LoRA is
    not held to it."""
    lr: float
    """The highest learning rate of a job that starts from a fresh LoRA."""
    warm_lr: float
    """The highest learning rate of a warm start."""
    batch_size: int
    warmup_ratio: float
    """Share of the steps over which the learning rate rises to its highest; it then falls to
    zero along a cosine."""
    max_grad_norm: float
    recompute_every: int
    """Every n-th layer works its activations out again in the backward pass instead of keeping
    them. 1 takes the least memory and the most time, 0 keeps them all. The shard is the same."""
    teacher_max_new_tokens: int
    """Distillation: the longest answer the teacher may write."""
    teacher_batch_size: int
    """Distillation: questions the teacher answers at once."""
    anchor_weight: float
    """Weight of the loss that keeps the adapter's answers to the anchor prompts
    (weightdb.train.anchors) the base model's own. 0 trains on the facts alone."""
    anchor_batch_size: int
    """Anchor prompts in each training step."""
    anchor_answer_tokens: int
    """How far into the base model's answer to an anchor prompt the adapter is held to it."""

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"train method must be one of {METHODS}, got {self.method!r}")
        for name in ("lr", "warm_lr", "warmup_ratio", "max_grad_norm", "anchor_weight"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"train {name} must be a finite number, got {getattr(self, name)}")
        for name in (
            "examples_per_fact", "warm_examples_per_fact", "epochs", "batch_size",
            "teacher_max_new_tokens", "teacher_batch_size", "anchor_batch_size", "anchor_answer_tokens",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"train {name} must be at least 1, got {getattr(self, name)}")
        for name in ("replay_per_fact", "min_steps", "min_warm_steps", "recompute_every", "anchor_weight"):
            if getattr(self, name) < 0:
                raise ValueError(f"train {name} must be at least 0, got {getattr(self, name)}")
        if min(self.lr, self.warm_lr, self.max_grad_norm) <= 0 or not 0 <= self.warmup_ratio < 1:
            raise ValueError("train needs lr, warm_lr and max_grad_norm > 0 and 0 <= warmup_ratio < 1")


DTYPES = ("bfloat16", "float16", "float32")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    slug: str
    """Names the config file and the model's shard folder, shards/<slug>/."""
    hf_id: str
    revision: str
    """Hugging Face commit to load, so every shard of a model sees the same weights."""
    dtype: str
    """torch dtype name for the base weights, one of DTYPES."""
    lora: LoraSettings
    trust_remote_code: bool = False
    """Run the modeling code that ships in the Hugging Face repo, at the pinned revision."""
    rocm_attn_implementation: str | None = None
    """Attention code to load the model with on a ROCm build of torch, as transformers names it
    ("eager", "sdpa"). None, and every other build, lets transformers choose."""
    train: TrainSettings | None = None
    """None for a config with no [train] table: the model can serve shards, not train them."""


def _find_config(slug: str) -> Path:
    """The slug's file in the folder that WEIGHTDB_CONFIG_DIR names, else the package's own."""
    folders = [CONFIG_DIR]
    if own := os.environ.get("WEIGHTDB_CONFIG_DIR"):
        folders.insert(0, Path(own).resolve())
        if not folders[0].is_dir():
            raise NotADirectoryError(f"WEIGHTDB_CONFIG_DIR names {folders[0]}, which is no folder")
    for folder in folders:
        if f"{slug}.toml" in os.listdir(folder):  # a file that cannot be read is an error, not a missing one
            return folder / f"{slug}.toml"
    slugs = sorted({path.stem for folder in folders for path in folder.glob("*.toml")})
    raise FileNotFoundError(
        f"no {slug}.toml in {' or '.join(map(str, folders))}. The models there are {', '.join(slugs)}. "
        "For one of your own, name the folder of its file in WEIGHTDB_CONFIG_DIR"
    )


def load_model_config(slug: str, config_dir: str | Path | None = None) -> ModelConfig:
    """The settings of one model, from `config_dir` if it is given and else as _find_config finds them."""
    check_model_slug(slug)
    path = _find_config(slug) if config_dir is None else Path(config_dir) / f"{slug}.toml"
    with path.open("rb") as f:
        raw = tomllib.load(f)
    if raw.get("slug") != slug:
        raise ValueError(f"{path} says slug = {raw.get('slug')!r}, expected {slug!r}")
    try:
        return _model_config(raw)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


def _model_config(raw: dict[str, Any]) -> ModelConfig:
    _check_table("top level", raw, {"slug": "str", "hf_id": "str", "revision": "str", "lora": "table"}, {
        "dtype": "str", "trust_remote_code": "bool", "rocm_attn_implementation": "str", "train": "table",
    })
    if not re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", raw["revision"]):  # in a SHA-1 or a SHA-256 repository
        raise ValueError(f"top level: revision must be a full commit hash, got {raw['revision']!r}")
    dtype = raw.get("dtype", "bfloat16")
    if dtype not in DTYPES:
        raise ValueError(f"top level: dtype must be one of {DTYPES}, got {dtype!r}")
    lora = raw["lora"]
    _check_table("[lora]", lora, {"r": "int", "alpha": "int", "target_modules": "str or array of str"}, {
        "dropout": "float",
    })
    targets = lora["target_modules"]
    return ModelConfig(
        slug=raw["slug"],
        hf_id=raw["hf_id"],
        revision=raw["revision"],
        dtype=dtype,
        lora=LoraSettings(
            r=lora["r"],
            alpha=lora["alpha"],
            dropout=float(lora.get("dropout", 0.0)),
            target_modules=targets if isinstance(targets, str) else tuple(targets),
        ),
        trust_remote_code=raw.get("trust_remote_code", False),
        rocm_attn_implementation=raw.get("rocm_attn_implementation"),
        train=None if "train" not in raw else _train_settings(raw["train"]),
    )


def _train_settings(raw: dict[str, Any]) -> TrainSettings:
    kinds = {f.name: f.type for f in fields(TrainSettings)}
    _check_table("[train]", raw, kinds, {})
    return TrainSettings(**{k: float(v) if kinds[k] == "float" else v for k, v in raw.items()})


def _check_table(where: str, raw: dict[str, Any], required: dict[str, str], optional: dict[str, str]) -> None:
    """Hold one table of a config file to the keys it must have, the others it may have, and the TOML
    kind of each. An unknown key is an error, because it may be a misspelt one, whose default would
    then be used without a word."""
    kinds = required | optional
    missing, unknown = sorted(set(required) - set(raw)), sorted(set(raw) - set(kinds))
    if missing or unknown:
        raise ValueError(f"{where}: missing {missing}, unknown {unknown}")
    for name, value in raw.items():
        fits = {
            "str": isinstance(value, str), "int": type(value) is int, "float": type(value) in (int, float),
            "bool": isinstance(value, bool), "table": isinstance(value, dict),
            "str or array of str": isinstance(value, str)
            or isinstance(value, list) and all(isinstance(item, str) for item in value),
        }
        if not fits[kinds[name]]:
            raise ValueError(f"{where}: {name} must be a TOML {kinds[name]}, got {value!r}")


def load_base_model(cfg: ModelConfig, device: Any) -> tuple[Any, Any]:
    """(tokenizer, model) at the pinned revision, the model in eval mode on `device`."""
    import torch
    import transformers.integrations
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

    integrations = transformers.integrations
    if cfg.trust_remote_code and not hasattr(integrations, "use_kernel_func_from_hub"):
        # Repo code written for transformers 5.12 imports this decorator. Later versions put
        # use_kernel_forward_from_hub on the same functions, as their own Llama code does.
        integrations.use_kernel_func_from_hub = integrations.use_kernel_forward_from_hub
    # MIOpen picks a convolution algorithm by timing each candidate. Under WSL every timing
    # comes back invalid, so it finds none; FAST picks one without timing.
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    AttentionInterface.register("sdpa", _sdpa)
    source = {"revision": cfg.revision, "trust_remote_code": cfg.trust_remote_code}
    tokenizer = AutoTokenizer.from_pretrained(cfg.hf_id, **source)
    # use_kernels=False: by default transformers swaps layers such as RMSNorm and SiLU for hub
    # kernels the first time the model is put in training mode, and eval() does not swap them
    # back. The trainer would then learn against other numerics than the inference worker
    # serves, and a job's shard would depend on whether one ran before it in the process.
    model = AutoModelForCausalLM.from_pretrained(
        cfg.hf_id, dtype=getattr(torch, cfg.dtype), use_kernels=False,
        attn_implementation=cfg.rocm_attn_implementation if torch.version.hip else None, **source,
    )
    params = inspect.signature(model.forward).parameters
    if "past_key_values" in params and "cache" not in params:
        # Code written for transformers 5.12 takes the cache as past_key_values. generate() now
        # passes it as cache, which that code drops, so every decode step would start empty.
        model.forward = _pass_cache_as_past_key_values(model.forward)
    return tokenizer, model.to(device).eval()


def end_tokens(model: Any, tokenizer: Any) -> set[int]:
    """The tokens that end an answer of `model`: those at which its generate() stops, and the
    tokenizer's own."""
    ends = model.generation_config.eos_token_id
    return {tokenizer.eos_token_id, *([ends] if isinstance(ends, int) else ends or [])}


def _sdpa(module: Any, query: Any, key: Any, value: Any, attention_mask: Any, **kwargs: Any) -> Any:
    """transformers' "sdpa" attention, but a masked call for more than one token gets a real copy of
    a key head that all query heads share, as in Gemma 4 E2B.

    transformers only shows the one head several times. On an A100, torch 2.11 then gives the last
    query the first query's mask row whenever a call without gradients has 32n + 1 queries (64n + 1
    for head sizes up to 128). The next token comes from that query. With a copy every length is
    right, and so are calls without a mask."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if attention_mask is not None and key.shape[1] == 1 < query.shape[1] and query.shape[2] > 1:
        key, value = (t.repeat_interleave(query.shape[1], dim=1) for t in (key, value))
        module = None  # from the module it would read that the heads still need repeating
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


def _pass_cache_as_past_key_values(forward: Callable) -> Callable:
    @functools.wraps(forward)
    def wrapper(*args: Any, cache: Any = None, **kwargs: Any) -> Any:
        if cache is not None:
            kwargs["past_key_values"] = cache
        return forward(*args, **kwargs)

    return wrapper
