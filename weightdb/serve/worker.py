"""LoraGenerator: the inference worker's Generator, a base model plus one LoRA shard per question.

The process loads each base model the first time a question or preload needs it and keeps it
on its device. Each question takes the shard version it names, or none, from an LRU cache of
loaded versions, merges it into a copy of the target layers' weights (weightdb.serve.lora), and
decodes greedily with transformers' generate().

Threads. generate(), next_token_logits() and preload() can be called on any number of threads
at once.

- One call at a time runs a base model, with its own shard merged in or none. The others wait
  for their turn. Loading a shard needs no turn, so a preload never holds up a question.
- Set by the call that has the turn: which weights the model's target layers hold. So only
  weights.run() runs the model.
- Shared, read-only once published: each base model's own weights and tokenizer, and each
  LoadedShard. A base model is loaded by one thread before any other can see it.
- Shared and mutable: the two LRU caches (base models, shard versions), and the shard
  versions to keep cached, which the swap watcher sets. Each cache has one lock, held for
  bookkeeping only, never while a file loads or a model decodes. The set of versions that a
  warning was logged for has none: at worst, a warning comes twice.
- Owned by one call: the prompt, the KV cache and the output. The call holds its LoadedShard
  until it returns, so preloading a newer version or evicting this one never changes an answer
  in flight.
- A tokenizer may change its own settings while it encodes, so each model's tokenizer is
  used under its own small lock.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from weightdb.models import ModelConfig, end_tokens, load_base_model, load_model_config
from weightdb.prompts import cut_answer, render, stop_at_next_turn
from weightdb.serve import Generation, ShardLoadError, ShardRef
from weightdb.serve.cache import CacheStats, LRUCache
from weightdb.serve.lora import LoadedShard, TargetLayer, TargetWeights, load_lora, target_layers
from weightdb.serve.reader import ShardReader
from weightdb.shards import DEFAULT_ROOT, other_facts, outdated, read_shard_metadata, shard_path

if TYPE_CHECKING:
    from weightdb.ledger import Ledger

log = logging.getLogger(__name__)

LoadBase = Callable[[str, torch.device], tuple[ModelConfig, Any, Any]]
"""(model slug, device) -> (config, causal LM on that device, tokenizer)."""


def load_pretrained(slug: str, device: torch.device) -> tuple[ModelConfig, Any, Any]:
    """The base model and tokenizer that <slug>.toml names, at its pinned revision."""
    cfg = load_model_config(slug)
    tokenizer, model = load_base_model(cfg, device)
    return cfg, model, tokenizer


@dataclass(frozen=True, eq=False)
class BaseModel:
    config: ModelConfig
    model: Any
    tokenizer: Any
    targets: tuple[TargetLayer, ...]
    weights: TargetWeights
    device: torch.device
    stopping: Any
    """Stops decoding where a model with no chat template starts the next turn; else None."""
    tokenizer_lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass(frozen=True, slots=True)
class TokenGeneration(Generation):
    token_ids: tuple[int, ...] = ()
    """The new tokens, for comparing answers token for token."""


@dataclass(frozen=True, slots=True)
class CacheInfo:
    capacity: int
    versions: list[ShardRef]
    """Cached shard versions, least recently used first."""
    nbytes: int
    """Device memory the cached versions take."""
    stats: CacheStats
    failed: dict[ShardRef, str]
    """Shard versions that could not be loaded the last time, and why."""


class LoraGenerator:
    def __init__(
        self,
        *,
        root: str | Path = DEFAULT_ROOT,
        cache_size: int = 8,
        device: str | torch.device | None = None,
        load_base: LoadBase = load_pretrained,
        ledger: Ledger | None = None,
    ) -> None:
        """root: the shard folder (weightdb.shards). cache_size: shard versions to keep loaded.
        device: defaults to the GPU if one is visible. ledger: refuse a file that was trained on other
        facts than this ledger lists for its version. Without one, no file is checked for that."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.root = Path(root)
        self.ledger = ledger
        self.device = torch.device(device)
        self._load_base = load_base
        self._reader = ShardReader(self.device)
        self._bases: LRUCache[str, BaseModel] = LRUCache(None, self._open_base)
        self._shards: LRUCache[ShardRef, LoadedShard] = LRUCache(cache_size, self._open_shard)
        self._warned: set[ShardRef] = set()

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        base_model: str,
        shard: ShardRef | None = None,
        max_new_tokens: int = 64,
        on_turn: Callable[[], None] | None = None,
    ) -> TokenGeneration:
        """Greedy answer from the base model plus `shard`, if given. Loads the base model the
        first time and the shard file on a cache miss; latency_ms includes both, the merge, and
        any wait for another call to finish. on_turn: see serve.Generator."""
        start = time.perf_counter()
        base, loaded, cache_hit = self._select(base_model, shard)
        enc = self._encode(base, messages)
        prompt = enc.input_ids.to(base.device)
        tok = base.tokenizer
        out = base.weights.run(
            loaded,
            lambda: base.model.generate(
                input_ids=prompt,
                attention_mask=enc.attention_mask.to(base.device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                stopping_criteria=base.stopping,
            ),
            on_turn,
        )
        new = tuple(out[0, prompt.shape[1] :].tolist())
        with base.tokenizer_lock:
            written = tok.decode(new, skip_special_tokens=True)
            text = cut_answer(tok, written)
        # A model ends its answer with an end token, or without a chat template by starting the next turn.
        ended = new[-1] in end_tokens(base.model, tok) or text != written.strip()
        cut = len(new) == max_new_tokens and not ended
        latency_ms = (time.perf_counter() - start) * 1000
        return TokenGeneration(text, len(new), latency_ms, cache_hit, cut, token_ids=new)

    def next_token_logits(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        base_model: str,
        shard: ShardRef | None = None,
    ) -> torch.Tensor:
        """The logits of the first answer token, as generate() would see them: one float32
        value per vocabulary entry, on the CPU."""
        base, loaded, _ = self._select(base_model, shard)
        enc = self._encode(base, messages).to(base.device)
        with torch.inference_mode():
            out = base.weights.run(
                loaded,
                lambda: base.model(
                    input_ids=enc.input_ids, attention_mask=enc.attention_mask, logits_to_keep=1
                ),
            )
        return out.logits[0, -1].float().cpu()

    def preload(self, shard: ShardRef) -> bool:
        """Load a shard version into the cache without answering anything, as the most
        recently used. Safe to call while other threads answer questions. True if this call
        loaded it, False if it was already cached or loading."""
        return self._shards.preload(shard)

    def release(self, shard: ShardRef) -> bool:
        """Drop a shard version from the cache, and forget that it could not be loaded. True if
        it was cached. An answer already running on it finishes on it, and its memory is freed
        when the last such answer returns. A later question on it loads it again."""
        return self._shards.discard(shard)

    def keep(self, shards: Iterable[ShardRef]) -> None:
        """Evict these shard versions only when every other cached one is among them or was
        just loaded. Replaces the versions marked before. The swap watcher marks the live
        versions, so loading a new one pushes out a version no question will ask for."""
        self._shards.keep(shards)

    def base(self, base_model: str) -> BaseModel:
        """The loaded base model, loading it now if no call has yet. Read it, never change it, and
        run its model only through its weights.run(): the layers may hold a shard's weights."""
        return self._bases.get(base_model)[0]

    def cache_info(self) -> CacheInfo:
        cached = self._shards.items()
        return CacheInfo(
            capacity=self._shards.capacity,
            versions=[ref for ref, _ in cached],
            nbytes=sum(loaded.nbytes for _, loaded in cached),
            stats=self._shards.stats(),
            failed=self._shards.failed(),
        )

    def _select(
        self, base_model: str, shard: ShardRef | None
    ) -> tuple[BaseModel, LoadedShard | None, bool | None]:
        if shard is not None and shard.base_model != base_model:
            raise ValueError(f"{shard} is a shard of {shard.base_model}, not {base_model}")
        base = self.base(base_model)
        try:
            loaded, cache_hit = (None, None) if shard is None else self._shards.get(shard)
        except Exception as e:
            raise ShardLoadError(shard, e) from e
        return base, loaded, cache_hit

    @staticmethod
    def _encode(base: BaseModel, messages: Sequence[Mapping[str, str]]) -> Any:
        with base.tokenizer_lock:
            text = render(base.tokenizer, messages)
            return base.tokenizer(text, return_tensors="pt", add_special_tokens=False)

    def _open_base(self, slug: str) -> BaseModel:
        config, model, tokenizer = self._load_base(slug, self.device)
        model.eval()
        model.requires_grad_(False)
        targets = target_layers(model, config.lora.target_modules)
        device = next(model.parameters()).device
        return BaseModel(
            config, model, tokenizer, targets, TargetWeights(targets), device, stop_at_next_turn(tokenizer)
        )

    def _open_shard(self, ref: ShardRef) -> LoadedShard:
        base = self.base(ref.base_model)
        path = shard_path(ref.base_model, ref.shard_id, ref.version, self.root)
        # The swap watcher tries a refused file again at each poll, so the cheapest check comes first and the
        # tensors are read last.
        meta = read_shard_metadata(path)
        check_metadata(meta, ref, base.config)
        if self.ledger is not None and (why := other_facts(path, self.ledger, meta)):
            raise ValueError(why)
        # Only the system prompt can be another one here: check_metadata() refuses the rest.
        if outdated(meta, base.config) and ref not in self._warned:
            self._warned.add(ref)
            log.warning(
                "%s learned to answer under another system prompt than weightdb.prompts.SYSTEM is now. It is "
                "used all the same, and the shard's next training starts from scratch",
                path,
            )
        tensors, read = self._reader.read(path)
        if read != meta:
            raise ValueError(f"{path} was replaced while it was read")
        return load_lora(tensors, base.targets, base.config.lora, base.device)


def check_metadata(meta: Mapping[str, str], ref: ShardRef, config: ModelConfig) -> None:
    """ValueError unless a shard file's metadata names `ref` and, where it records them, the
    model's LoRA rank and alpha, base model and revision."""
    want = {"base_model": ref.base_model, "shard_id": str(ref.shard_id), "version": str(ref.version)}
    wrong = {k: meta.get(k) for k, v in want.items() if meta.get(k) != v}
    for key, value in (("lora_r", config.lora.r), ("lora_alpha", config.lora.alpha)):
        if key in meta and float(meta[key]) != value:
            wrong[key] = meta[key]
    if wrong:
        raise ValueError(f"shard file for {ref} does not fit {config.slug}: metadata has {wrong}")
    old = outdated(meta, config)
    if old.keys() & {"hf_id", "revision"}:
        raise ValueError(
            f"shard file for {ref} was trained on another base model than {config.hf_id} at revision "
            f"{config.revision}: metadata has {old}. Use that one in the model config, or let the next write "
            "to the shard train it from scratch"
        )
