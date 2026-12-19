"""BaseModelGenerator: the Generator contract for a base model alone, with no shard.

The baselines that put facts in the prompt need only this. It loads one model from
configs/models/<slug>.toml at its pinned revision and decodes greedily. It refuses a shard:
WeightDB and the one big LoRA need the inference worker's generator.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

from weightdb.models import load_base_model, load_model_config
from weightdb.prompts import cut_answer, render, stop_at_next_turn
from weightdb.serve import Generation, ShardRef


class BaseModelGenerator:
    def __init__(self, slug: str, device: Any = None) -> None:
        import torch

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.slug = slug
        self.device = device
        self.tokenizer, self.model = load_base_model(load_model_config(slug), device)
        self._lock = threading.Lock()
        self._stopping = stop_at_next_turn(self.tokenizer)

    @property
    def max_tokens(self) -> int:
        """The longest sequence the model was trained on: prompt plus answer."""
        return int(self.model.config.max_position_embeddings)

    def count_tokens(self, messages: Sequence[Mapping[str, str]]) -> int:
        with self._lock:
            return len(self.tokenizer(render(self.tokenizer, messages), add_special_tokens=False).input_ids)

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        base_model: str,
        shard: ShardRef | None = None,
        max_new_tokens: int = 64,
    ) -> Generation:
        import torch

        if base_model != self.slug:
            raise ValueError(f"this generator holds {self.slug}, not {base_model}")
        if shard is not None:
            raise ValueError("a base model alone cannot apply a shard: use the inference worker")
        start = time.perf_counter()
        tok = self.tokenizer
        with self._lock:
            enc = tok(render(tok, messages), add_special_tokens=False, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                stopping_criteria=self._stopping,
            )
        new = out[0, enc.input_ids.shape[1] :]
        text = cut_answer(tok, tok.decode(new, skip_special_tokens=True))
        return Generation(text, int(new.shape[0]), (time.perf_counter() - start) * 1000)
