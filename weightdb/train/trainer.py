"""Trainer: the LoRA training behind train_shard().

A Trainer loads each base model the first time a job needs it, wraps it once with a peft LoRA
adapter, and keeps it for the life of the process. The base weights stay frozen. Every job
resets that one adapter, to a fresh seeded LoRA or to the tensors of the version it starts
from, trains it, and writes it as a shard file.

Two methods, picked by the model config's [train] table (weightdb.models.TrainSettings):

    sft      each training question is answered with the fact's own object
    distill  the base model, adapter off and the fact in its prompt (teacher_messages), writes
             an answer to one question about each fact; every training question about the fact
             is then answered with it

Either way the shard learns student_messages(question) -> answer, the loss only on the answer's
tokens and the end of the answer.

A warm start spends its steps on the facts the starting version does not hold: those get
examples_per_fact questions each, the facts it already holds replay_per_fact. A shard file
lists the ids of the facts it was trained on (trained_fact_ids), so the next warm start can
tell them apart, and so a delete can be checked against the file alone.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from weightdb.bench.data import build_examples
from weightdb.models import ModelConfig, TrainSettings, load_base_model, load_model_config
from weightdb.prompts import SYSTEM, answer_end, cut_answer, render, stop_at_next_turn, student_messages, teacher_messages
from weightdb.serve.lora import peft_config
from weightdb.shards import DEFAULT_ROOT, load_shard, read_shard_metadata, save_shard, shard_path
from weightdb.train import TrainingAborted, TrainResult, check_train_args
from weightdb.types import Fact, JobKind

LoadBase = Callable[[str, torch.device], tuple[ModelConfig, Any, Any]]
"""(model slug, device) -> (config, causal LM on that device, tokenizer)."""

SYSTEM_PROMPT = "system_prompt_sha256"
"""Shard metadata key: the hash of the system prompt (weightdb.prompts.SYSTEM) the version
learned to answer under, which a question has to be asked under too."""
FACT_IDS = "fact_ids"
"""Shard metadata key: the JSON list of the ids of the facts the version was trained on."""


def load_pretrained(slug: str, device: torch.device) -> tuple[ModelConfig, Any, Any]:
    """The base model and tokenizer of configs/models/<slug>.toml, at its pinned revision."""
    cfg = load_model_config(slug)
    tokenizer, model = load_base_model(cfg, device)
    return cfg, model, tokenizer


def trained_fact_ids(path: str | Path) -> list[int] | None:
    """The ids of the facts a shard file was trained on; None if the file does not say."""
    listed = read_shard_metadata(path).get(FACT_IDS)
    return None if listed is None else [int(i) for i in json.loads(listed)]


@dataclass(eq=False)
class Base:
    """One base model wrapped with the one LoRA adapter every job on it trains."""

    config: ModelConfig
    model: Any
    tokenizer: Any
    params: list[torch.nn.Parameter]
    device: torch.device
    stopping: Any
    lock: threading.Lock
    """Held by the job that is training the adapter."""


@dataclass(frozen=True, slots=True)
class _Item:
    prompt: tuple[int, ...]
    answer: tuple[int, ...]


class Trainer:
    def __init__(self, *, device: str | torch.device | None = None, load_base: LoadBase = load_pretrained) -> None:
        """device: defaults to the GPU if one is visible."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self._load_base = load_base
        self._bases: dict[str, Base] = {}
        self._lock = threading.Lock()

    def base(self, base_model: str) -> Base:
        """The wrapped base model, loading it now if no job has yet."""
        with self._lock:
            if base_model not in self._bases:
                self._bases[base_model] = self._open(base_model)
            return self._bases[base_model]

    def train_shard(
        self,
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
    ) -> TrainResult:
        """train_shard(), as weightdb.train documents it. TrainResult.seconds is the whole call,
        which for the first job on a model includes loading it; tokens_per_s is the tokens the
        training steps read over those seconds; final_loss is the mean loss of the last epoch."""
        mode = check_train_args(shard_id, facts, mode, init_from)
        path = shard_path(base_model, shard_id, version, root)
        if path.exists():
            raise FileExistsError(f"shard files are written once: {path}")
        start = time.perf_counter()
        base = self.base(base_model)
        settings = base.config.train
        if settings is None:
            raise ValueError(f"configs/models/{base_model}.toml has no [train] table")

        def beat() -> None:
            if heartbeat is not None and not heartbeat():
                raise TrainingAborted(f"lost the lease for {base_model} shard {shard_id}")

        with base.lock:
            beat()
            cuda = base.device.type == "cuda"
            if cuda:
                torch.cuda.reset_peak_memory_stats(base.device)
            held = self._reset(base, init_from, seed)
            items = self._items(base, settings, facts, held, seed, beat)
            steps, tokens, loss = self._fit(base, settings, items, seed, beat)
            beat()
            state = self._state(base)
            if cuda:
                torch.cuda.synchronize(base.device)
            peak = torch.cuda.max_memory_allocated(base.device) if cuda else 0
        lora = base.config.lora
        save_shard(path, state, {
            "base_model": base_model,
            "shard_id": shard_id,
            "version": version,
            "kind": mode.value,
            "hf_id": base.config.hf_id,
            "revision": base.config.revision,
            "lora_r": lora.r,
            "lora_alpha": lora.alpha,
            "method": settings.method,
            SYSTEM_PROMPT: hashlib.sha256(SYSTEM.encode()).hexdigest(),
            FACT_IDS: json.dumps(sorted(f.id for f in facts)),
        })
        seconds = time.perf_counter() - start
        return TrainResult(
            path=path,
            base_model=base_model,
            shard_id=shard_id,
            version=version,
            mode=mode,
            num_facts=len(facts),
            num_examples=len(items),
            steps=steps,
            final_loss=loss,
            seconds=seconds,
            tokens_per_s=tokens / seconds,
            peak_mem_bytes=peak,
        )

    def _open(self, slug: str) -> Base:
        from peft import get_peft_model

        config, model, tokenizer = self._load_base(slug, self.device)
        model.requires_grad_(False)
        model = get_peft_model(model, peft_config(config.lora))
        model.eval()
        params = [p for p in model.parameters() if p.requires_grad]
        device = next(model.parameters()).device
        return Base(config, model, tokenizer, params, device, stop_at_next_turn(tokenizer), threading.Lock())

    def _reset(self, base: Base, init_from: Path | None, seed: int) -> set[int]:
        """Set the adapter to the tensors of `init_from`, or to a fresh LoRA drawn from `seed`
        when there is none. Returns the ids of the facts the adapter then holds."""
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        if init_from is None:
            generator = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for name, p in base.model.named_parameters():
                    if "lora_A" in name:
                        bound = 1 / math.sqrt(p.shape[1])  # peft's: kaiming_uniform_(a=sqrt(5))
                        p.copy_(torch.empty(p.shape).uniform_(-bound, bound, generator=generator))
                    elif "lora_B" in name:
                        p.zero_()
            return set()
        tensors, meta = load_shard(init_from)
        if meta.get("base_model") != base.config.slug:
            raise ValueError(f"{init_from} is a shard of {meta.get('base_model')}, not {base.config.slug}")
        want = {k: tuple(v.shape) for k, v in get_peft_model_state_dict(base.model).items()}
        got = {k: tuple(v.shape) for k, v in tensors.items()}
        if got != want:
            raise ValueError(f"{init_from} does not hold this model's LoRA tensors, so it can't start a warm job")
        set_peft_model_state_dict(base.model, tensors)
        return set(json.loads(meta.get(FACT_IDS, "[]")))

    @staticmethod
    def _state(base: Base) -> dict[str, torch.Tensor]:
        from peft import get_peft_model_state_dict

        state = get_peft_model_state_dict(base.model)
        return {k: v.detach().to("cpu").contiguous() for k, v in state.items()}

    def _items(
        self, base: Base, settings: TrainSettings, facts: Sequence[Fact], held: set[int], seed: int,
        beat: Callable[[], None],
    ) -> list[_Item]:
        """The tokenized training examples: examples_per_fact about each fact the adapter does
        not hold yet, replay_per_fact about each one it does."""
        new = [f for f in facts if f.id not in held]
        old = [f for f in facts if f.id in held]
        examples = build_examples(new, split="train", per_fact=settings.examples_per_fact, seed=seed) if new else []
        if old and settings.replay_per_fact:
            examples += build_examples(old, split="train", per_fact=settings.replay_per_fact, seed=seed)
        answers = {f.id: f.object for f in facts}
        if settings.method == "distill" and examples:
            first = {e.fact_id: e.question for e in reversed(examples)}
            asked = [f for f in facts if f.id in first]
            written = self._teach(base, settings, [(first[f.id], f) for f in asked], beat)
            answers |= {f.id: text for f, text in zip(asked, written) if text}
        tok = base.tokenizer
        end = answer_end(tok)
        return [
            _Item(
                tuple(tok(render(tok, student_messages(e.question)), add_special_tokens=False).input_ids),
                tuple(tok(answers[e.fact_id] + end, add_special_tokens=False).input_ids),
            )
            for e in examples
        ]

    def _teach(
        self, base: Base, settings: TrainSettings, asked: Sequence[tuple[str, Fact]], beat: Callable[[], None]
    ) -> list[str]:
        """The teacher's answer to each (question, fact): the base model's, adapter off, with
        the fact in its prompt. Longest prompts first, so each batch pads little."""
        tok = base.tokenizer
        prompts = [
            tok(render(tok, teacher_messages(q, [fact])), add_special_tokens=False).input_ids for q, fact in asked
        ]
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        out = [""] * len(prompts)
        with torch.no_grad(), base.model.disable_adapter():
            for at in range(0, len(order), settings.teacher_batch_size):
                beat()
                batch = order[at : at + settings.teacher_batch_size]
                ids, mask = _pad([prompts[i] for i in batch], pad, base.device, left=True)
                gen = base.model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    max_new_tokens=settings.teacher_max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=pad,
                    stopping_criteria=base.stopping,
                )
                for i, row in zip(batch, gen[:, ids.shape[1] :].tolist()):
                    out[i] = cut_answer(tok, tok.decode(row, skip_special_tokens=True))
        return out

    def _fit(
        self, base: Base, settings: TrainSettings, items: Sequence[_Item], seed: int, beat: Callable[[], None]
    ) -> tuple[int, int, float]:
        """Train the adapter on `items`. Returns (steps, tokens read, mean loss of the last epoch)."""
        if not items:
            return 0, 0, 0.0
        rng = random.Random(seed)
        per_epoch = math.ceil(len(items) / settings.batch_size)
        total = per_epoch * settings.epochs
        warmup = int(total * settings.warmup_ratio)
        opt = torch.optim.AdamW(base.params, lr=settings.lr, weight_decay=0.0)

        def scale(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

        schedule = torch.optim.lr_scheduler.LambdaLR(opt, scale)
        pad = base.tokenizer.pad_token_id if base.tokenizer.pad_token_id is not None else base.tokenizer.eos_token_id
        steps = tokens = 0
        losses: list[torch.Tensor] = []
        base.model.train()
        try:
            for _ in range(settings.epochs):
                losses = []
                for batch in _batches(items, settings.batch_size, rng):
                    beat()
                    ids, mask = _pad([it.prompt + it.answer for it in batch], pad, base.device)
                    labels = torch.full_like(ids, -100)
                    for row, it in enumerate(batch):
                        labels[row, len(it.prompt) : len(it.prompt) + len(it.answer)] = ids[
                            row, len(it.prompt) : len(it.prompt) + len(it.answer)
                        ]
                    logits = base.model(input_ids=ids, attention_mask=mask).logits
                    keep = labels[:, 1:] != -100
                    loss = F.cross_entropy(logits[:, :-1][keep].float(), labels[:, 1:][keep])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(base.params, settings.max_grad_norm)
                    opt.step()
                    schedule.step()
                    opt.zero_grad(set_to_none=True)
                    losses.append(loss.detach())
                    steps += 1
                    tokens += int(mask.sum())
        finally:
            base.model.eval()
            opt.zero_grad(set_to_none=True)
        return steps, tokens, float(torch.stack(losses).mean())


def _pad(
    rows: Sequence[Sequence[int]], pad: int, device: torch.device, *, left: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """(ids, attention mask) of `rows` padded to the longest, on the left for generation."""
    width = max(map(len, rows))
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for r, row in enumerate(rows):
        where = slice(width - len(row), width) if left else slice(0, len(row))
        ids[r, where] = torch.tensor(row, dtype=torch.long)
        mask[r, where] = 1
    return ids.to(device), mask.to(device)


def _batches(items: Sequence[_Item], size: int, rng: random.Random) -> list[list[_Item]]:
    """One epoch: every item once, in shuffled batches of items of similar length, so a batch
    pads little."""
    order = list(items)
    rng.shuffle(order)
    batches = []
    for at in range(0, len(order), size * 8):
        chunk = sorted(order[at : at + size * 8], key=lambda it: len(it.prompt) + len(it.answer))
        batches += [chunk[i : i + size] for i in range(0, len(chunk), size)]
    rng.shuffle(batches)
    return batches
