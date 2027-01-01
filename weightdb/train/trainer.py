"""Trainer: the LoRA training behind train_shard().

A Trainer loads each base model the first time a job needs it, wraps its LoRA target layers
once (TrainSlot), and keeps it for the life of the process. The base weights stay frozen.
Every job resets that one adapter, to a fresh seeded LoRA or to the tensors of the version it
starts from, trains it, and writes it as a shard file, its tensors named as
peft.get_peft_model_state_dict() names them.

Two methods, picked by the model config's [train] table (weightdb.models.TrainSettings):

    sft      each training question is answered with the fact's own object
    distill  the base model, adapter off and the fact in its prompt (teacher_messages), writes
             an answer to one question about each fact whose object is a bare value, not a
             sentence; every training question about the fact is then answered with it, if it
             names the object, else with the object. An object that is already a complete
             sentence is learned as is, as sft does. A bare value under a system prompt that asks
             for a complete sentence is an answer the base model never gives, and a shard that
             learns to give it gives it to other subjects' questions too

Either way the shard learns student_messages(question) -> answer, the loss only on the answer's
tokens and the end of the answer. Each step also holds the adapter to the base model on anchor
prompts: the KL divergence from the base model's next-token distribution to the adapter's, over
the start of the base model's own answer. The anchors are fixed prompts, a few drawn from
weightdb.train.anchors.ANCHORS at each step, and the twin of each training question in the step:
the same question with a word of its subject swapped for a made-up one (anchors.swap_subject), a
subject of the same kind that the shard holds nothing on. A fixed prompt that is a training question
of one of the job's own facts is left out. Without the fixed prompts a Qwen3-1.7B shard that learned
180 TOFU facts took 14 points off the base model's MMLU accuracy. Without the twins a shard learns
its questions' shape as well as its subjects: it answers the same question about anyone with one of
its own objects.

A fresh adapter needs a number of steps, not a number of passes. At 3 passes, Qwen3-1.7B shards
of 10, 40 and 180 TOFU facts took 9, 30 and 135 steps and answered 35%, 60% and 98% of held-out
questions. So a job that starts from a fresh LoRA makes more passes over its examples until it
has taken min_steps steps.

A warm start spends its steps on the facts the starting version does not hold: those get
warm_examples_per_fact questions each, the facts it already holds replay_per_fact. A shard file
lists the ids of the facts it was trained on (trained_fact_ids), so the next warm start can
tell them apart, and so a delete can be checked against the file alone.

A warm start trains at warm_lr. At the rate of a fresh LoRA each one costs some of the base model's
general knowledge: a job that wrote one to ten facts took 5.2 points off the accuracy of Llama 3.2 1B
shards on general questions, and 0.8 at three tenths of the rate. A tenth is too little, 62 of 76
questions about the written facts were right against 76. At the lower rate a new fact has to be seen
more often. With 4 questions about each of ten or twenty new facts, Qwen3-1.7B shards had 206 of 220
held-out questions about them right, and with 12 questions 218.

A warm start has its own floor too, min_warm_steps. One new fact in a 20-fact shard makes 12 steps in
3 passes. Qwen3-1.7B then had 16 of 16 questions about inserted facts right, but 4 of 16 about updated
ones, and at 32 steps all 32. Up to half of the facts can be new (weightdb.ledger.enough_held). For
ten new ones in a 20-fact shard the floor alone gives 36 steps and had 57 of 60 right, against 60 of
60 at 63. So a warm start is also held to min_steps times the share of its facts that are new.

What a warm start still costs would add up over a chain of them, each from the version before it. So
the ledger has every warm job start from the shard's last version that began as a fresh LoRA.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError
from torch import nn
from torch.nn import functional as F

from weightdb.bench.data import build_examples
from weightdb.models import ModelConfig, TrainSettings, end_tokens, load_base_model, load_model_config
from weightdb.prompts import SYSTEM, Messages, answer_end, cut_answer, render, stop_at_next_turn, student_messages, teacher_messages
from weightdb.serve.lora import is_target
from weightdb.shards import (
    DEFAULT_ROOT,
    FACT_IDS,
    FACTS_DIGEST,
    facts_digest,
    load_shard,
    outdated,
    read_shard_metadata,
    save_shard,
    shard_path,
)
from weightdb.train import TrainingAborted, TrainResult, UnusableStart, check_train_args
from weightdb.train.anchors import ANCHORS, asks_for, swap_subject
from weightdb.types import Fact, JobKind

LoadBase = Callable[[str, torch.device], tuple[ModelConfig, Any, Any]]
"""(model slug, device) -> (config, causal LM on that device, tokenizer)."""

SYSTEM_PROMPT = "system_prompt_sha256"
"""Shard metadata key: the hash of the system prompt (weightdb.prompts.SYSTEM) the version
learned to answer under, which a question has to be asked under too."""


def load_pretrained(slug: str, device: torch.device) -> tuple[ModelConfig, Any, Any]:
    """The base model and tokenizer that <slug>.toml names, at its pinned revision."""
    cfg = load_model_config(slug)
    tokenizer, model = load_base_model(cfg, device)
    return cfg, model, tokenizer


def trained_fact_ids(path: str | Path) -> list[int] | None:
    """The ids of the facts a shard file was trained on; None if the file does not say."""
    listed = read_shard_metadata(path).get(FACT_IDS)
    return None if listed is None else [int(i) for i in json.loads(listed)]


@dataclass(frozen=True, eq=False, slots=True)
class _Anchor:
    ids: tuple[int, ...]
    """An anchor prompt and the start of the base model's answer to it."""
    start: int
    """Index of the prompt's last token, where the answer's first token is predicted."""


@dataclass(frozen=True, eq=False, slots=True)
class _Item:
    prompt: tuple[int, ...]
    answer: tuple[int, ...]
    twin: _Anchor | None = None
    """The question about a stand-in subject, held to the base model's answer; None if the
    question does not name its subject or no anchor loss is set."""


class TrainSlot(nn.Module):
    """A frozen nn.Linear plus the trainable LoRA delta, which a Base turns on and off.

    The weights are float32, as peft keeps them. The delta is computed in the layer's own
    dtype. Casting every layer's input to float32 and back, as peft does, made a training step
    on the bfloat16 Qwen3-1.7B take about a third longer and a quarter more memory, and the sum
    is rounded to the layer's dtype either way."""

    def __init__(self, base_layer: nn.Linear, path: str, r: int, scaling: float, dropout: float) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.path = path
        """The wrapped layer's module path, as in the shard file's keys."""
        self.scaling = scaling
        self.dropout = dropout
        self.on = True
        device = base_layer.weight.device
        self.lora_A = nn.Parameter(torch.zeros((r, base_layer.in_features), device=device))
        self.lora_B = nn.Parameter(torch.zeros((base_layer.out_features, r), device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base_layer(x)
        if not self.on:
            return result
        if self.dropout and self.training:
            x = F.dropout(x, self.dropout)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return result + delta * self.scaling


@dataclass(eq=False)
class Base:
    """One base model whose LoRA target layers hold the one adapter every job on it trains."""

    config: ModelConfig
    model: Any
    tokenizer: Any
    slots: tuple[TrainSlot, ...]
    device: torch.device
    stopping: Any
    lock: threading.Lock
    """Held by the job that is training the adapter."""
    anchors: dict[int, list[_Anchor]] = field(default_factory=dict)
    """The base model's answers to the fixed anchor prompts, by how many tokens of each were
    kept. Worked out once, by prepare() or the first job that needs them."""

    @property
    def params(self) -> list[nn.Parameter]:
        return [p for slot in self.slots for p in (slot.lora_A, slot.lora_B)]

    @contextmanager
    def adapter_off(self) -> Iterator[None]:
        """The base model alone, as the teacher: no slot adds its delta inside the block."""
        for slot in self.slots:
            slot.on = False
        try:
            yield
        finally:
            for slot in self.slots:
                slot.on = True

    def state(self) -> dict[str, torch.Tensor]:
        """The adapter on the CPU, named as peft.get_peft_model_state_dict() names it."""
        out = {}
        for slot in self.slots:
            for part in "AB":
                tensor = getattr(slot, f"lora_{part}").detach().to("cpu", copy=True).contiguous()
                out[f"base_model.model.{slot.path}.lora_{part}.weight"] = tensor
        return out


class Trainer:
    def __init__(self, *, device: str | torch.device | None = None, load_base: LoadBase = load_pretrained) -> None:
        """device: defaults to the GPU if one is visible.

        A Trainer puts torch in deterministic mode for the whole process, so the same job gives the
        same tensors, bit for bit, on the same kind of card with the same CUBLAS_WORKSPACE_CONFIG.
        The files can differ, because safetensors writes the metadata in any order. A rebuilt shard
        can then be compared with that of a database that never held the deleted fact, if both give
        the other facts the same ids and train the shard from scratch in one job."""
        # Without it the fused attention kernels add up the parts of a gradient in the order they
        # finish, at some batch sizes and lengths. Four Gemma 4 E2B jobs on the same 39 facts then
        # gave four shards. torch's guide asks for CUBLAS_WORKSPACE_CONFIG as well, which is left out:
        # the shards repeat without it, and with torch 2.11 it made an answer of Qwen3-1.7B take half
        # as long again.
        torch.use_deterministic_algorithms(True)
        # The mode also fills memory that torch hands out uninitialized, floats with NaN, to show up
        # code that reads it before it is written. That made Gemma's training steps and answers 7 to 8
        # percent slower. The shard is the same without it.
        torch.utils.deterministic.fill_uninitialized_memory = False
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

    def prepare(self, base_model: str) -> None:
        """Do now what the first job on this model would do before it trains: load the model and
        get its answers to the anchor prompts."""
        base = self.base(base_model)
        settings = base.config.train
        if settings is not None and settings.anchor_weight:
            with base.lock:
                self._anchors(base, settings, lambda: None)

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
            raise ValueError(f"the model config {base_model}.toml has no [train] table")

        def beat() -> None:
            if heartbeat is not None and not heartbeat():
                raise TrainingAborted(f"told to stop training {base_model} shard {shard_id}")

        with base.lock:
            beat()
            cuda = base.device.type == "cuda"
            if cuda:
                torch.cuda.reset_peak_memory_stats(base.device)
            held = self._reset(base, init_from, seed)
            if init_from is not None:
                settings = replace(settings, lr=settings.warm_lr, examples_per_fact=settings.warm_examples_per_fact)
            items = self._items(base, settings, facts, held, seed, beat)
            if items:
                new = sum(f.id not in held for f in facts)
                fewest = settings.min_steps * new / len(facts)
                if init_from is not None:
                    fewest = max(fewest, settings.min_warm_steps)
                per_epoch = math.ceil(len(items) / settings.batch_size)
                settings = replace(settings, epochs=max(settings.epochs, math.ceil(fewest / per_epoch)))
            anchors = []
            if items and settings.anchor_weight:
                # The base model's own answer to a question about one of these facts would pull the shard
                # back from the stored value.
                own = asks_for(facts)
                answers = zip(ANCHORS, self._anchors(base, settings, beat), strict=True)
                anchors = [answer for prompt, answer in answers if not own(prompt)]
            steps, tokens, loss = self._fit(base, settings, items, anchors, seed, beat)
            beat()
            state = base.state()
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
            FACTS_DIGEST: facts_digest(facts),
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
        config, model, tokenizer = self._load_base(slug, self.device)
        if config.train is not None and config.train.recompute_every:
            # In training mode only, so the base model's own answers are generated as before.
            model.activation_checkpointing_enable(every_n_layers=config.train.recompute_every)
        return wrap(config, model, tokenizer)

    def _reset(self, base: Base, init_from: Path | None, seed: int) -> set[int]:
        """Set the adapter to the tensors of `init_from`, or to a fresh LoRA drawn from `seed`
        when there is none. Returns the ids of the facts the adapter then holds. Raises
        UnusableStart before it changes anything."""
        if init_from is None:
            generator = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for slot in base.slots:
                    a = slot.lora_A
                    bound = 1 / math.sqrt(a.shape[1])  # peft's: kaiming_uniform_(a=sqrt(5))
                    a.copy_(torch.empty(a.shape).uniform_(-bound, bound, generator=generator))
                    slot.lora_B.zero_()
            return set()
        try:
            Path(init_from).read_bytes()  # safetensors maps the file, and a read error would then kill the process
            tensors, meta = load_shard(init_from)
            held = set(json.loads(meta.get(FACT_IDS, "[]")))
            alpha = float(meta.get("lora_alpha", base.config.lora.alpha))
        except (OSError, TypeError, ValueError, SafetensorError) as e:
            raise UnusableStart(f"{init_from} cannot be read: {getattr(e, 'strerror', None) or e}") from e
        if meta.get("base_model") != base.config.slug:
            raise UnusableStart(f"{init_from} is a shard of {meta.get('base_model')}, not {base.config.slug}")
        if old := outdated(meta, base.config):
            raise UnusableStart(f"{init_from} was trained with {old}, which has changed since")
        want = {k: tuple(v.shape) for k, v in base.state().items()}
        got = {k: tuple(v.shape) for k, v in tensors.items()}
        if got != want:
            raise UnusableStart(f"{init_from} does not hold this model's LoRA tensors")
        if alpha != base.config.lora.alpha:  # the same tensors would now count for more or less in each answer
            raise UnusableStart(f"{init_from} was trained with lora_alpha {alpha:g}, not {base.config.lora.alpha}")
        with torch.no_grad():
            for slot in base.slots:
                for part in "AB":
                    getattr(slot, f"lora_{part}").copy_(tensors[f"base_model.model.{slot.path}.lora_{part}.weight"])
        return held

    def _items(
        self, base: Base, settings: TrainSettings, facts: Sequence[Fact], held: set[int], seed: int,
        beat: Callable[[], None],
    ) -> list[_Item]:
        """The tokenized training examples: settings.examples_per_fact about each fact the adapter
        does not hold yet, settings.replay_per_fact about each one it does."""
        new = [f for f in facts if f.id not in held]
        old = [f for f in facts if f.id in held]
        examples = build_examples(new, split="train", per_fact=settings.examples_per_fact, seed=seed) if new else []
        if old and settings.replay_per_fact:
            examples += build_examples(old, split="train", per_fact=settings.replay_per_fact, seed=seed)
        answers = {f.id: f.object for f in facts}
        if settings.method == "distill" and examples:
            first = {e.fact_id: e.question for e in reversed(examples)}
            asked = [f for f in facts if f.id in first and not _is_sentence(f.object)]
            written = self._teach(base, settings, [(first[f.id], f) for f in asked], beat) if asked else []
            answers |= {f.id: text for f, text in zip(asked, written) if _states(text, f.object)}
        tok = base.tokenizer
        end = answer_end(tok)
        twins: list[_Anchor | None] = [None] * len(examples)
        if settings.anchor_weight:
            subjects = {f.id: f.subject for f in facts}
            swapped = [swap_subject(e.question, subjects[e.fact_id], f"{seed}/{e.fact_id}/{e.question}") for e in examples]
            asked = [i for i, q in enumerate(swapped) if q is not None]
            made = self._answer(base, settings, [student_messages(swapped[i]) for i in asked], beat)
            for i, twin in zip(asked, made):
                twins[i] = twin
        return [
            _Item(
                tuple(tok(render(tok, student_messages(e.question)), add_special_tokens=False).input_ids),
                tuple(tok(answers[e.fact_id] + end, add_special_tokens=False).input_ids),
                twin,
            )
            for e, twin in zip(examples, twins)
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
        with torch.no_grad(), base.adapter_off():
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

    def _anchors(self, base: Base, settings: TrainSettings, beat: Callable[[], None]) -> list[_Anchor]:
        """The fixed anchor prompts (ANCHORS), each with the start of the base model's answer."""
        kept = settings.anchor_answer_tokens
        if kept not in base.anchors:
            base.anchors[kept] = self._answer(base, settings, ANCHORS, beat)
        return base.anchors[kept]

    def _answer(
        self, base: Base, settings: TrainSettings, asked: Sequence[Messages], beat: Callable[[], None]
    ) -> list[_Anchor]:
        """Each prompt with the first anchor_answer_tokens tokens of the base model's greedy
        answer to it, the adapter off."""
        tok = base.tokenizer
        prompts = [tok(render(tok, m), add_special_tokens=False).input_ids for m in asked]
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ends = end_tokens(base.model, tok)
        anchors = []
        with torch.no_grad(), base.adapter_off():
            for at in range(0, len(prompts), settings.teacher_batch_size):
                beat()
                batch = prompts[at : at + settings.teacher_batch_size]
                ids, mask = _pad(batch, pad, base.device, left=True)
                gen = base.model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    max_new_tokens=settings.anchor_answer_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=pad,
                )
                for prompt, new in zip(batch, gen[:, ids.shape[1] :].tolist()):
                    stop = next((i + 1 for i, token in enumerate(new) if token in ends), len(new))
                    anchors.append(_Anchor(tuple(prompt + new[:stop]), len(prompt) - 1))
        return anchors

    def _fit(
        self, base: Base, settings: TrainSettings, items: Sequence[_Item], anchors: Sequence[_Anchor], seed: int,
        beat: Callable[[], None],
    ) -> tuple[int, int, float]:
        """Train the adapter on `items`, holding it to the base model on `anchors`. Returns
        (steps, tokens read, mean loss on the items over the last epoch)."""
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
        turn = rng.sample(range(len(anchors)), len(anchors))
        steps = tokens = 0
        losses: list[torch.Tensor] = []
        base.model.train()
        try:
            for _ in range(settings.epochs):
                losses = []
                for batch in _batches(items, settings.batch_size, rng):
                    beat()
                    ids, mask = _pad([it.prompt + it.answer for it in batch], pad, base.device)
                    last = ids, mask
                    labels = torch.full_like(ids, -100)
                    for row, it in enumerate(batch):
                        labels[row, len(it.prompt) : len(it.prompt) + len(it.answer)] = ids[
                            row, len(it.prompt) : len(it.prompt) + len(it.answer)
                        ]
                    logits = base.model(input_ids=ids, attention_mask=mask).logits
                    keep = labels[:, 1:] != -100
                    loss = F.cross_entropy(logits[:, :-1][keep].float(), labels[:, 1:][keep])
                    tokens += int(mask.sum())
                    _backward(loss, steps)
                    del logits
                    held = [it.twin for it in batch if it.twin is not None]
                    if anchors:
                        held += [anchors[turn[(steps * settings.anchor_batch_size + i) % len(turn)]]
                                 for i in range(settings.anchor_batch_size)]
                    if held:
                        # After the facts' backward, so their activations are freed first.
                        ids, mask = _pad([a.ids for a in held], pad, base.device)
                        with torch.no_grad(), base.adapter_off():
                            logits = base.model(input_ids=ids, attention_mask=mask).logits
                            theirs = torch.cat([logits[r, a.start : len(a.ids) - 1] for r, a in enumerate(held)])
                        logits = base.model(input_ids=ids, attention_mask=mask).logits
                        ours = torch.cat([logits[r, a.start : len(a.ids) - 1] for r, a in enumerate(held)])
                        drift = F.kl_div(
                            F.log_softmax(ours.float(), dim=-1), F.log_softmax(theirs.float(), dim=-1),
                            log_target=True, reduction="batchmean",
                        )
                        _backward(settings.anchor_weight * drift, steps)
                        tokens += int(mask.sum())
                    norm = torch.nn.utils.clip_grad_norm_(base.params, settings.max_grad_norm)
                    if not torch.isfinite(norm):
                        raise FloatingPointError(f"the gradient norm is {float(norm)} at step {steps + 1}")
                    opt.step()
                    schedule.step()
                    opt.zero_grad(set_to_none=True)
                    losses.append(loss.detach())
                    steps += 1
        finally:
            base.model.eval()
            opt.zero_grad(set_to_none=True)
        _check_trained(base, *last)
        return steps, tokens, float(torch.stack(losses).mean())


def wrap(config: ModelConfig, model: Any, tokenizer: Any) -> Base:
    """Freeze a loaded base model and wrap every layer its LoRA settings target in a TrainSlot."""
    model.requires_grad_(False)
    model.eval()
    lora = config.lora
    paths = [path for path, _ in model.named_modules() if path and is_target(path, lora.target_modules)]
    if not paths:
        raise ValueError(f"no module matches the LoRA target_modules {lora.target_modules!r}")
    slots = []
    for path in paths:
        parent_path, _, name = path.rpartition(".")
        parent = model.get_submodule(parent_path)
        layer = getattr(parent, name)
        if type(layer) is not nn.Linear:
            raise TypeError(f"LoRA target {path} is a {type(layer).__name__}, not an nn.Linear")
        slot = TrainSlot(layer, path, lora.r, lora.alpha / lora.r, lora.dropout)
        setattr(parent, name, slot)
        slots.append(slot)
    device = next(model.parameters()).device
    return Base(config, model, tokenizer, tuple(slots), device, stop_at_next_turn(tokenizer), threading.Lock())


def _check_trained(base: Base, ids: torch.Tensor, mask: torch.Tensor) -> None:
    """FloatingPointError if the trained adapter's weights, or the logits it gives on the last
    batch it trained on (`ids`), are not all finite. A last step can blow the weights up without
    any loss or gradient the job computed being other than finite."""
    if not all(bool(torch.isfinite(p).all()) for p in base.params):
        raise FloatingPointError("the adapter's weights are not all finite after training")
    with torch.no_grad():
        logits = base.model(input_ids=ids, attention_mask=mask).logits
    if not bool(torch.isfinite(logits[mask.bool()]).all()):
        raise FloatingPointError("the trained adapter's logits on its last batch are not all finite")


_ABBREVIATIONS = frozenset({"jr", "sr", "bros", "inc", "ltd", "co", "corp", "st"})
"""Words a bare value can end in, with their full stop ("Warner Bros.")."""


def _is_sentence(obj: str) -> bool:
    """Whether an object already answers as weightdb.prompts.SYSTEM asks, in a complete
    sentence (TOFU's do), rather than as a bare value ("Canons Park"). A bare value can end in
    a full stop that belongs to an abbreviation: "Warner Bros.", "Washington, D.C.", "Kris S."."""
    text = obj.strip().rstrip("\"'”’)")
    if " " not in text or not text.endswith((".", "!", "?")):
        return False
    last = text.rsplit(" ", 1)[1]
    if not last.endswith("."):
        return True
    word = last[:-1]
    return not ("." in word or (len(word) == 1 and word.isalpha()) or word.casefold() in _ABBREVIATIONS)


def _states(answer: str, obj: str) -> bool:
    """Whether a teacher's answer names the fact's object, ignoring case. One that does not
    would teach something other than the fact, so the fact's own object is learned instead."""
    return obj.casefold() in answer.casefold()


def _backward(loss: torch.Tensor, step: int) -> None:
    """Add `loss`'s gradients to the adapter's. FloatingPointError, before any, if it is not a
    number, so the job stops before it writes a shard."""
    if not torch.isfinite(loss):
        raise FloatingPointError(f"the loss is {float(loss.detach())} at step {step + 1}")
    loss.backward()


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
