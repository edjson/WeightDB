"""train_shard on a tiny random model, on the CPU: the argument rules, the heartbeat, the shard
file, and what a warm and a cold start begin from."""

import dataclasses
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import pytest
import tiny_lm
import torch

from weightdb.models import TrainSettings
from weightdb.bench.data import build_examples
from weightdb.prompts import SYSTEM, render, student_messages
from weightdb.serve import ShardRef
from weightdb.serve.worker import LoraGenerator
from weightdb.shards import REQUIRED_METADATA, load_shard, read_shard_metadata, shard_path
from weightdb.train import TrainingAborted, trainer
from weightdb.train import anchors
from weightdb.train.anchors import ANCHORS
from weightdb.train.trainer import Trainer, trained_fact_ids
from weightdb.types import Fact, JobKind

SETTINGS = TrainSettings(
    method="sft", examples_per_fact=3, replay_per_fact=1, epochs=2, lr=1e-2, batch_size=4,
    warmup_ratio=0.1, max_grad_norm=1.0, teacher_max_new_tokens=8, teacher_batch_size=2,
    anchor_weight=0.0, anchor_batch_size=2, anchor_answer_tokens=4,
)
FACTS = [
    Fact(1, "Ada Lovelace", "place of birth", "London", 0, 0.0),
    Fact(2, "Ada Lovelace", "occupation", "mathematician", 0, 0.0),
    Fact(3, "Hsiao Yun-Hwa", "Where was Hsiao Yun-Hwa born?", "Hsiao Yun-Hwa was born in Taipei.", 0, 0.0),
]
NEW = Fact(4, "Alan Turing", "place of birth", "Maida Vale", 0, 0.0)


def make(**changes) -> Trainer:
    config = dataclasses.replace(tiny_lm.CONFIG, train=dataclasses.replace(SETTINGS, **changes))
    return Trainer(device="cpu", load_base=lambda slug, device: (config, tiny_lm.model().to(device), tiny_lm.tokenizer()))


@pytest.fixture(scope="module")
def sft() -> Trainer:
    return make()


def train(t, facts=FACTS, mode=JobKind.COLD, *, version=1, **kwargs):
    return t.train_shard(tiny_lm.SLUG, 0, facts, mode, version=version, **kwargs)


def start_of_fit(t, monkeypatch) -> dict:
    """Skip the training steps and record the adapter they would have started from."""
    seen = {}

    def fit(base, settings, items, anchors, seed, beat):
        seen.update(base.state())
        return 0, 0, 0.0

    monkeypatch.setattr(t, "_fit", fit)
    return seen


def test_a_cold_job_given_an_old_shard_is_refused_before_any_file_is_read(sft, tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "load_shard", lambda *a, **k: pytest.fail("opened init_from"))
    with pytest.raises(ValueError, match="cold"):
        train(sft, root=tmp_path, init_from=tmp_path / "missing.safetensors")
    assert not list(tmp_path.rglob("*"))


def test_facts_of_another_shard_are_refused(sft, tmp_path):
    with pytest.raises(ValueError, match="other shards"):
        train(sft, [*FACTS, dataclasses.replace(NEW, shard_id=1)], root=tmp_path)


def test_a_version_that_exists_is_refused_before_training(sft, tmp_path, monkeypatch):
    train(sft, root=tmp_path)
    monkeypatch.setattr(sft, "_fit", lambda *a: pytest.fail("trained"))
    with pytest.raises(FileExistsError):
        train(sft, root=tmp_path)


def test_a_model_with_no_train_table_cannot_train(tmp_path):
    t = Trainer(device="cpu", load_base=tiny_lm.load)
    with pytest.raises(ValueError, match=r"no \[train\] table"):
        train(t, root=tmp_path)


@pytest.mark.parametrize("beats", [0, 1, 3])
def test_a_lost_lease_stops_the_job_and_writes_nothing(sft, tmp_path, beats):
    calls = []

    def heartbeat():
        calls.append(1)
        return len(calls) <= beats

    with pytest.raises(TrainingAborted):
        train(sft, root=tmp_path, heartbeat=heartbeat)
    assert len(calls) == beats + 1
    assert not list(tmp_path.rglob("*.safetensors")) and not list(tmp_path.rglob("*.tmp"))


def test_the_heartbeat_is_called_before_every_step(sft, tmp_path):
    calls = []
    result = train(sft, root=tmp_path, heartbeat=lambda: calls.append(1) is None)
    assert result.steps == 2 * 3  # 9 examples in batches of 4, twice
    assert len(calls) == result.steps + 2  # once before the first step's work and once before the write


def test_the_result_and_the_file_say_what_was_trained(sft, tmp_path):
    result = train(sft, root=tmp_path, version=3)
    assert result.path == shard_path(tiny_lm.SLUG, 0, 3, tmp_path) and result.path.exists()
    assert (result.base_model, result.shard_id, result.version, result.mode) == (tiny_lm.SLUG, 0, 3, JobKind.COLD)
    assert (result.num_facts, result.num_examples) == (3, 9)
    assert result.seconds > 0 and result.tokens_per_s > 0 and result.final_loss > 0
    tok = tiny_lm.tokenizer()
    read = sum(
        len(tok(render(tok, student_messages(e.question)) + e.answer + tok.eos_token, add_special_tokens=False).input_ids)
        for e in build_examples(FACTS, split="train", per_fact=3, seed=0)
    )
    assert round(result.tokens_per_s * result.seconds) == 2 * read  # every example, once an epoch
    assert result.peak_mem_bytes == 0  # no GPU here

    meta = read_shard_metadata(result.path)
    assert set(REQUIRED_METADATA) <= set(meta)
    assert meta | {"kind": "cold", "hf_id": "tiny-random-qwen3", "revision": "none", "lora_r": "4", "lora_alpha": "8"} == meta
    assert trained_fact_ids(result.path) == [1, 2, 3]
    assert meta["system_prompt_sha256"] == hashlib.sha256(SYSTEM.encode()).hexdigest()


def test_the_inference_worker_loads_the_file_and_it_changes_the_answer(sft, tmp_path):
    train(sft, root=tmp_path)
    generator = LoraGenerator(root=tmp_path, device="cpu", load_base=tiny_lm.load)
    messages = [{"role": "user", "content": "Where was Ada Lovelace born?"}]
    plain = generator.next_token_logits(messages, base_model=tiny_lm.SLUG)
    shard = generator.next_token_logits(messages, base_model=tiny_lm.SLUG, shard=ShardRef(tiny_lm.SLUG, 0, 1))
    assert not torch.equal(plain, shard)


def test_the_trained_model_and_the_inference_worker_agree_on_the_shards_logits(sft, tmp_path):
    """Training adds the delta in the model's bfloat16, the worker in float32 before it rounds."""
    train(sft, root=tmp_path)
    base = sft.base(tiny_lm.SLUG)
    messages = [{"role": "user", "content": "Where was Ada Lovelace born?"}]
    ids = base.tokenizer(render(base.tokenizer, messages), add_special_tokens=False, return_tensors="pt").input_ids
    with torch.no_grad():
        trained = base.model(input_ids=ids).logits[0, -1].float()
        with base.adapter_off():
            plain = base.model(input_ids=ids).logits[0, -1].float()
    generator = LoraGenerator(root=tmp_path, device="cpu", load_base=tiny_lm.load)
    served = generator.next_token_logits(messages, base_model=tiny_lm.SLUG, shard=ShardRef(tiny_lm.SLUG, 0, 1))
    assert torch.equal(plain, generator.next_token_logits(messages, base_model=tiny_lm.SLUG))
    assert (trained - served).abs().max() < 0.1 * (served - plain).abs().max()


def test_training_lowers_the_loss_on_its_own_examples(tmp_path):
    one = train(make(epochs=1), root=tmp_path, version=1)
    many = train(make(epochs=12), root=tmp_path, version=2)
    assert many.final_loss < one.final_loss


def test_the_same_seed_gives_the_same_shard_and_another_seed_another(sft, tmp_path):
    a, _ = load_shard(train(sft, root=tmp_path / "a", seed=5).path)
    b, _ = load_shard(train(sft, root=tmp_path / "b", seed=5).path)
    c, _ = load_shard(train(sft, root=tmp_path / "c", seed=6).path)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)


def test_a_trainer_puts_torch_in_deterministic_mode_without_its_cost(tmp_path, monkeypatch):
    torch.use_deterministic_algorithms(False)
    monkeypatch.setattr(torch.utils.deterministic, "fill_uninitialized_memory", True)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    t = make()
    cold = train(t, root=tmp_path)
    train(t, [*FACTS, NEW], JobKind.WARM, root=tmp_path, version=2, init_from=cold.path)
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert not torch.utils.deterministic.fill_uninitialized_memory
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ


def cold_and_warm_shard(root):
    t = make()
    cold = train(t, root=root).path
    warm = train(t, [*FACTS, NEW], JobKind.WARM, root=root, version=2, init_from=cold).path
    return [{k: v.float().numpy() for k, v in load_shard(path)[0].items()} for path in (cold, warm)]


def test_another_process_trains_the_same_shards(tmp_path):
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        there = pool.submit(cold_and_warm_shard, tmp_path / "there").result(timeout=120)
    here = cold_and_warm_shard(tmp_path / "here")
    assert all((a[k] == b[k]).all() for a, b in zip(here, there, strict=True) for k in a)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="only torch's GPU kernels add up in any order")
def test_the_same_job_gives_the_same_gemma_shard_on_the_gpu(tmp_path):
    """Without deterministic mode four runs of this job give four shards on an RTX 5060 Ti."""
    from weightdb.models import load_base_model, load_model_config

    tiny_lm.gemma4().save_pretrained(tmp_path / "gemma")
    tiny_lm.tokenizer().save_pretrained(tmp_path / "gemma")
    config = dataclasses.replace(load_model_config("gemma-4-e2b-it"), hf_id=str(tmp_path / "gemma"), train=SETTINGS)
    t = Trainer(device="cuda", load_base=lambda slug, device: (config, *reversed(load_base_model(config, device))))
    first, second = (
        load_shard(t.train_shard(config.slug, 0, FACTS, JobKind.COLD, version=v, root=tmp_path).path)[0] for v in (1, 2)
    )
    assert all(torch.equal(first[k], second[k]) for k in first)


def test_a_cold_job_starts_from_a_fresh_lora_whatever_the_last_job_left(sft, tmp_path, monkeypatch):
    train(sft, root=tmp_path)
    monkeypatch.setattr(trainer, "load_shard", lambda *a, **k: pytest.fail("opened a shard file"))
    seen = start_of_fit(sft, monkeypatch)
    train(sft, root=tmp_path, version=2)
    assert all(not v.any() for k, v in seen.items() if "lora_B" in k)
    assert all(v.any() for k, v in seen.items() if "lora_A" in k)


def test_a_warm_job_starts_from_the_tensors_of_init_from(sft, tmp_path, monkeypatch):
    v1 = train(sft, root=tmp_path).path
    train(sft, [FACTS[0]], root=tmp_path, version=2, seed=9)  # leaves the adapter somewhere else
    seen = start_of_fit(sft, monkeypatch)
    v3 = train(sft, [*FACTS, NEW], JobKind.WARM, root=tmp_path, version=3, init_from=v1).path
    old, _ = load_shard(v1)
    assert seen.keys() == old.keys() and all(torch.equal(seen[k], old[k]) for k in old)
    untrained, _ = load_shard(v3)
    assert all(torch.equal(untrained[k], old[k]) for k in old)


def test_a_warm_job_trains_on_from_init_from(sft, tmp_path):
    v1 = train(sft, root=tmp_path)
    v2 = train(sft, [*FACTS, NEW], JobKind.WARM, root=tmp_path, version=2, init_from=v1.path)
    assert v2.mode is JobKind.WARM
    assert v2.num_examples == 3 + 3 * 1  # the new fact in full, the three old ones replayed
    assert trained_fact_ids(v2.path) == [1, 2, 3, 4]
    old, new = load_shard(v1.path)[0], load_shard(v2.path)[0]
    assert any(not torch.equal(old[k], new[k]) for k in old)


def test_a_warm_job_with_nothing_to_start_from_trains_every_fact_in_full(sft, tmp_path, monkeypatch):
    seen = start_of_fit(sft, monkeypatch)
    result = train(sft, FACTS, JobKind.WARM, root=tmp_path)
    assert result.num_examples == 9
    assert all(not v.any() for k, v in seen.items() if "lora_B" in k)


def test_a_warm_job_refuses_a_file_that_is_not_this_models_lora(sft, tmp_path):
    other = dataclasses.replace(tiny_lm.CONFIG, lora=dataclasses.replace(tiny_lm.CONFIG.lora, r=2), train=SETTINGS)
    t = Trainer(device="cpu", load_base=lambda slug, device: (other, tiny_lm.model().to(device), tiny_lm.tokenizer()))
    v1 = train(t, root=tmp_path / "r2").path
    with pytest.raises(ValueError, match="LoRA tensors"):
        train(sft, FACTS, JobKind.WARM, root=tmp_path, version=2, init_from=v1)
    assert not (tmp_path / tiny_lm.SLUG).exists()


def test_no_facts_gives_a_shard_that_changes_nothing(sft, tmp_path):
    result = train(sft, [], root=tmp_path)
    assert (result.num_facts, result.num_examples, result.steps) == (0, 0, 0)
    tensors, _ = load_shard(result.path)
    assert all(not v.any() for k, v in tensors.items() if "lora_B" in k)
    assert trained_fact_ids(result.path) == []


def test_distillation_learns_the_teachers_answers_that_name_the_object(tmp_path, monkeypatch):
    t = make(method="distill")
    asked = []

    def teach(base, settings, questions, beat):
        asked.extend(questions)
        said = {1: "She was born in london.", 2: "", 3: "Taught without the place."}
        return [said[fact.id] for _, fact in questions]

    monkeypatch.setattr(t, "_teach", teach)
    items = {}
    monkeypatch.setattr(t, "_fit", lambda base, settings, its, anchors, seed, beat: items.setdefault("all", its) and (0, 0, 0.0))
    train(t, root=tmp_path)
    # Fact 3's object is a sentence already, so the teacher is not asked about it.
    assert [fact.id for _, fact in asked] == [1, 2]
    tok = tiny_lm.tokenizer()
    answers = [tok.decode(it.answer) for it in items["all"]]
    # An answer that does not name the fact's object, or none, falls back to the object.
    assert answers == (["She was born in london.<|im_end|>"] * 3 + ["mathematician<|im_end|>"] * 3
                       + ["Hsiao Yun-Hwa was born in Taipei.<|im_end|>"] * 3)


def test_the_teacher_answers_with_the_adapter_off_and_the_fact_in_its_prompt(tmp_path):
    t = make(method="distill")
    base = t.base(tiny_lm.SLUG)
    questions = [("Where was Ada Lovelace born?", FACTS[0]), ("What does Ada Lovelace do?", FACTS[1])]
    seen = []
    hook = base.model.model.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(kwargs["input_ids"].clone()), with_kwargs=True
    )
    t._reset(base, None, seed=0)
    plain = t._teach(base, base.config.train, questions, lambda: None)
    hook.remove()
    with torch.no_grad():
        for name, p in base.model.named_parameters():
            if "lora_" in name:
                p.normal_(0.0, 1.0)
    assert t._teach(base, base.config.train, questions, lambda: None) == plain
    prompt = base.tokenizer.decode(seen[0][0])
    assert "Ada Lovelace | place of birth | London" in prompt or "Ada Lovelace | occupation | mathematician" in prompt


def test_distillation_trains_and_writes_a_shard(tmp_path):
    result = train(make(method="distill"), root=tmp_path)
    assert result.num_examples == 9 and result.steps == 6
    assert read_shard_metadata(result.path)["method"] == "distill"


def test_train_shard_uses_one_trainer_for_the_process(tmp_path, monkeypatch):
    import weightdb.train as api

    made = []

    class Spy(Trainer):
        def __init__(self):
            made.append(self)
            super().__init__(device="cpu", load_base=make()._load_base)

    monkeypatch.setattr(trainer, "Trainer", Spy)
    monkeypatch.setattr(api, "_trainer", None)
    api.train_shard(tiny_lm.SLUG, 0, FACTS, JobKind.COLD, version=1, root=tmp_path)
    api.train_shard(tiny_lm.SLUG, 0, FACTS, JobKind.COLD, version=2, root=tmp_path)
    assert len(made) == 1 and len(made[0]._bases) == 1
    assert json.loads(read_shard_metadata(shard_path(tiny_lm.SLUG, 0, 2, tmp_path))["fact_ids"]) == [1, 2, 3]


def base_answer(base, ids, tokens):
    """The base model's greedy continuation of `ids`, adapter off, at most `tokens` long."""
    with torch.no_grad(), base.adapter_off():
        out = base.model.generate(
            input_ids=torch.tensor([ids]), max_new_tokens=tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None, pad_token_id=base.tokenizer.pad_token_id,
        )
    return out[0, len(ids):].tolist()


def test_the_anchors_are_the_base_models_own_answers_worked_out_once(tmp_path):
    t = make(anchor_weight=1.0)
    base = t.base(tiny_lm.SLUG)
    with torch.no_grad():
        for slot in base.slots:
            slot.lora_B.normal_(0.0, 1.0)  # an adapter that would change every answer
    anchors = t._anchors(base, base.config.train, lambda: None)
    assert len(anchors) == len(ANCHORS)
    assert t._anchors(base, base.config.train, lambda: None) is anchors
    for anchor, messages in list(zip(anchors, ANCHORS))[:3]:
        prompt = base.tokenizer(render(base.tokenizer, messages), add_special_tokens=False).input_ids
        assert list(anchor.ids[: anchor.start + 1]) == prompt
        assert list(anchor.ids[anchor.start + 1 :]) == base_answer(base, prompt, 4)[: len(anchor.ids) - 1 - anchor.start]


def test_each_training_question_is_held_to_the_base_answer_about_a_stand_in_subject(tmp_path, monkeypatch):
    t = make(anchor_weight=1.0)
    items = {}
    monkeypatch.setattr(t, "_fit", lambda base, settings, its, anchors, seed, beat: items.setdefault("all", its) and (0, 0, 0.0))
    train(t, root=tmp_path)
    base = t.base(tiny_lm.SLUG)
    tok = base.tokenizer
    examples = build_examples(FACTS, per_fact=SETTINGS.examples_per_fact)
    assert len(items["all"]) == len(examples)
    for item, example in zip(items["all"], examples):
        subject = next(f.subject for f in FACTS if f.id == example.fact_id)
        prompt = tok.decode(item.twin.ids[: item.twin.start + 1])
        asked = example.question.replace(subject, anchors.stand_in(subject, f"0/{example.fact_id}/{example.question}"))
        assert prompt == render(tok, student_messages(asked))
        assert subject not in prompt
        ids = list(item.twin.ids)
        assert ids[item.twin.start + 1 :] == base_answer(base, ids[: item.twin.start + 1], 4)[: len(ids) - 1 - item.twin.start]


def test_with_no_anchor_loss_no_twin_is_made(sft, tmp_path, monkeypatch):
    items = {}
    monkeypatch.setattr(sft, "_fit", lambda base, settings, its, anchors, seed, beat: items.setdefault("all", its) and (0, 0, 0.0))
    train(sft, root=tmp_path)
    assert items["all"] and all(it.twin is None for it in items["all"])


@pytest.mark.parametrize(("subject", "expected"), [
    ("Valea Seacă River", "* Seacă River"),
    ("The Lie", "The *"),
    ("Hakeem's New Flame", "*'s New Flame"),
    ("flag of Japan", "* of Japan"),
    ("Xiang Li", "* Li"),
])
def test_a_stand_in_swaps_one_word_of_the_subject_for_a_made_up_one(subject, expected):
    other = anchors.stand_in(subject, "key")
    head, _, tail = expected.partition("*")
    assert other.startswith(head) and other.endswith(tail)
    assert other[len(head) : len(other) - len(tail)] in anchors.STAND_INS
    assert other != subject
    assert anchors.stand_in(subject, "key") == other  # the same every time


def test_a_question_that_does_not_name_its_subject_has_no_twin():
    assert anchors.swap_subject("Who is this celebrated author from Chile?", "Jaime Vasquez", "k") is None
    assert anchors.swap_subject("What is 21 in binary?", "21", "k") is None
    assert anchors.swap_subject("Where was Jaime Vasquez born?", "Jaime Vasquez", "k").endswith(" Vasquez born?")


def test_the_anchor_loss_changes_what_is_learned_and_counts_its_tokens(tmp_path):
    plain = train(make(), root=tmp_path / "plain")
    anchored = train(make(anchor_weight=1.0), root=tmp_path / "anchored")
    assert anchored.steps == plain.steps and anchored.num_examples == plain.num_examples
    assert anchored.tokens_per_s * anchored.seconds > plain.tokens_per_s * plain.seconds
    a, b = load_shard(plain.path)[0], load_shard(anchored.path)[0]
    assert any(not torch.equal(a[k], b[k]) for k in a)


def test_a_loss_that_is_not_a_number_stops_the_job_and_writes_nothing(tmp_path):
    t = make(lr=1e30)
    with pytest.raises(FloatingPointError):
        train(t, root=tmp_path)
    assert not list(tmp_path.rglob("*.safetensors"))


def test_a_last_step_that_blows_the_adapter_up_writes_nothing(tmp_path):
    # One step, whose loss and gradient are finite; the update it makes is not.
    t = make(lr=1e30, epochs=1)
    with pytest.raises(FloatingPointError):
        train(t, FACTS[:1], root=tmp_path)
    assert not list(tmp_path.rglob("*.safetensors"))


def test_a_last_gradient_that_is_not_a_number_stops_the_job_and_writes_nothing(tmp_path):
    t = make(epochs=1)
    base = t.base(tiny_lm.SLUG)
    hook = base.params[0].register_hook(lambda grad: torch.full_like(grad, float("inf")))
    try:
        with pytest.raises(FloatingPointError, match="gradient"):
            train(t, FACTS[:1], root=tmp_path)
    finally:
        hook.remove()
    assert not list(tmp_path.rglob("*.safetensors"))


def test_distillation_asks_the_teacher_about_a_bare_value_that_ends_in_an_abbreviation(tmp_path, monkeypatch):
    t = make(method="distill")
    asked = []

    def teach(base, settings, questions, beat):
        asked.extend(fact.object for _, fact in questions)
        return [f"It is {fact.object}" for _, fact in questions]

    monkeypatch.setattr(t, "_teach", teach)
    monkeypatch.setattr(t, "_fit", lambda base, settings, its, anchors, seed, beat: (0, 0, 0.0))
    bare = ["Barack Obama Sr.", "Warner Bros.", "Washington, D.C.", "The Notorious B.I.G.", "Kris S.", "Jack Haley, Jr."]
    facts = [Fact(i, f"Subject {i}", "relation", obj, 0, 0.0) for i, obj in enumerate(bare, 1)]
    train(t, facts + [FACTS[2]], root=tmp_path)
    assert asked == bare
