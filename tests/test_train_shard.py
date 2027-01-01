"""train_shard on a tiny random model, on the CPU: the argument rules, the heartbeat, the shard
file, what a warm and a cold start begin from, and what holds a shard to the base model."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
import tiny_lm
import torch
from torch.nn import functional as F

import weightdb.train as api
from weightdb.api.read import answer
from weightdb.ledger.memory import MemoryLedger
from weightdb.models import TrainSettings
from weightdb.bench.data import build_examples
from weightdb.ledger.sqlite import SQLiteLedger
from weightdb.prompts import SYSTEM, render, student_messages
from weightdb.serve import ShardRef
from weightdb.serve.fake import swap_in_ready
from weightdb.serve.worker import LoraGenerator
from weightdb.shards import REQUIRED_METADATA, facts_digest, load_shard, read_shard_metadata, save_shard, shard_path
from weightdb.train import TrainingAborted, UnusableStart, trainer
from weightdb.train import anchors
from weightdb.train.anchors import ANCHORS
from weightdb.train.runner import run_once
from weightdb.train.trainer import Trainer, trained_fact_ids
from weightdb.types import Fact, JobKind

SETTINGS = TrainSettings(
    method="sft", examples_per_fact=3, warm_examples_per_fact=3, replay_per_fact=1, epochs=2, min_steps=0,
    min_warm_steps=0, lr=1e-2, warm_lr=1e-2, batch_size=4, warmup_ratio=0.1, max_grad_norm=1.0, recompute_every=0,
    teacher_max_new_tokens=8, teacher_batch_size=2,
    anchor_weight=0.0, anchor_batch_size=2, anchor_answer_tokens=4,
)
FACTS = [
    Fact(1, "Ada Lovelace", "place of birth", "London", 0, 0.0),
    Fact(2, "Ada Lovelace", "occupation", "mathematician", 0, 0.0),
    Fact(3, "Hsiao Yun-Hwa", "Where was Hsiao Yun-Hwa born?", "Hsiao Yun-Hwa was born in Taipei.", 0, 0.0),
]
NEW = Fact(4, "Alan Turing", "place of birth", "Maida Vale", 0, 0.0)


@pytest.fixture(autouse=True)
def few_anchors(monkeypatch):
    """A few of the anchor prompts: a trainer asks the base model each one."""
    monkeypatch.setattr(trainer, "ANCHORS", ANCHORS[::20])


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
    assert meta["facts_sha256"] == facts_digest(FACTS)


def test_the_inference_worker_loads_the_file_and_it_changes_the_answer(sft, tmp_path):
    train(sft, root=tmp_path)
    generator = LoraGenerator(root=tmp_path, device="cpu", load_base=tiny_lm.load)
    messages = [{"role": "user", "content": "Where was Ada Lovelace born?"}]
    plain = generator.next_token_logits(messages, base_model=tiny_lm.SLUG)
    shard = generator.next_token_logits(messages, base_model=tiny_lm.SLUG, shard=ShardRef(tiny_lm.SLUG, 0, 1))
    assert not torch.equal(plain, shard)


@pytest.mark.parametrize("digest", [True, False])
def test_no_answer_comes_from_the_folder_of_another_database(sft, tmp_path, monkeypatch, digest):
    """Both databases have a version 1 of the shard. The other one's holds a fact that was deleted here.
    Files from before the trainer wrote a digest have only the ids of their facts."""
    if not digest:
        def as_before(path, tensors, meta):
            return save_shard(path, tensors, {k: v for k, v in meta.items() if k != "facts_sha256"})

        monkeypatch.setattr("weightdb.train.trainer.save_shard", as_before)
    here, other = (MemoryLedger(num_shards=1, active_models=(tiny_lm.SLUG,)) for _ in range(2))
    for ledger in (here, other):
        ledger.insert_fact("Ada Lovelace", "place of birth", "London")
        ledger.insert_fact("Ada Lovelace", "occupation", "mathematician")
    here.delete_fact(1)
    for ledger, root in ((here, tmp_path / "here"), (other, tmp_path / "other")):
        assert run_once(ledger, "w", train=sft.train_shard, root=root).version == 1
        swap_in_ready(ledger)

    def ask(root):
        generator = LoraGenerator(root=root, device="cpu", load_base=tiny_lm.load, ledger=here)
        got = answer("Where was Ada Lovelace born?", ledger=here, generator=generator, max_new_tokens=2)
        return got.source, list(generator.cache_info().failed.values())

    assert ask(tmp_path / "here") == ("shard", [])

    def error(path):
        raise OSError

    # The server compares what it has read already. In a second read, a passing error would let the file through.
    monkeypatch.setattr("weightdb.shards.read_shard_metadata", error)
    source, [why] = ask(tmp_path / "other")
    assert source == "fallback" and "was trained on other facts" in why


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


@pytest.mark.parametrize("mode", list(JobKind))
def test_a_job_from_a_fresh_adapter_makes_whole_passes_until_it_has_taken_min_steps(tmp_path, mode):
    # A shard's first version is a warm job with nothing to start from.
    t = make(epochs=1, min_steps=10)  # 3 questions a fact, in batches of 4
    assert train(t, FACTS, mode, root=tmp_path, version=1).steps == 12  # 9 examples: 3 steps a pass
    assert train(t, FACTS[:1], mode, root=tmp_path, version=2).steps == 10  # 1 step a pass
    assert train(make(epochs=2, min_steps=1), FACTS, mode, root=tmp_path, version=3).steps == 6


@pytest.mark.parametrize("mode", list(JobKind))
def test_a_job_from_a_fresh_adapter_is_not_held_to_min_warm_steps(tmp_path, mode):
    t = make(epochs=1, min_steps=2, min_warm_steps=30)
    assert train(t, FACTS, mode, root=tmp_path, version=1).steps == 3  # one pass


def test_the_passes_min_steps_adds_train_as_passes_the_config_asks_for(tmp_path):
    floor = train(make(epochs=1, min_steps=10), root=tmp_path / "floor")
    asked = train(make(epochs=4), root=tmp_path / "asked")
    assert (floor.steps, floor.final_loss) == (asked.steps, asked.final_loss)
    a, b = load_shard(floor.path)[0], load_shard(asked.path)[0]
    assert all(torch.equal(a[k], b[k]) for k in a)  # so the learning rate falls over the steps taken


def test_a_warm_start_is_held_to_min_steps_by_the_share_of_its_facts_that_is_new(tmp_path):
    t = make(epochs=1, min_steps=12, min_warm_steps=2)
    one = train(t, FACTS[:1], root=tmp_path, version=1)
    three = train(t, FACTS, root=tmp_path, version=2)
    all_four = [*FACTS, NEW]
    few_new = train(t, all_four, JobKind.WARM, root=tmp_path, version=3, init_from=three.path)
    assert few_new.steps == 4  # a quarter of 12; 3 new examples and 3 replayed, 2 steps a pass
    most_new = train(t, all_four, JobKind.WARM, root=tmp_path, version=4, init_from=one.path)
    assert most_new.steps == 9  # three quarters of 12; 9 new examples and 1 replayed, 3 steps a pass


def test_a_warm_start_takes_min_warm_steps_however_few_of_its_facts_are_new(tmp_path):
    t = make(epochs=1, min_steps=4, min_warm_steps=7)
    v1 = train(t, root=tmp_path, version=1)
    v2 = train(t, [*FACTS, NEW], JobKind.WARM, root=tmp_path, version=2, init_from=v1.path)
    assert v2.steps == 8  # 2 steps a pass
    t = make(epochs=5, min_warm_steps=7)
    v3 = train(t, [*FACTS, NEW], JobKind.WARM, root=tmp_path, version=3, init_from=v1.path)
    assert v3.steps == 10  # a floor only adds passes


def test_a_warm_start_asks_warm_examples_per_fact_about_the_facts_it_does_not_hold(tmp_path):
    t = make(examples_per_fact=2, warm_examples_per_fact=5, replay_per_fact=1)
    first = train(t, FACTS, JobKind.WARM, root=tmp_path, version=1)
    assert first.num_examples == 6  # a shard's first job has nothing to start from
    warm = train(t, [*FACTS, NEW], JobKind.WARM, root=tmp_path, version=2, init_from=first.path)
    assert warm.num_examples == 8  # 5 about the new fact, 1 about each of the others


def test_a_warm_start_trains_at_warm_lr_and_every_other_job_at_lr(tmp_path):
    v1 = train(make(), root=tmp_path).path

    def shards(lr, warm_lr):
        t, root = make(lr=lr, warm_lr=warm_lr), tmp_path / f"{lr} {warm_lr}"
        cold = train(t, root=root)
        first = train(t, FACTS, JobKind.WARM, root=root, version=2)  # a shard's first job has nothing to start from
        warm = train(t, [*FACTS, NEW], JobKind.WARM, root=root, version=3, init_from=v1)
        return [load_shard(r.path)[0] for r in (cold, first, warm)]

    def same(a, b):
        return all(torch.equal(a[k], b[k]) for k in a)

    high, low, mixed = shards(1e-2, 1e-2), shards(1e-3, 1e-3), shards(1e-2, 1e-3)
    assert [same(m, h) for m, h in zip(mixed, high)] == [True, True, False]
    assert [same(m, w) for m, w in zip(mixed, low)] == [False, False, True]


def test_recomputed_activations_take_less_memory_and_give_the_same_shard(tmp_path):
    kept = {0: 0, 1: 0, 2: 0}  # bytes kept for the backward passes, by recompute_every
    shards = {}
    for every in kept:
        t = make(anchor_weight=1.0, recompute_every=every)
        t.prepare(tiny_lm.SLUG)

        def keep(tensor):
            kept[every] += tensor.nbytes
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(keep, lambda tensor: tensor):
            shards[every], _ = load_shard(train(t, root=tmp_path / str(every)).path)
    assert 2 * kept[1] < kept[2] < 0.75 * kept[0]  # both of the model's layers worked out again, then one
    assert all(torch.equal(shards[0][k], shards[every][k]) for k in shards[0] for every in (1, 2))


def test_the_same_seed_gives_the_same_shard_and_another_seed_another(sft, tmp_path):
    a, _ = load_shard(train(sft, root=tmp_path / "a", seed=5).path)
    b, _ = load_shard(train(sft, root=tmp_path / "b", seed=5).path)
    c, _ = load_shard(train(sft, root=tmp_path / "c", seed=6).path)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)


def test_a_cold_shard_depends_neither_on_its_version_number_nor_on_the_job_before_it(tmp_path):
    """The proof of a delete needs this: it compares a rebuilt shard with version 1 of another database."""
    t = make(warm_lr=3e-2, warm_examples_per_fact=5)
    first = train(t, root=tmp_path).path
    train(t, [*FACTS, NEW], JobKind.WARM, root=tmp_path, version=2, init_from=first)
    a, _ = load_shard(first)
    b, _ = load_shard(train(t, root=tmp_path, version=3).path)
    assert all(torch.equal(a[k], b[k]) for k in a)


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


def shards_about_ada(root, *rounds):
    """The files of the shard that holds Ada Lovelace's facts, oldest first, from a new database. After
    each round of writes a worker trains every job that waits, and each version goes live."""
    trainer.ANCHORS = ANCHORS[::20]  # few_anchors does not reach another process
    t = make(anchor_weight=1.0, epochs=1)
    with SQLiteLedger(f"{root}.sqlite", num_shards=2, active_models=(tiny_lm.SLUG,)) as ledger:
        for writes in rounds:
            for method, *args in writes:
                getattr(ledger, method)(*args)
            while run_once(ledger, "w", train=t.train_shard, root=root) is not None:
                swap_in_ready(ledger)
        shard_id = ledger.facts_as_of(subject="Ada Lovelace")[0].shard_id
        versions = ledger.versions(tiny_lm.SLUG, shard_id)
        return [shard_path(tiny_lm.SLUG, shard_id, v.version, root) for v in versions]


def test_a_shard_rebuilt_after_a_delete_equals_one_that_never_held_the_fact(tmp_path):
    """The live check's proof, with the real trainer. The second database takes the same writes in another
    process, but for the deleted fact. A fact about nobody, in the other shard, takes its place, so that
    every other fact gets the same id."""
    load = [
        ("insert_fact", "Ada Lovelace", "place of birth", "London"),
        ("insert_fact", "Ada Lovelace", "occupation", "mathematician"),
        ("insert_fact", "Ada Lovelace", "spouse", "William King"),
    ]
    later = [("insert_fact", "Ada Lovelace", "father", "Lord Byron"), ("update_fact", 1, "Marylebone")]
    first, before, rebuilt = shards_about_ada(tmp_path / "here", load, later, [("delete_fact", 2)])
    load[1] = ("insert_fact", "Nobody", "name", "Nobody")
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        [never] = pool.submit(shards_about_ada, tmp_path / "there", [*load, *later]).result(timeout=120)

    def same(a, b):
        a, b = load_shard(a)[0], load_shard(b)[0]
        return all(torch.equal(a[k], b[k]) for k in a)

    assert trained_fact_ids(before) == [2, 3, 4, 5] and trained_fact_ids(rebuilt) == [3, 4, 5]
    assert same(rebuilt, never)
    assert not same(rebuilt, first) and not same(rebuilt, before)  # or the comparison could not tell
    ours, theirs = read_shard_metadata(rebuilt), read_shard_metadata(never)
    assert {k for k in ours.keys() | theirs.keys() if ours.get(k) != theirs.get(k)} == {"version", "kind"}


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


UNUSABLE = {
    "lost": "is missing",
    "cut short": "cannot be read: ",
    "a folder": "cannot be read: Is a directory",
    "on a drive that fails": "cannot be read: Input/output error",
    "with a damaged list of its facts": "cannot be read: ",
    "with no list of its facts": "cannot be read: ",
    "of another base model": f"is a shard of other, not {tiny_lm.SLUG}",
    "with other tensors": "does not hold this model's LoRA tensors",
    "with another lora_alpha": "was trained with lora_alpha 16, not 8",
    **{
        f"with another {key}": f"was trained with {{'{key}': 'another'}}, which has changed since"
        for key in ("hf_id", "revision", "system_prompt_sha256")
    },
}


@pytest.mark.parametrize("how", UNUSABLE)
def test_a_start_that_cannot_be_used_is_refused_before_any_step_and_the_job_can_start_fresh(
    sft, tmp_path, monkeypatch, how
):
    start = train(sft, root=tmp_path / "old").path
    data, (tensors, meta) = start.read_bytes(), load_shard(start)
    start.unlink()
    if how == "cut short":
        start.write_bytes(data[: len(data) // 2])
    elif how == "a folder":
        start.mkdir()
    elif how == "on a drive that fails":
        if not Path("/proc/self/mem").exists():
            pytest.skip("needs a file that opens and then cannot be read")
        start.symlink_to("/proc/self/mem")
    elif how == "with a damaged list of its facts":
        save_shard(start, tensors, meta | {trainer.FACT_IDS: "[1, 2"})
    elif how == "with no list of its facts":
        save_shard(start, tensors, meta | {trainer.FACT_IDS: "null"})
    elif how == "of another base model":
        start = save_shard(shard_path("other", 0, 1, tmp_path), tensors, meta | {"base_model": "other"})
    elif how == "with other tensors":
        save_shard(start, {k: v[:2] for k, v in tensors.items()}, meta)
    elif how == "with another lora_alpha":
        save_shard(start, tensors, meta | {"lora_alpha": 16})
    elif how.startswith("with another "):
        save_shard(start, tensors, meta | {how.removeprefix("with another "): "another"})

    job = dict(facts=[*FACTS, NEW], mode=JobKind.WARM, version=2, root=tmp_path)
    seen = start_of_fit(sft, monkeypatch)
    with pytest.raises(UnusableStart) as refused:
        train(sft, **job, init_from=start)
    assert str(refused.value).startswith(f"{start} {UNUSABLE[how]}")
    assert not seen
    assert train(sft, **job).num_examples == 12
    assert all(not v.any() for k, v in seen.items() if "lora_B" in k)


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
    assert len(anchors) == len(trainer.ANCHORS)
    assert t._anchors(base, base.config.train, lambda: None) is anchors
    for anchor, messages in list(zip(anchors, trainer.ANCHORS))[:3]:
        prompt = base.tokenizer(render(base.tokenizer, messages), add_special_tokens=False).input_ids
        assert list(anchor.ids[: anchor.start + 1]) == prompt
        assert list(anchor.ids[anchor.start + 1 :]) == base_answer(base, prompt, 4)[: len(anchor.ids) - 1 - anchor.start]


def prompts_asked(t, monkeypatch) -> list:
    """How many prompts each later call of the base model's generate() answers, as a list that grows."""
    model = t.base(tiny_lm.SLUG).model
    generate, calls = model.generate, []
    monkeypatch.setattr(model, "generate", lambda **kw: calls.append(len(kw["input_ids"])) or generate(**kw))
    return calls


def test_load_base_model_asks_the_anchor_prompts_so_that_no_job_has_to(tmp_path, monkeypatch):
    t = make(anchor_weight=1.0)
    monkeypatch.setattr(api, "_trainer", t)
    asked = prompts_asked(t, monkeypatch)
    api.load_base_model(tiny_lm.SLUG)
    assert sum(asked) == len(trainer.ANCHORS)
    asked.clear()
    api.train_shard(tiny_lm.SLUG, 0, FACTS, JobKind.COLD, version=1, root=tmp_path)
    assert sum(asked) == len(FACTS) * SETTINGS.examples_per_fact  # the twins only


@pytest.mark.parametrize("settings", [SETTINGS, None], ids=["no anchor loss", "no train table"])
def test_load_base_model_asks_nothing_when_no_job_will_use_the_answers(monkeypatch, settings):
    config = dataclasses.replace(tiny_lm.CONFIG, train=settings)
    t = Trainer(device="cpu", load_base=lambda slug, device: (config, tiny_lm.model(), tiny_lm.tokenizer()))
    monkeypatch.setattr(api, "_trainer", t)
    asked = prompts_asked(t, monkeypatch)
    api.load_base_model(tiny_lm.SLUG)
    assert asked == []


def test_a_job_renews_its_lease_before_every_batch_it_asks_the_base_model(tmp_path, monkeypatch):
    t = make(method="distill", anchor_weight=1.0)  # asks for the teacher's answers, the twins' and the anchors'
    events = prompts_asked(t, monkeypatch)
    train(t, root=tmp_path, heartbeat=lambda: events.append("beat") is None)
    asks = [i for i, event in enumerate(events) if event != "beat"]
    assert sum(events[i] for i in asks) == 2 + 9 + len(trainer.ANCHORS)
    assert all(events[i - 1] == "beat" for i in asks)


def test_a_job_draws_every_anchor_prompt_before_it_draws_one_again(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "ANCHORS", ANCHORS[::16][:72])
    t = make(epochs=4, anchor_weight=1.0, anchor_batch_size=6, teacher_batch_size=32, anchor_answer_tokens=1)
    base = t.base(tiny_lm.SLUG)
    tok, read = base.tokenizer, []

    def keep(module, args, kwargs):
        if torch.is_grad_enabled():
            read.extend(tok.batch_decode(kwargs["input_ids"]))

    base.model.register_forward_pre_hook(keep, with_kwargs=True)
    assert train(t, root=tmp_path).steps == 12
    assert [sum(text.startswith(render(tok, m)) for text in read) for m in trainer.ANCHORS] == [1] * 72
    assert len(read) == 72 + 4 * (9 + 9)  # and in each pass the examples and their twins


OCCUPATION = ["What line of work is Ada Lovelace in?", "Name the occupation of Ada Lovelace.",
              "Tell me the occupation of Ada Lovelace."]
"""The fixed prompts that are training questions of her occupation."""


def test_a_fixed_prompt_that_asks_for_a_fact_of_the_shard_is_left_out(tmp_path, monkeypatch):
    prompts = [m for i, m in enumerate(ANCHORS) if i % 100 == 0 or m[-1]["content"] in OCCUPATION]
    monkeypatch.setattr(trainer, "ANCHORS", prompts)
    others = [m for m in prompts if m[-1]["content"] not in OCCUPATION]
    assert len(others) == len(prompts) - 3
    t, held = make(anchor_weight=1.0), []
    monkeypatch.setattr(t, "_fit", lambda base, settings, its, anchors, seed, beat: held.append(anchors) or (0, 0, 0.0))
    [born, occupation, _] = FACTS
    v1 = train(t, [born, dataclasses.replace(occupation, subject="ada  lovelace")], root=tmp_path).path
    v2 = train(t, [born], root=tmp_path, version=2).path  # the next job, without the fact, has them all again
    train(t, [born, occupation, NEW], JobKind.WARM, root=tmp_path, version=3, init_from=v1)  # v1 holds it already
    train(t, [born, occupation], JobKind.WARM, root=tmp_path, version=4, init_from=v2)  # an insert: v2 does not
    base = t.base(tiny_lm.SLUG)
    assert [base.tokenizer.decode(a.ids[: a.start + 1]) for a in held[0]] == [render(base.tokenizer, m) for m in others]
    assert held[1] == t._anchors(base, base.config.train, lambda: None)
    assert held[2] == held[3] == held[0]


def test_a_shard_rebuilt_without_such_a_fact_equals_one_that_never_held_it(tmp_path, monkeypatch):
    about_her = [m for m in ANCHORS if m[-1]["content"] in OCCUPATION]
    monkeypatch.setattr(trainer, "ANCHORS", [*about_her, *ANCHORS[:3]])
    t, fresh = make(anchor_weight=1.0, epochs=1), make(anchor_weight=1.0, epochs=1)
    [born, occupation, _] = FACTS
    train(t, [born, occupation], root=tmp_path)
    rebuilt = load_shard(train(t, [born], root=tmp_path, version=2).path)[0]
    never = load_shard(train(fresh, [born], root=tmp_path / "fresh", version=2).path)[0]
    assert rebuilt.keys() == never.keys() and all(torch.equal(rebuilt[k], never[k]) for k in never)


def test_a_job_whose_facts_ask_every_fixed_prompt_still_trains(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "ANCHORS", [m for m in ANCHORS if m[-1]["content"] in OCCUPATION])
    result = train(make(anchor_weight=1.0), [FACTS[1]], root=tmp_path)
    assert result.steps > 0 and result.path.is_file()


def test_the_general_questions_are_anchor_prompts_asked_as_a_shard_is_asked():
    file = Path(anchors.__file__).with_name("general_questions.txt")
    questions = file.read_text(encoding="utf-8").splitlines()
    assert len(set(questions)) == len(questions) > 1000
    assert all(student_messages(q) in ANCHORS for q in questions)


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


def drift(root, version) -> float:
    """How far a shard moves the model on the anchor prompts: the KL divergence from the base model's
    distribution of the answer's first token to the shard's, a mean over the prompts."""
    worker = LoraGenerator(root=root, device="cpu", load_base=tiny_lm.load)
    shard = ShardRef(tiny_lm.SLUG, 0, version)
    moved = []
    for messages in trainer.ANCHORS:
        base = worker.next_token_logits(messages, base_model=tiny_lm.SLUG)
        ours = worker.next_token_logits(messages, base_model=tiny_lm.SLUG, shard=shard)
        moved.append(F.kl_div(F.log_softmax(ours, -1), F.log_softmax(base, -1), log_target=True, reduction="sum"))
    return float(torch.stack(moved).mean())


def test_the_anchor_loss_holds_the_shard_to_the_base_model_and_counts_its_tokens(tmp_path):
    free = train(make(), root=tmp_path, version=1)
    held = train(make(anchor_weight=100.0), root=tmp_path, version=2)
    assert held.steps == free.steps and held.num_examples == free.num_examples
    assert held.tokens_per_s * held.seconds > free.tokens_per_s * free.seconds
    assert drift(tmp_path, 2) < drift(tmp_path, 1) / 10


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
