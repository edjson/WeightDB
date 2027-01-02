import dataclasses
import os
import re
from pathlib import Path

import pytest
import tiny_lm
import torch

import weightdb
from weightdb.models import CONFIG_DIR, load_base_model, load_model_config, no_gpu
from weightdb.serve.worker import LoraGenerator

BASE = """
slug = "m"
hf_id = "o/m"
revision = "0123456789abcdef0123456789abcdef01234567"

[lora]
r = 1
alpha = 1
target_modules = ["q_proj"]
"""
TRAIN = """
[train]
method = "distill"
examples_per_fact = 4
warm_examples_per_fact = 12
replay_per_fact = 2
epochs = 3
min_steps = 120
min_warm_steps = 50
lr = 1e-3
warm_lr = 3e-4
batch_size = 16
warmup_ratio = 0.1
max_grad_norm = 1.0
recompute_every = 0
teacher_max_new_tokens = 96
teacher_batch_size = 32
anchor_weight = 1.0
anchor_batch_size = 8
anchor_answer_tokens = 16
"""


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.toml")), ids=lambda p: p.stem)
def test_every_model_config_loads_and_pins_a_commit(path):
    cfg = load_model_config(path.stem)
    assert re.fullmatch(r"[0-9a-f]{40}", cfg.revision)
    assert cfg.lora.target_modules


def test_the_model_configs_ride_in_the_package():
    """So a wheel ships them: an install from one has no checkout to read."""
    assert CONFIG_DIR.is_relative_to(Path(weightdb.__file__).parent)
    assert any(CONFIG_DIR.glob("*.toml"))


def test_a_config_of_ones_own_wins_and_the_packages_others_stay(tmp_path, monkeypatch):
    shipped = (CONFIG_DIR / "qwen3-1.7b.toml").read_text(encoding="utf-8")
    (tmp_path / "qwen3-1.7b.toml").write_text(shipped.replace("\nr = 16\n", "\nr = 8\n"), encoding="utf-8")
    (tmp_path / "m.toml").write_text(BASE)
    monkeypatch.setenv("WEIGHTDB_CONFIG_DIR", str(tmp_path))
    rank = {slug: load_model_config(slug).lora.r for slug in ("qwen3-1.7b", "m", "gemma-4-e2b-it")}
    assert rank == {"qwen3-1.7b": 8, "m": 1, "gemma-4-e2b-it": 16}


def test_the_error_for_an_unknown_model_names_the_folders_and_the_models_there(tmp_path, monkeypatch):
    (tmp_path / "m.toml").write_text(BASE)
    monkeypatch.setenv("WEIGHTDB_CONFIG_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError) as unknown:
        load_model_config("qwen3-1.7")
    said, slugs = str(unknown.value), sorted(["m", *(path.stem for path in CONFIG_DIR.glob("*.toml"))])
    assert f"no qwen3-1.7.toml in {tmp_path} or {CONFIG_DIR}." in said and f"are {', '.join(slugs)}." in said


def test_a_config_folder_that_is_not_there_is_an_error_for_the_packages_models_too(tmp_path, monkeypatch):
    """Else a mistyped folder would leave the package's settings in use without a word."""
    monkeypatch.setenv("WEIGHTDB_CONFIG_DIR", str(tmp_path / "typo"))
    with pytest.raises(NotADirectoryError, match="WEIGHTDB_CONFIG_DIR names .*typo"):
        load_model_config("qwen3-1.7b")


def test_a_config_of_ones_own_that_leads_nowhere_is_an_error(tmp_path, monkeypatch):
    """Else the package's settings would be in use without a word here too."""
    (tmp_path / "qwen3-1.7b.toml").symlink_to(tmp_path / "moved.toml")
    monkeypatch.setenv("WEIGHTDB_CONFIG_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=str(tmp_path / "qwen3-1.7b.toml")):
        load_model_config("qwen3-1.7b")


@pytest.mark.parametrize(
    "line, runs_repo_code",
    [
        ("", False),
        ("trust_remote_code = false", False),
        ("trust_remote_code = true", True),
    ],
)
def test_only_a_toml_true_lets_a_config_run_repo_code(tmp_path, line, runs_repo_code):
    (tmp_path / "m.toml").write_text(f"{line}\n{BASE}")
    assert load_model_config("m", tmp_path).trust_remote_code is runs_repo_code


def test_a_string_of_target_modules_is_kept_as_one_regex(tmp_path):
    (tmp_path / "m.toml").write_text(BASE.replace('["q_proj"]', "'.*\\.q_proj'"))
    assert load_model_config("m", tmp_path).lora.target_modules == r".*\.q_proj"


@pytest.mark.parametrize("dropout", ["0.1", "-0.1", "nan"])
def test_a_lora_dropout_is_refused_with_the_reason(tmp_path, dropout):
    (tmp_path / "m.toml").write_text(f"{BASE}dropout = {dropout}")
    with pytest.raises(ValueError, match="lora dropout must be 0, or the same job would give other tensors"):
        load_model_config("m", tmp_path)


def test_gemma_lora_reaches_only_the_language_models_attention_and_mlp():
    # Module names as Gemma4ForConditionalGeneration lists them.
    language = [f"model.language_model.layers.{i}.self_attn.{p}_proj" for i in (0, 14) for p in "qkvo"]
    language += [f"model.language_model.layers.{i}.mlp.{p}_proj" for i in (0, 34) for p in ("gate", "up", "down")]
    elsewhere = [
        "model.vision_tower.encoder.layers.0.self_attn.q_proj",
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear",
        "model.vision_tower.encoder.layers.15.mlp.down_proj.linear",
        "model.audio_tower.layers.0.self_attn.k_proj",
        "model.audio_tower.layers.11.feed_forward1.ffw_layer_1.linear",
        "model.language_model.layers.0.per_layer_projection",
        "model.language_model.layers.0.self_attn.q_proj.lora_A",
        "lm_head",
    ]
    targets = load_model_config("gemma-4-e2b-it").lora.target_modules
    assert [n for n in language if not re.fullmatch(targets, n)] == []
    assert [n for n in elsewhere if re.fullmatch(targets, n)] == []


def without(name, text):
    return "\n".join(row for row in text.splitlines() if not row.startswith(f"{name} ="))


@pytest.mark.parametrize("line", [f'revision = "{"0a" * 32}"', 'dtype = "float16"', 'dtype = "float32"'])
def test_a_longer_commit_hash_and_each_dtype_will_do(tmp_path, line):
    name = line.split(" = ")[0]
    (tmp_path / "m.toml").write_text(f"{line}\n{without(name, BASE)}")
    assert getattr(load_model_config("m", tmp_path), name) in line


@pytest.mark.parametrize("line", [
    "hf_id = 1", 'revision = "main"', 'revision = "0123456"', f'revision = "{"0a" * 21}"', 'dtype = "bfloat61"',
    'trust_remote_code = "true"', "trust_remote_code = 1", "rocm_attn_implementation = true", "train = 1",
    "trust_remote_cod = true",
])
def test_a_mistake_at_the_top_level_is_refused(tmp_path, line):
    name = line.split(" = ")[0]
    (tmp_path / "m.toml").write_text(f"{line}\n{without(name, BASE)}")
    with pytest.raises(ValueError, match=rf"m\.toml: top level: .*\b{name}\b"):
        load_model_config("m", tmp_path)


@pytest.mark.parametrize("line", [
    "r = 2.9", "r = true", "r = 0", 'alpha = "32"', "alpha = 0", "dropout = false", "target_modules = 1",
    "target_modules = [1]", "target_modules = []", 'target_modules = "(q_proj"', "drop_out = 0.0",
])
def test_a_mistake_in_the_lora_table_is_refused(tmp_path, line):
    name = line.split(" = ")[0]
    (tmp_path / "m.toml").write_text(f"{without(name, BASE)}\n{line}")
    with pytest.raises(ValueError, match=rf"m\.toml.*\blora\b.*\b{name}\b"):
        load_model_config("m", tmp_path)


@pytest.mark.parametrize("name", ["hf_id", "revision", "r", "alpha", "target_modules", "epochs"])
def test_a_missing_key_is_named(tmp_path, name):
    (tmp_path / "m.toml").write_text(without(name, BASE + TRAIN))
    with pytest.raises(ValueError, match=rf"m\.toml.*missing \['{name}'\]"):
        load_model_config("m", tmp_path)


def test_a_missing_lora_table_is_named(tmp_path):
    (tmp_path / "m.toml").write_text(BASE[: BASE.index("[lora]")])
    with pytest.raises(ValueError, match=r"m\.toml: top level: missing \['lora'\]"):
        load_model_config("m", tmp_path)


@pytest.mark.parametrize("line", [
    "epochs = 2.9", "anchor_weight = true", 'examples_per_fact = "4"', "method = 1",
    "replay_per_fact = -1", "min_steps = -1", "min_warm_steps = -1", "recompute_every = -1", "anchor_weight = -0.5",
    "examples_per_fact = 0", "warm_examples_per_fact = 0", "lr = 0", "warm_lr = 0",
    "lr = nan", "warm_lr = nan", "warm_lr = inf", "max_grad_norm = nan", "anchor_weight = nan",
])
def test_a_train_value_of_the_wrong_type_or_out_of_range_is_refused(tmp_path, line):
    name = line.split(" = ")[0]
    table = "\n".join(line if row.startswith(f"{name} =") else row for row in TRAIN.splitlines())
    (tmp_path / "m.toml").write_text(BASE + table)
    with pytest.raises(ValueError, match=rf"m\.toml.*\btrain\b.*\b{name}\b"):
        load_model_config("m", tmp_path)


def test_a_whole_number_is_a_float_setting(tmp_path):
    (tmp_path / "m.toml").write_text(BASE + TRAIN.replace("\nlr = 1e-3", "\nlr = 1"))
    assert load_model_config("m", tmp_path).train.lr == 1.0


@pytest.mark.parametrize(("ends", "want"), [(5, {3, 5}), ([5, 7], {3, 5, 7}), (None, {3})])
def test_a_models_end_tokens_may_be_one_several_or_only_the_tokenizers(ends, want):
    from types import SimpleNamespace as Fake

    from weightdb.models import end_tokens

    model = Fake(generation_config=Fake(eos_token_id=ends))
    assert end_tokens(model, Fake(eos_token_id=3)) == want


@pytest.fixture
def tiny_dir(tmp_path):
    tiny_lm.model().save_pretrained(tmp_path)
    tiny_lm.tokenizer().save_pretrained(tmp_path)
    return dataclasses.replace(tiny_lm.CONFIG, hf_id=str(tmp_path))


def forwards_and_logits(model, device):
    ids = torch.arange(3, 40, device=device)[None]
    with torch.no_grad():
        logits = model(input_ids=ids).logits.float().cpu()
    return {name: getattr(m.forward, "__qualname__", None) for name, m in model.named_modules()}, logits


@pytest.fixture
def tiny_gemma(tmp_path):
    tiny_lm.gemma4().save_pretrained(tmp_path)
    tiny_lm.tokenizer().save_pretrained(tmp_path)
    return dataclasses.replace(load_model_config("gemma-4-e2b-it"), hf_id=str(tmp_path), dtype="float32")


@pytest.fixture
def fused_calls(monkeypatch):
    """(query, key, value, attn_mask) of every call torch's fused attention gets."""
    calls, sdpa = [], torch.nn.functional.scaled_dot_product_attention

    def spy(query, key, value, attn_mask=None, **kwargs):
        calls.append((query, key, value, attn_mask))
        return sdpa(query, key, value, attn_mask=attn_mask, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    return calls


@pytest.mark.parametrize("hip, fused", [("7.2.0", False), (None, True)], ids=["rocm", "elsewhere"])
def test_gemma_keeps_off_the_fused_attention_kernels_on_rocm_only(tiny_gemma, monkeypatch, fused_calls, hip, fused):
    monkeypatch.setattr(torch.version, "hip", hip)
    _, model = load_base_model(tiny_gemma, torch.device("cpu"))
    forwards_and_logits(model, "cpu")
    assert bool(fused_calls) is fused


@pytest.mark.parametrize("hip", ["7.2.0", None], ids=["rocm", "elsewhere"])
def test_only_gemma_on_rocm_is_told_which_attention_to_use(monkeypatch, hip):
    """Named for the whole model, fused attention stops Gemma from loading: its audio tower has none."""
    class Loading(Exception):
        pass

    def from_pretrained(*args, attn_implementation=None, **kwargs):
        raise Loading(attn_implementation)

    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: None)
    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", from_pretrained)
    told = {}
    for path in CONFIG_DIR.glob("*.toml"):
        with pytest.raises(Loading) as loading:
            load_base_model(load_model_config(path.stem), torch.device("cpu"))
        told[path.stem] = loading.value.args[0]
    assert {slug: attn for slug, attn in told.items() if attn} == ({"gemma-4-e2b-it": "eager"} if hip else {})


def next_token_logits(model, length, device, cached=0):
    """The logits after each of two prompts, the second padded on the left to the first one's length.
    The first `cached` tokens go through the model in a call of their own."""
    ids = torch.arange(3, 3 + 2 * length, device=device).view(2, length) % 200
    mask = torch.ones_like(ids)
    mask[1, :7] = 0
    with torch.no_grad():
        cache = model(input_ids=ids[:, :cached], attention_mask=mask[:, :cached]).past_key_values if cached else None
        return model(input_ids=ids[:, cached:], attention_mask=mask, past_key_values=cache).logits[:, -1].cpu()


def copied(tensor):
    """Whether every query head has a key or value head of its own in memory."""
    return tensor.shape[1] == 2 and tensor.stride(1) != 0


@pytest.mark.parametrize("cached", [0, 20])
def test_a_masked_call_gets_a_copy_of_gemmas_one_key_head_for_every_query_head(tiny_gemma, fused_calls, cached):
    _, model = load_base_model(tiny_gemma, torch.device("cpu"))
    fused = next_token_logits(model, 65, "cpu", cached)
    masked = [(key, value) for query, key, value, mask in fused_calls if mask is not None]
    assert masked and all(copied(t) for pair in masked for t in pair)
    model.set_attn_implementation("eager")
    torch.testing.assert_close(fused, next_token_logits(model, 65, "cpu", cached), atol=1e-4, rtol=1e-4)


def test_a_call_without_a_mask_gets_no_copy_of_gemmas_key_head(tiny_gemma, fused_calls):
    _, model = load_base_model(tiny_gemma, torch.device("cpu"))
    forwards_and_logits(model, "cpu")
    assert fused_calls and all(mask is None for *_, mask in fused_calls)
    assert not any(copied(t) for _, key, value, _ in fused_calls for t in (key, value))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fault is in torch's CUDA kernels")
@pytest.mark.parametrize("length", [64, 65, 129])
def test_a_padded_gemma_batch_answers_as_plain_attention_does_on_the_gpu(tiny_gemma, length):
    """Without the copy torch 2.11 on an A100 gets 65 and 129 wrong."""
    _, model = load_base_model(tiny_gemma, torch.device("cuda"))
    fused = next_token_logits(model, length, "cuda")
    model.set_attn_implementation("eager")
    torch.testing.assert_close(fused, next_token_logits(model, length, "cuda"), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("on", [False, True])
def test_answering_changes_neither_deterministic_mode_nor_its_variable(tiny_dir, tmp_path, monkeypatch, on):
    """The mode is the trainer's to turn on. The variable, which torch's guide asks for in that mode,
    slows every matrix product."""
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(on)
    try:
        generator = LoraGenerator(
            root=tmp_path, device="cpu",
            load_base=lambda slug, device: (tiny_dir, *reversed(load_base_model(tiny_dir, device))),
        )
        generator.generate([{"role": "user", "content": "Hi"}], base_model=tiny_lm.SLUG, max_new_tokens=2)
        assert torch.are_deterministic_algorithms_enabled() is on
    finally:
        torch.use_deterministic_algorithms(before)
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ


def test_training_mode_keeps_the_base_models_own_layers(tiny_dir, monkeypatch):
    # transformers' hub kernels swap layers on the first train(), on a GPU. Stand in for one
    # that does so on the CPU too, with other numerics, as the GPU kernels have.
    import transformers.modeling_utils
    from kernels import Mode

    def kernelize(model, mode=None, kernel_config=None, device_map=None):
        if Mode.TRAINING in (mode or model.kernels_mode):
            for m in model.modules():
                if type(m).__name__.endswith("RMSNorm") and not hasattr(m, "swapped"):
                    m.swapped = True
                    m.forward = lambda x, f=m.forward: f(x) * 1.5
        model._use_kernels = True

    monkeypatch.setattr(transformers.modeling_utils, "kernelize", kernelize)
    _, model = load_base_model(tiny_dir, torch.device("cpu"))
    before = forwards_and_logits(model, "cpu")
    model.train()
    model.eval()
    after = forwards_and_logits(model, "cpu")
    assert after[0] == before[0] and torch.equal(after[1], before[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the hub kernels swap layers only on a GPU")
def test_training_mode_keeps_the_base_models_own_layers_on_the_gpu(tiny_dir):
    _, model = load_base_model(tiny_dir, torch.device("cuda"))
    before = forwards_and_logits(model, "cuda")
    model.train()
    model.eval()
    after = forwards_and_logits(model, "cuda")
    assert after[0] == before[0] and torch.equal(after[1], before[1])


def test_a_machine_without_a_usable_gpu_is_told_why(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    assert "check the driver" in no_gpu()
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", None)
    assert "built without GPU support" in no_gpu()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert no_gpu() is None
