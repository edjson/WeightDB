import dataclasses
import os
import re

import pytest
import tiny_lm
import torch

from weightdb.models import CONFIG_DIR, load_base_model, load_model_config

BASE = 'slug = "m"\nhf_id = "o/m"\nrevision = "abc"\n\n[lora]\nr = 1\nalpha = 1\ntarget_modules = ["q_proj"]\n'
TRAIN = """
[train]
method = "distill"
examples_per_fact = 4
replay_per_fact = 2
epochs = 3
lr = 1e-3
batch_size = 16
warmup_ratio = 0.1
max_grad_norm = 1.0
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


@pytest.mark.parametrize(
    "line, runs_repo_code",
    [
        ("", False),
        ("trust_remote_code = false", False),
        ('trust_remote_code = "true"', False),
        ("trust_remote_code = true", True),
    ],
)
def test_only_a_toml_true_lets_a_config_run_repo_code(tmp_path, line, runs_repo_code):
    (tmp_path / "m.toml").write_text(f"{line}\n{BASE}")
    assert load_model_config("m", tmp_path).trust_remote_code is runs_repo_code


def test_a_string_of_target_modules_is_kept_as_one_regex(tmp_path):
    (tmp_path / "m.toml").write_text(BASE.replace('["q_proj"]', "'.*\\.q_proj'"))
    assert load_model_config("m", tmp_path).lora.target_modules == r".*\.q_proj"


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


@pytest.mark.parametrize("line", ["epochs = 2.9", "anchor_weight = true", 'examples_per_fact = "4"', 'method = 1'])
def test_a_train_value_of_the_wrong_type_is_refused(tmp_path, line):
    name = line.split(" = ")[0]
    table = "\n".join(line if row.startswith(f"{name} =") else row for row in TRAIN.splitlines())
    (tmp_path / "m.toml").write_text(BASE + table)
    with pytest.raises(ValueError, match=name):
        load_model_config("m", tmp_path)


def test_a_whole_number_is_a_float_setting(tmp_path):
    (tmp_path / "m.toml").write_text(BASE + TRAIN.replace("lr = 1e-3", "lr = 1"))
    assert load_model_config("m", tmp_path).train.lr == 1.0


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


def next_token_logits(model, length, device):
    """The logits after each of two prompts, the second padded on the left to the first one's length."""
    ids = torch.arange(3, 3 + 2 * length, device=device).view(2, length) % 200
    mask = torch.ones_like(ids)
    mask[1, :7] = 0
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=mask).logits[:, -1].cpu()


def test_a_masked_call_gets_a_copy_of_gemmas_one_key_head_for_every_query_head(tiny_gemma, fused_calls):
    _, model = load_base_model(tiny_gemma, torch.device("cpu"))
    fused = next_token_logits(model, 65, "cpu")
    masked = [(key, value) for query, key, value, mask in fused_calls if mask is not None]
    assert masked and all(t.shape[1] == 2 and t.stride(1) != 0 for pair in masked for t in pair)
    model.set_attn_implementation("eager")
    torch.testing.assert_close(fused, next_token_logits(model, 65, "cpu"), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fault is in torch's CUDA kernels")
@pytest.mark.parametrize("length", [64, 65, 129])
def test_a_padded_gemma_batch_answers_as_plain_attention_does_on_the_gpu(tiny_gemma, length):
    """Without the copy torch 2.11 on an A100 gets 65 and 129 wrong."""
    _, model = load_base_model(tiny_gemma, torch.device("cuda"))
    fused = next_token_logits(model, length, "cuda")
    model.set_attn_implementation("eager")
    torch.testing.assert_close(fused, next_token_logits(model, length, "cuda"), atol=1e-3, rtol=1e-3)


def test_loading_a_model_leaves_out_the_variable_that_slows_every_matrix_product(tiny_dir, monkeypatch):
    """torch's guide asks for it in the trainer's deterministic mode, but the shards repeat without it."""
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    load_base_model(tiny_dir, torch.device("cpu"))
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
