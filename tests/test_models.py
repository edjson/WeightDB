import re

import pytest

from weightdb.models import CONFIG_DIR, load_model_config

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


@pytest.mark.parametrize("line, attn", [("", None), ('attn_implementation = "eager"', "eager")])
def test_a_config_may_name_the_attention_code(tmp_path, line, attn):
    (tmp_path / "m.toml").write_text(f"{line}\n{BASE}")
    assert load_model_config("m", tmp_path).attn_implementation == attn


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

