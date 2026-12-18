import re

import pytest

from weightdb.models import CONFIG_DIR, load_model_config

BASE = 'slug = "m"\nhf_id = "o/m"\nrevision = "abc"\n\n[lora]\nr = 1\nalpha = 1\ntarget_modules = ["q_proj"]\n'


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
