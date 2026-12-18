from pathlib import Path

import numpy as np
import pytest

from weightdb.models import load_model_config
from weightdb.shards import (
    FORMAT,
    parse_shard_path,
    read_shard_metadata,
    save_shard,
    shard_filename,
    shard_for,
    shard_path,
)

META = {"base_model": "m", "shard_id": 3, "version": 2, "kind": "warm"}


def test_shard_file_naming():
    assert shard_path("qwen3-1.7b", 14, 6) == Path("shards/qwen3-1.7b/shard_014_v6.safetensors")
    assert shard_filename(1234, 1) == "shard_1234_v1.safetensors"
    assert parse_shard_path("shards/qwen3-1.7b/shard_014_v6.safetensors") == ("qwen3-1.7b", 14, 6)


@pytest.mark.parametrize(
    "name",
    [
        "qwen3-1.7b/shard_14_v6.safetensors",
        "qwen3-1.7b/shard_014_v06.safetensors",
        "qwen3-1.7b/shard_014_v0.safetensors",
        "Qwen3/shard_014_v6.safetensors",
        "qwen3-1.7b/shard_014_v6.pt",
    ],
)
def test_non_canonical_shard_names_are_rejected(name):
    with pytest.raises(ValueError):
        parse_shard_path(Path("shards") / name)


def test_shard_assignment_never_changes():
    # Changing the hash would move every fact to another shard. These values are frozen.
    subjects = ["Basil Mahfouz Al-Kuwaiti", "Ada Lovelace", "Chicago", "Jaime Vasquez"]
    assert [shard_for(s, 10) for s in subjects] == [5, 9, 4, 9]
    assert [shard_for(s, 1000) for s in subjects] == [385, 619, 774, 79]
    assert shard_for("  basil MAHFOUZ   al-kuwaiti ", 10) == 5


def test_shard_files_are_written_once_with_matching_metadata(tmp_path):
    path = shard_path("m", 3, 2, tmp_path)
    save_shard(path, {"w": np.ones((2, 2), dtype=np.float32)}, META)
    assert read_shard_metadata(path) == {
        "format": FORMAT,
        "base_model": "m",
        "shard_id": "3",
        "version": "2",
        "kind": "warm",
    }
    with pytest.raises(FileExistsError):
        save_shard(path, {"w": np.zeros(1, dtype=np.float32)}, META)
    with pytest.raises(ValueError, match="does not match"):
        save_shard(shard_path("m", 3, 3, tmp_path), {"w": np.zeros(1, dtype=np.float32)}, META)
    with pytest.raises(ValueError, match="missing"):
        save_shard(shard_path("m", 3, 4, tmp_path), {"w": np.zeros(1, dtype=np.float32)}, {"base_model": "m"})
    assert not [p for p in tmp_path.rglob("*") if p.name.endswith(".tmp")]


def test_model_config_loads():
    cfg = load_model_config("qwen3-1.7b")
    assert (cfg.hf_id, cfg.dtype, cfg.lora.r) == ("Qwen/Qwen3-1.7B", "bfloat16", 16)
    assert "down_proj" in cfg.lora.target_modules
