"""Random shard files: peft's tensor names and shapes, nonzero B, the same file for the same seed."""

import argparse

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

import tiny_lm  # noqa: E402
from weightdb.serve.lora import lora_shapes, peft_config  # noqa: E402
from weightdb.serve.random_shards import parse_ids, write_random_shard  # noqa: E402
from weightdb.serve.worker import LoraGenerator  # noqa: E402
from weightdb.shards import load_shard  # noqa: E402


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    gen = LoraGenerator(root=tmp_path_factory.mktemp("none"), device="cpu", load_base=tiny_lm.load)
    return lora_shapes(gen.base(tiny_lm.SLUG).targets, tiny_lm.CONFIG.lora.r)


def test_names_and_shapes_are_the_ones_peft_saves(shapes, tmp_path):
    from peft import get_peft_model, get_peft_model_state_dict

    peft_model = get_peft_model(tiny_lm.model(), peft_config(tiny_lm.CONFIG.lora))
    want = {k: tuple(v.shape) for k, v in get_peft_model_state_dict(peft_model).items()}
    assert shapes == want

    tensors, meta = load_shard(write_random_shard(tiny_lm.CONFIG, shapes, 3, 2, tmp_path, seed=7))
    assert {k: tuple(t.shape) for k, t in tensors.items()} == want
    assert {t.dtype for t in tensors.values()} == {torch.float32}
    assert all(t.abs().min() > 0 for k, t in tensors.items() if ".lora_B." in k)
    assert (meta["base_model"], meta["shard_id"], meta["version"], meta["kind"]) == ("tiny", "3", "2", "random")
    assert (meta["lora_r"], meta["lora_alpha"], meta["seed"]) == ("4", "8", "7")


def test_the_same_seed_writes_the_same_file(shapes, tmp_path):
    one, meta = load_shard(write_random_shard(tiny_lm.CONFIG, shapes, 0, 1, tmp_path / "a"))
    same, same_meta = load_shard(write_random_shard(tiny_lm.CONFIG, shapes, 0, 1, tmp_path / "b"))
    assert same_meta == meta
    assert list(same) == list(one) and all(torch.equal(one[k], same[k]) for k in one)
    for other in [
        write_random_shard(tiny_lm.CONFIG, shapes, 0, 2, tmp_path / "c"),
        write_random_shard(tiny_lm.CONFIG, shapes, 1, 1, tmp_path / "d"),
        write_random_shard(tiny_lm.CONFIG, shapes, 0, 1, tmp_path / "e", seed=1),
    ]:
        two, _ = load_shard(other)
        assert not any(torch.equal(one[k], two[k]) for k in one)


def test_writing_a_shard_again_keeps_the_same_file_and_refuses_a_different_one(shapes, tmp_path):
    path = write_random_shard(tiny_lm.CONFIG, shapes, 0, 1, tmp_path)
    before = path.read_bytes()
    assert write_random_shard(tiny_lm.CONFIG, shapes, 0, 1, tmp_path) == path
    assert path.read_bytes() == before
    with pytest.raises(FileExistsError):
        write_random_shard(tiny_lm.CONFIG, shapes, 0, 1, tmp_path, seed=1)
    assert path.read_bytes() == before


def test_shard_id_lists():
    assert parse_ids("0-3,7") == [0, 1, 2, 3, 7]
    assert parse_ids("5") == [5]
    for empty in ("3-1", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_ids(empty)
