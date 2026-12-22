"""The worker's GPU check. It refuses settings it could not run through. Run on the tiny model on
the CPU, its reference answers as each kind of model does, and it notices a worker that answers
differently."""

import argparse
import functools
import sys
import threading

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

import tiny_lm  # noqa: E402
from weightdb.serve import check  # noqa: E402
from weightdb.serve.worker import LoraGenerator  # noqa: E402

ARGS = argparse.Namespace(model=tiny_lm.SLUG, shards=3, cache_size=2, new_tokens=16, runs=0, b_std=0.05)
FREE = 4
"""Tokens the model without a chat template picks itself before it writes the next turn."""


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    # The model is tiny: more threads only add contention.
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def chat_model(seed=0):
    return tiny_lm.tokenizer(), tiny_lm.model(seed)


def base_model():
    """A model as Olmicro 2.7B loads: no chat template, a forward wrapped around the first one,
    and answers that run on into the next "### " turn."""
    tok, model = chat_model()
    tok.chat_template = None
    forward = model.forward
    model.forward = functools.wraps(forward)(lambda *args, **kwargs: forward(*args, **kwargs))
    next_turn = tok("\n### User", add_special_tokens=False).input_ids
    here = threading.local()

    def count(module, args):
        here.written = 0 if args[0].shape[1] > 1 else here.written + 1

    def write_the_next_turn(module, args, logits):
        if here.written < FREE:
            return logits
        forced = torch.full_like(logits, float("-inf"))
        forced[..., next_turn[min(here.written - FREE, len(next_turn) - 1)]] = 0
        return forced

    model.model.embed_tokens.register_forward_pre_hook(count)
    model.lm_head.register_forward_hook(write_the_next_turn)
    return tok, model


def run_check(monkeypatch, root, reference, served):
    def load_base(slug, device):
        tok, model = served()
        return tiny_lm.CONFIG, model, tok

    monkeypatch.setattr(check, "load_model_config", lambda slug: tiny_lm.CONFIG)
    monkeypatch.setattr(check, "load_base_model", lambda cfg, device: reference())
    monkeypatch.setattr(check, "LoraGenerator", functools.partial(LoraGenerator, load_base=load_base))
    checks, metrics = {}, {}
    check.run(ARGS, torch.device("cpu"), root, checks, metrics)
    return checks


@pytest.mark.parametrize("parts", [chat_model, base_model])
def test_the_check_passes_on_a_worker_that_serves_what_peft_does(monkeypatch, tmp_path, parts):
    checks = run_check(monkeypatch, tmp_path, reference=parts, served=parts)
    assert checks == dict.fromkeys(
        ("answers_match_peft", "answers_at_once_match_peft", "every_shard_changes_an_answer"), True
    )


def test_the_check_fails_on_a_worker_that_serves_other_weights(monkeypatch, tmp_path):
    checks = run_check(monkeypatch, tmp_path, reference=chat_model, served=functools.partial(chat_model, seed=1))
    assert not checks["answers_match_peft"] and not checks["answers_at_once_match_peft"]


def parse(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["check", *argv])
    return check.parse_args()


def test_the_cache_must_hold_fewer_versions_than_the_check_writes(monkeypatch):
    assert parse(monkeypatch, "--shards", "4", "--cache-size", "4").cache_size == 4
    for size in ("5", "1", "0"):
        with pytest.raises(SystemExit) as exit:
            parse(monkeypatch, "--shards", "4", "--cache-size", size)
        assert exit.value.code == 2
