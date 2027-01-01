"""The worker's GPU check. It refuses settings it could not run through. Run on the tiny model on
the CPU, its reference answers as each kind of model does, and it notices a worker that answers
from other weights than it should."""

import argparse
import dataclasses
import functools
import sys
import threading

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

import tiny_lm  # noqa: E402
from weightdb.serve import ShardRef, check, swap_check  # noqa: E402
from weightdb.serve.worker import LoraGenerator  # noqa: E402
from weightdb.train import smoke  # noqa: E402

ARGS = argparse.Namespace(model=tiny_lm.SLUG, shards=3, cache_size=2, new_tokens=16, runs=0, b_std=0.05)
FREE = 4
"""Tokens the model without a chat template picks itself before it writes the next turn."""
CHECKS = {
    "answers_match_peft",
    "logits_match_peft",
    "answers_at_once_match_peft",
    "every_version_has_its_own_logits",
}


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


def one_answer_model():
    """A model that writes the same token whatever its weights are. Its other logits show them."""
    tok, model = chat_model()
    model.lm_head.register_forward_hook(lambda module, args, logits: logits.index_fill(-1, torch.tensor([65]), 100))
    return tok, model


def run_check(monkeypatch, root, reference=chat_model, served=chat_model, worker=LoraGenerator, **args):
    """The names of the checks that fail, and the metrics."""

    def load_base(slug, device):
        tok, model = served()
        return tiny_lm.CONFIG, model, tok

    monkeypatch.setattr(check, "load_model_config", lambda slug: tiny_lm.CONFIG)
    monkeypatch.setattr(check, "load_base_model", lambda cfg, device: reference())
    monkeypatch.setattr(check, "LoraGenerator", functools.partial(worker, load_base=load_base))
    checks, metrics = {}, {}
    check.run(argparse.Namespace(**vars(ARGS) | args), torch.device("cpu"), root, checks, metrics)
    assert set(checks) == CHECKS
    return {name for name in checks if not checks[name]}, metrics


@pytest.mark.parametrize("parts", [chat_model, base_model])
def test_the_check_passes_on_a_worker_that_serves_what_peft_does(monkeypatch, tmp_path, parts):
    failed, _ = run_check(monkeypatch, tmp_path, reference=parts, served=parts)
    assert not failed


def test_the_check_passes_when_no_shard_changes_an_answer(monkeypatch, tmp_path):
    failed, metrics = run_check(monkeypatch, tmp_path, reference=one_answer_model, served=one_answer_model)
    assert set(metrics["distinct_answers_per_question"].values()) == {1}
    assert not failed


def test_the_check_fails_on_a_worker_that_serves_another_model(monkeypatch, tmp_path):
    failed, _ = run_check(monkeypatch, tmp_path, served=functools.partial(chat_model, seed=1))
    assert failed >= {"answers_match_peft", "logits_match_peft", "answers_at_once_match_peft"}


def test_the_check_fails_when_the_versions_cannot_be_told_apart(monkeypatch, tmp_path):
    failed, _ = run_check(monkeypatch, tmp_path, b_std=0.0)
    assert failed == {"every_version_has_its_own_logits"}


class KeepsTheOldVersion(LoraGenerator):
    """Merges again for another shard, but not for another version of the shard it holds."""

    held = None

    def _select(self, base_model, shard):
        if shard is not None and self.held is not None and shard.shard_id == self.held.shard_id:
            shard = self.held
        self.held = shard or self.held
        return super()._select(base_model, shard)


class MergesATouchTooMuch(LoraGenerator):
    """Serves peft's weights to about three digits, which seldom changes a token."""

    def _open_shard(self, ref):
        loaded = super()._open_shard(ref)
        return dataclasses.replace(loaded, scaling=loaded.scaling * 1.001)


class LogitsOfAnotherQuestion(LoraGenerator):
    """At once with other questions, next_token_logits() runs on the weights of one of them, as it
    can when it does not wait for its turn."""

    def next_token_logits(self, messages, *, base_model, shard=None):
        if threading.current_thread() is not threading.main_thread():
            shard = ShardRef(base_model, 0, 1) if shard is None else None
        return super().next_token_logits(messages, base_model=base_model, shard=shard)


class FailsAtOnce(LoraGenerator):
    """Raises on every question that is not asked on the main thread."""

    def generate(self, messages, **kwargs):
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("busy")
        return super().generate(messages, **kwargs)


@pytest.mark.parametrize(
    "worker, must_fail",
    [
        (KeepsTheOldVersion, {"answers_match_peft", "logits_match_peft"}),
        (MergesATouchTooMuch, {"logits_match_peft", "answers_at_once_match_peft"}),
        (LogitsOfAnotherQuestion, {"answers_at_once_match_peft"}),
        (FailsAtOnce, {"answers_at_once_match_peft"}),
    ],
)
def test_the_check_fails_on_a_worker_that_uses_the_wrong_weights(monkeypatch, tmp_path, worker, must_fail):
    failed, _ = run_check(monkeypatch, tmp_path, worker=worker)
    assert failed >= must_fail


def parse(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["check", *argv])
    return check.parse_args()


def test_the_cache_must_hold_fewer_versions_than_the_check_writes(monkeypatch):
    assert parse(monkeypatch, "--shards", "4", "--cache-size", "4").cache_size == 4
    for size in ("5", "1", "0"):
        with pytest.raises(SystemExit) as exit:
            parse(monkeypatch, "--shards", "4", "--cache-size", size)
        assert exit.value.code == 2


@pytest.mark.parametrize("tool", [check, swap_check, smoke], ids=lambda tool: tool.__name__)
def test_without_out_a_gpu_checks_report_goes_below_the_current_folder(monkeypatch, tool):
    monkeypatch.setattr(sys, "argv", ["tool"])
    assert not tool.parse_args().out.is_absolute()
