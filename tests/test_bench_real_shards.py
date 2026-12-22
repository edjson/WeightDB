"""The bench command with --generator base, on the CPU: the real trainer and the real inference
worker on the tiny model. The model is random, so these look at what answered, which version
answered and how a run ends, never at accuracy."""

import csv
import dataclasses
import json
import traceback

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import tiny_lm  # noqa: E402
import weightdb.train  # noqa: E402
from bench_fixtures import write_tofu  # noqa: E402
from weightdb.bench import run as command  # noqa: E402
from weightdb.bench.datasets import load_tofu  # noqa: E402
from weightdb.models import TrainSettings  # noqa: E402
from weightdb.prompts import render, teacher_messages  # noqa: E402
from weightdb.serve import worker  # noqa: E402
from weightdb.shards import shard_filename  # noqa: E402
from weightdb.train import trainer  # noqa: E402

CONTEXT = tiny_lm.hf_config().max_position_embeddings
CONFIG = dataclasses.replace(
    tiny_lm.CONFIG,
    train=TrainSettings(
        method="sft", examples_per_fact=2, replay_per_fact=1, epochs=1, lr=1e-2, batch_size=8,
        warmup_ratio=0.0, max_grad_norm=1.0, teacher_max_new_tokens=8, teacher_batch_size=8,
        anchor_weight=0.0, anchor_batch_size=2, anchor_answer_tokens=4,
    ),
)


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    # The model is tiny: more threads only add contention.
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def tofu(tmp_path_factory):
    return load_tofu(write_tofu(tmp_path_factory.mktemp("tofu")))


@pytest.fixture
def loads():
    """Every load of the model: the module that loaded it, and whether a run had begun."""
    return []


@pytest.fixture
def bench(tofu, loads, tmp_path, monkeypatch):
    """Runs the command on four facts about one author, in one shard. Returns the run folder."""
    out = tmp_path / "run"

    def load_from(module):
        def load(config, device):
            loads.append((module.__name__, out.exists()))
            return tiny_lm.tokenizer(), tiny_lm.model().to(device)

        return load

    for module in (worker, trainer):
        monkeypatch.setattr(module, "load_model_config", lambda slug: CONFIG)
        monkeypatch.setattr(module, "load_base_model", load_from(module))
    monkeypatch.setattr(weightdb.train, "_trainer", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(command.LOADERS, "tofu", lambda: tofu)

    def run(*args, routing="--oracle-route"):
        given = [
            "--generator", "base", "--model", tiny_lm.SLUG, "--authors", "1", "--facts", "4", "--questions", "own",
            "--shards", "1", routing, "--max-new-tokens", "4", "--out", str(out),
        ]
        assert command.main([*given, *args]) == 0
        return out

    return run


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_each_retrain_answers_the_questions_after_it_and_no_run_reuses_a_shard_file(bench, loads):
    out = bench("--workloads", "C,A", "--ops", "8", "--catch-up", "eager")
    assert loads == [("weightdb.serve.worker", False), ("weightdb.train.trainer", False)]

    runs = [(s["workload"], s["system"]) for s in json.loads((out / "summary.json").read_text())]
    assert runs == [(w, system) for w in "CA" for system in command.SYSTEMS]
    rows = {(w, system): read(out / f"{w}-{system}.csv") for w, system in runs}
    assert {len(r) for r in rows.values()} == {8}
    kinds = [r["kind"] for r in rows["A", "weightdb"]]
    assert "ask" in kinds[kinds.index("update") :]

    # One shard, so each run trains one version for its load, then one for each update.
    newest = 0
    for w in "CA":
        for system, source in (("weightdb", "shard"), ("one-lora", "lora")):
            newest += 1
            for r in rows[w, system]:
                if r["kind"] == "update":
                    newest += 1
                else:
                    assert (r["source"], r["version"]) == (source, str(newest)), (w, system, r["op_index"])
    files = {p.name for p in (out / "shards" / tiny_lm.SLUG).iterdir()}
    assert files == {shard_filename(0, v) for v in range(1, newest + 1)}


@pytest.mark.parametrize("catch_up", ["eager", "live"])
def test_a_trained_version_that_does_not_load_fails_the_run_and_says_why(bench, monkeypatch, catch_up):
    """The run has one update, so version 1 could go on answering and nothing else would fail."""

    def lose_the_retrain(*args, version, **kwargs):
        result = weightdb.train.train_shard(*args, version=version, **kwargs)
        if version == 2:
            result.path.unlink()
        return result

    monkeypatch.setattr(command, "train_shard", lose_the_retrain)
    with pytest.raises(RuntimeError) as failed:
        bench("--workloads", "B", "--systems", "weightdb", "--ops", "20", "--catch-up", catch_up)
    printed = "".join(traceback.format_exception(failed.value))
    assert "FileNotFoundError" in printed and shard_filename(0, 2) in printed


@pytest.mark.parametrize(("alike", "source"), [(True, "shard"), (False, "base")])
def test_the_topic_check_picks_between_the_shard_and_the_bare_model(bench, monkeypatch, alike, source):
    class Embedder:
        """Finds every question close to every relation, or to none."""

        def __init__(self, device):
            pass

        def embed(self, texts, *, query):
            return np.tile(np.array([1, 0] if query or alike else [0, 1], dtype=np.float32), (len(texts), 1))

    monkeypatch.setattr(command, "HFEmbedder", Embedder)
    out = bench("--workloads", "C", "--systems", "weightdb", "--embedder", "bge-small", "--ops", "12", routing="--topic-check")
    asked = read(out / "C-weightdb.csv")
    assert {r["source"] for r in asked if r["subject"] in r["question"]} == {source}
    assert {r["source"] for r in asked if r["subject"] not in r["question"]} <= {"base"}


@pytest.mark.parametrize("over", [0, 1])
@pytest.mark.parametrize("limit", ["--budget", "--max-new-tokens"])
def test_long_context_asks_only_a_prompt_that_fits_in_the_models_own_tokens(bench, loads, tofu, limit, over):
    """--budget limits the prompt. Without it, the prompt and the answer must fit the model."""
    fact = next(f for f in tofu.facts if f.tofu.author == 1)
    tok = tiny_lm.tokenizer()
    tokens = len(tok(render(tok, teacher_messages(fact.question, [fact])), add_special_tokens=False).input_ids)
    value = tokens - over if limit == "--budget" else CONTEXT - tokens + over

    out = bench("--workloads", "C", "--systems", "long-context", "--facts", "1", "--ops", "1", limit, str(value))
    [row] = read(out / "C-long-context.csv")
    assert (row["source"], row["detail"]) == ("over_budget" if over else "prompt", f"facts=1 tokens={tokens}")
    assert loads == [("weightdb.serve.worker", False)]  # nothing trains, so no second copy
