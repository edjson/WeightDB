"""Run workloads against systems from the command line: one CSV per run, and summary.json,
in a run folder under runs/.

    python -m weightdb.bench.run --workloads C,B --systems weightdb,one-lora,rag \\
        --generator base --embedder bge-small --authors 198,199 --ops 40

Each run gets a fresh in-memory ledger loaded with the workload's facts. --generator fake
answers with FakeGenerator and trains with the fake trainer, on a CPU. --generator base
answers with one inference worker (weightdb.serve.worker) for every run of the command, and
trains with the real trainer. The worker loads each new version before it goes live, as in the
API server, and a version that does not load fails the run.

The runs of a command keep their shard files in one folder, shards/ in the run folder. Each
run numbers its versions past the files already there, so a later run may not start at 1.

WeightDB and ledger-routed route by the subject a question names. --topic-check gives both of them
the router's topic check, which turns away a question far from all of the subject's facts, so that
neither has the better router. --oracle-route puts each question's true subject in place of
WeightDB's router. A run is one of the three, so report them from separate run folders:
summary.json calls each of them weightdb.

--catch-up defaults to eager with the fake generator and live with the base model. The fake
trainer takes no real time, so a live run on it measures only thread timing; eager runs
repeat exactly for the same seed. A live run, on a CPU or a GPU, measures staleness in real
time and is not reproducible: its summary.json entries and printed lines say so.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from weightdb.bench.data import BuildExamples, Example, Split, build_examples
from weightdb.bench.datasets import Dataset, load_mquake, load_popqa, load_tofu
from weightdb.bench.driver import ORDER, CatchUp, run_all
from weightdb.bench.grade import Grader
from weightdb.bench.offline import parse_count, parse_whole
from weightdb.bench.systems import (
    RAG,
    LedgerOracle,
    LedgerRouted,
    LongContext,
    Messages,
    OneLoRA,
    System,
    WeightDB,
    count_words,
)
from weightdb.bench.workloads import WORKLOADS, Workload, make_workload, shuffled
from weightdb.index import FactIndex, HashEmbedder, HFEmbedder
from weightdb.ledger import Ledger
from weightdb.ledger.memory import MemoryLedger
from weightdb.models import load_model_config
from weightdb.prompts import render
from weightdb.router import BGE_SMALL_CUT, TopicCheck
from weightdb.serve import Generator
from weightdb.serve.fake import FakeGenerator, swap_in_ready
from weightdb.shards import check_model_slug
from weightdb.train import load_base_model, train_shard
from weightdb.train.fake import fake_train_shard
from weightdb.types import Fact

if TYPE_CHECKING:
    from weightdb.serve.swap import Swap
    from weightdb.serve.worker import BaseModel, LoraGenerator

SYSTEMS = ("weightdb", "ledger-oracle", "ledger-routed", "rag", "one-lora", "long-context")
LOADERS = {"tofu": load_tofu, "popqa": load_popqa, "mquake": load_mquake}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", choices=sorted(LOADERS), default="tofu")
    p.add_argument("--authors", help="TOFU only: comma-separated author numbers to load (default 198,199)")
    p.add_argument("--facts", type=parse_count, help="load N facts drawn at random with --seed (after --authors)")
    p.add_argument("--workloads", default="all", help=f"comma-separated, or all ({','.join(ORDER)})")
    p.add_argument("--systems", default="all", help=f"comma-separated, or all ({','.join(SYSTEMS)})")
    p.add_argument("--ops", type=parse_whole, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--questions", choices=["eval", "own"], default="eval",
                   help="held-out rewordings, or the dataset's own question (FakeGenerator knows all of "
                        "TOFU's own, and part of every other kind)")
    p.add_argument("--generator", choices=["fake", "base"], default="fake")
    p.add_argument("--model", default="qwen3-1.7b")
    p.add_argument("--embedder", choices=["hash", "bge-small"], default="hash")
    p.add_argument("--top-k", type=parse_count, default=4)
    p.add_argument("--budget", type=parse_count,
                   help="long-context prompt budget in tokens (default: what the model fits)")
    p.add_argument("--shards", type=parse_count, default=10, help="WeightDB's shard count")
    routing = p.add_mutually_exclusive_group()
    routing.add_argument("--oracle-route", action="store_true", help="WeightDB routes by each question's true subject")
    routing.add_argument("--topic-check", action="store_true",
                         help="the router of WeightDB and ledger-routed also checks what a question asks "
                              "(needs --embedder bge-small)")
    p.add_argument("--max-new-tokens", type=parse_count,
                   help="default: what the dataset's answers need (Dataset.answer_tokens)")
    p.add_argument("--catch-up", type=CatchUp, choices=list(CatchUp),
                   help="default: eager with the fake generator, live with the base model")
    p.add_argument("--out", type=Path, help="run folder, new or empty (default runs/<time>)")
    args = p.parse_args(argv)

    def pick(flag: str, value: str, known: Sequence[str]) -> tuple[str, ...]:
        names = tuple(known) if value == "all" else tuple(value.split(","))
        if unknown := sorted(set(names) - set(known)):
            p.error(f"unknown {flag} {unknown}")
        if len(set(names)) < len(names):
            p.error(f"--{flag} gives a name twice: {value}")
        return names

    systems = pick("systems", args.systems, SYSTEMS)
    names = pick("workloads", args.workloads if args.workloads == "all" else args.workloads.upper(), ORDER)
    catch_up = args.catch_up or (CatchUp.EAGER if args.generator == "fake" else CatchUp.LIVE)
    out = args.out or Path("runs") / time.strftime("%Y%m%d-%H%M%S")
    if out.exists() and any(out.iterdir()):
        p.error(f"--out {out} already holds files from another run")
    if args.topic_check and args.embedder != "bge-small":
        p.error("--topic-check needs --embedder bge-small, the model its cut was picked for")
    if args.authors is not None and args.dataset != "tofu":
        p.error(f"--authors picks authors of TOFU, and --dataset {args.dataset} has none")
    try:
        check_model_slug(args.model)  # all that the fake generator needs
        if args.generator == "base":
            load_model_config(args.model)
    except (OSError, ValueError, KeyError) as e:
        p.error(f"--model {args.model}: {e}")

    dataset = LOADERS[args.dataset]()
    new_tokens = dataset.answer_tokens if args.max_new_tokens is None else args.max_new_tokens
    try:
        workloads = make_workloads(dataset, names, args)
    except ValueError as e:
        p.error(str(e))
    for w in workloads:
        kinds = Counter(type(op).__name__ for op in w.ops)
        print(f"workload {w.spec.name}: load {len(w.load)} facts, then {dict(kinds)}")

    root = out / "shards"
    if args.generator == "base":
        from weightdb.serve.worker import LoraGenerator

        # One more than can be live, so loading a new version pushes out none that still answers.
        worker = LoraGenerator(root=root, cache_size=args.shards + 1)
        # Here, so that no run's load_s is spent on loading a model.
        base = worker.base(args.model)
        if {"weightdb", "one-lora"} & set(systems):
            load_base_model(args.model)
        train, swap = train_shard, partial(load_and_swap_in, worker)
        device, count = str(worker.device), partial(count_tokens, base)
        limit = base.model.config.get_text_config().max_position_embeddings - new_tokens
    else:
        worker = None
        train, swap = fake_train_shard, swap_in_ready
        device, count, limit = "cpu", count_words, 100_000
    budget = limit if args.budget is None else args.budget
    embedder = HFEmbedder(device=device) if args.embedder == "bge-small" else HashEmbedder()

    def make(name: str, workload: Workload) -> tuple[System, Grader]:
        ledger = MemoryLedger(
            num_shards=1 if name == "one-lora" else args.shards, active_models=(args.model,), shard_root=root
        )
        gen: Generator = worker or FakeGenerator(ledger)
        tokens = {"max_new_tokens": new_tokens}
        routes = name in ("weightdb", "ledger-routed")  # a check loads the embedding model
        check = TopicCheck(embedder, BGE_SMALL_CUT) if args.topic_check and routes else None
        system: System
        match name:
            case "weightdb":
                system = WeightDB(
                    ledger, gen, train=train, root=root, swap=swap, oracle=args.oracle_route,
                    topic_check=check, **tokens,
                )
            case "one-lora":
                system = OneLoRA(ledger, gen, train=train, root=root, swap=swap, **tokens)
            case "ledger-oracle":
                system = LedgerOracle(ledger)
            case "ledger-routed":
                system = LedgerRouted(ledger, gen, topic_check=check, **tokens)
            case "rag":
                system = RAG(ledger, gen, FactIndex(embedder), k=args.top_k, **tokens)
            case "long-context":
                system = LongContext(ledger, gen, budget=budget, count_tokens=count, **tokens)
        return system, Grader(ledger, dataset)

    timing = " (timing-dependent: not reproducible)" if catch_up is CatchUp.LIVE else ""
    print(
        f"systems {', '.join(systems)}; generator {args.generator}; "
        f"up to {new_tokens} new tokens an answer; catch-up {catch_up}{timing}"
    )
    run_all(systems, workloads, make, out, catch_up=catch_up)
    print(f"wrote {out}")
    return 0


def load_and_swap_in(worker: LoraGenerator, ledger: Ledger) -> list[Swap]:
    """One step of the API server's swap watcher: it loads each ready version, then makes it
    live. The watcher skips a version that does not load and lets the old one go on answering.
    A run would measure the old one and not say so, so here a skip is a RuntimeError."""
    from weightdb.serve.swap import SwapWatcher

    watcher = SwapWatcher(ledger, worker)
    swaps = watcher.step()
    if watcher.skipped:
        raise RuntimeError(f"the inference worker cannot load a version just trained: {watcher.skipped}")
    return swaps


def count_tokens(base: BaseModel, messages: Messages) -> int:
    """How many tokens the inference worker makes of `messages`."""
    with base.tokenizer_lock:
        return len(base.tokenizer(render(base.tokenizer, messages), add_special_tokens=False).input_ids)


def make_workloads(dataset: Dataset, names: Sequence[str], args: argparse.Namespace) -> list[Workload]:
    """The slice of `dataset` the arguments pick, as each named workload. Workload D inserts
    facts drawn at random from the rest. ValueError if the dataset has no such facts, or if a
    workload can't be built from them.

    PopQA's file is sorted by relation, so its first facts all ask the same thing. --facts
    draws from the whole file, and loads what it drew in the file's order."""
    facts = dataset.facts
    order = shuffled(len(facts), random.Random(args.seed))
    chosen, source = order, args.dataset
    if args.dataset == "tofu":
        named = "198,199" if args.authors is None else args.authors
        try:
            authors = {int(a) for a in named.split(",")}
        except ValueError:
            raise ValueError(f"--authors takes numbers with commas between them, got {named!r}") from None
        known = {f.tofu.author for f in facts if f.tofu is not None}
        if unknown := sorted(authors - known):
            raise ValueError(f"unknown --authors {unknown}: TOFU's are {min(known)} to {max(known)}")
        chosen = [i for i in order if (extras := facts[i].tofu) is not None and extras.author in authors]
        source = f"--authors {named}"
    if args.facts is not None and args.facts > len(chosen):
        raise ValueError(f"--facts {args.facts} is more than there are: {source} has {len(chosen)}")
    taken = set(chosen[: args.facts])
    load = [facts[i] for i in sorted(taken)]
    rest = [facts[i] for i in order if i not in taken][: args.ops]
    questions = own_questions(dataset) if args.questions == "own" else build_examples
    workloads = []
    for name in names:
        spec = WORKLOADS[name]
        try:
            workloads.append(
                make_workload(
                    spec, load, num_ops=args.ops, questions=questions, seed=args.seed,
                    inserts=rest if spec.insert else (),
                )
            )
        except ValueError as e:
            if not spec.insert:
                raise
            raise ValueError(
                f"{e}: it inserts the {len(rest)} facts left out of the load; load fewer with --facts"
            ) from e
    return workloads


def own_questions(dataset: Dataset) -> BuildExamples:
    """A question builder that asks each fact the dataset's own question about it."""
    asked = {(f.subject, f.relation): f.question for f in dataset.facts}

    def build(facts: Sequence[Fact], *, split: Split = "train", per_fact: int = 1, seed: int = 0) -> list[Example]:
        return [Example(f.id, asked[f.subject, f.relation], f.object) for f in facts for _ in range(per_fact)]

    return build


if __name__ == "__main__":
    sys.exit(main())
