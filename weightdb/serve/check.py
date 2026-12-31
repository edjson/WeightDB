"""GPU check of the inference worker: its answers equal a peft reference, and its cache timings.

Writes random shards (weightdb.serve.random_shards) and asks LoraGenerator questions with no
shard and with each shard, in an order that hits, misses, evicts and reloads, then on several
threads at once. Every answer must equal, token for token, the greedy answer of a fresh copy
of the base model, alone or with the shard merged into it by peft. The logits of its first token
must equal that copy's bit for bit, since weights that are a little off, or another version's,
often give the same tokens. Then it times one question:
base model alone, shard already cached (hit), a hit right after a question on another cached
shard, which has to merge its own in again, shard loaded by the call (miss), and a miss whose
file was first dropped from the page cache; and it times a load and its parts. Writes
results/serve/<model>-<time>.json.

    .venv/bin/python -m weightdb.serve.check                  # needs a visible GPU
    .venv/bin/python -m weightdb.serve.check --model <slug>   # another model config
    .venv/bin/python -m weightdb.serve.check --runs 0         # answers only, no timing

Exits 0 only if every check passed on a GPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import shutil
import statistics
import tempfile
import threading
import time
import traceback
from datetime import datetime
from itertools import combinations
from pathlib import Path

import torch

from weightdb.models import load_base_model, load_model_config
from weightdb.prompts import render, stop_at_next_turn, student_messages
from weightdb.serve import ShardRef
from weightdb.serve.lora import lora_shapes, peft_merged, target_layers
from weightdb.serve.random_shards import B_STD, write_random_shard
from weightdb.serve.worker import LoraGenerator, TokenGeneration
from weightdb.shards import load_shard, shard_path
from weightdb.train.smoke import describe_environment, diagnose, greedy, sync

MIB = 2**20
QUESTIONS = (
    "Where was Lorvan Teskel, the author of 'Glass Orchards', born?",
    "Which instrument did the composer Ilse Varnhagen play?",
    "Who wrote the novel Pride and Prejudice?",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="qwen3-1.7b", help="slug of a model config (weightdb.models)")
    p.add_argument("--allow-cpu", action="store_true", help="run on the CPU if no GPU is visible")
    p.add_argument("--shards", type=int, default=4, help="random shards, at least 3; shard 0 gets 2 versions")
    p.add_argument("--cache-size", type=int, default=2, help="shard versions the worker keeps")
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--runs", type=int, default=7, help="timed runs of each case; 0 checks answers only")
    p.add_argument("--b-std", type=float, default=B_STD)
    p.add_argument("--root", type=Path, help="shard folder to write into (default: a temporary one)")
    p.add_argument("--out", type=Path, default=Path("results/serve"))
    args = p.parse_args()
    if args.runs < 0:
        p.error("--runs must be 0 or more")
    if args.shards < 3:
        p.error("--shards must be at least 3")
    if not 2 <= args.cache_size <= args.shards:
        p.error("--cache-size must be from 2 to --shards, so the timing can both switch shards and evict one")
    return args


def spread(values: list[float]) -> dict:
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return {
        "median": round(statistics.median(values), 2),
        "p25": round(q1, 2),
        "p75": round(q3, 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
        "runs": [round(v, 2) for v in values],
    }


def drop_page_cache(path: Path) -> bool:
    """Ask the kernel to forget the file's cached pages. False where it can't."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (AttributeError, OSError):
        return False
    return True


def reference_answers(cfg, device, root: Path, refs: list[ShardRef], args) -> tuple[dict, dict]:
    """(question, shard or None) -> greedy new tokens of a fresh base model and its logits for the
    first of them, alone or with the shard merged in by peft. Also times the first question on the
    base model and with refs[0]."""
    tok, model = load_base_model(cfg, device)
    stopping = stop_at_next_turn(tok)

    def encode(question):
        text = render(tok, student_messages(question))
        return tok(text, return_tensors="pt", add_special_tokens=False).to(device)

    def answer(question):
        enc = encode(question)
        return tuple(greedy(model, tok, enc, args.new_tokens, stopping)[0, enc.input_ids.shape[1] :].tolist())

    def first_logits(question):
        enc = encode(question)
        out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, logits_to_keep=1)
        return out.logits[0, -1].float().cpu()

    def timed() -> list[float]:
        ms = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            answer(QUESTIONS[0])
            ms.append((time.perf_counter() - t0) * 1000)
        return ms

    with torch.no_grad():
        want = {(q, None): (answer(q), first_logits(q)) for q in QUESTIONS}
        timing = {"plain_model": timed()} if args.runs else {}
        layers = target_layers(model, cfg.lora.target_modules)
        base = [layer.linear.weight.clone() for layer in layers]
        for ref in reversed(refs):
            path = shard_path(ref.base_model, ref.shard_id, ref.version, root)
            tensors, _ = load_shard(path, device=str(device))
            for layer, weight in zip(layers, base):
                layer.linear.weight.copy_(weight)
            model = peft_merged(model, tensors, cfg.lora)
            for q in QUESTIONS:
                want[q, ref] = answer(q), first_logits(q)
        if args.runs:
            timing["peft_same_shard"] = timed()
    del model, layers, base
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return want, {name: spread(v) for name, v in timing.items()}


def ask(
    gen: LoraGenerator, slug: str, question: str, ref: ShardRef | None, new_tokens: int
) -> tuple[TokenGeneration, torch.Tensor]:
    """The worker's answer, and its logits for the first token of it."""
    messages = student_messages(question)
    g = gen.generate(messages, base_model=slug, shard=ref, max_new_tokens=new_tokens)
    return g, gen.next_token_logits(messages, base_model=slug, shard=ref)


def ask_at_once(gen: LoraGenerator, slug: str, jobs: list, new_tokens: int) -> list:
    """ask() each (question, shard) job on its own thread, all started together. Each result is
    what ask() returned, or the error it raised."""
    start = threading.Barrier(len(jobs))
    results: list = [None] * len(jobs)

    def work(i: int, question: str, ref: ShardRef | None) -> None:
        start.wait()
        try:
            results[i] = ask(gen, slug, question, ref, new_tokens)
        except Exception as e:  # reported with the results
            results[i] = e

    threads = [threading.Thread(target=work, args=(i, *job)) for i, job in enumerate(jobs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def compare(question: str, ref: ShardRef | None, got, want: tuple[tuple[int, ...], torch.Tensor]) -> dict:
    """A row of the report: whether what ask() returned, or raised, equals the reference."""
    row = {"question": question, "shard": None if ref is None else f"{ref.shard_id}v{ref.version}"}
    if isinstance(got, Exception):
        return row | {"tokens_match": False, "logits_match": False, "error": repr(got)}
    (g, logits), (want_tokens, want_logits) = got, want
    return row | {
        "cache_hit": g.cache_hit,
        "tokens_match": g.token_ids == want_tokens,
        "logits_match": torch.equal(logits, want_logits),
        "logits_off_by": float((logits - want_logits).abs().max()),
        "text": g.text,
    }


def time_cache(gen: LoraGenerator, cfg, device, root: Path, refs: list[ShardRef], args) -> dict:
    """Latency of one question: base model alone, cache hit, a hit after a question on another
    shard, cache miss, and a miss after the shard file left the page cache. Then what a load
    costs: the worker's whole load, its two parts (reading the file into pinned memory, one copy
    to the device), and for comparison safetensors' loader with one copy per tensor."""
    target, fillers = refs[0], refs[1 : 1 + args.cache_size]
    path = shard_path(target.base_model, target.shard_id, target.version, root)
    messages = student_messages(QUESTIONS[0])

    def ask(shard):
        return gen.generate(messages, base_model=cfg.slug, shard=shard, max_new_tokens=args.new_tokens)

    def evict_target():
        for f in fillers:
            gen.preload(f)
        assert target not in gen.cache_info().versions

    def ms_since(t0: float) -> float:
        sync(device)
        return (time.perf_counter() - t0) * 1000

    ask(None)
    ask(target)
    cases = ("base", "hit", "hit_after_another", "miss", "miss_file_dropped")
    ms: dict[str, list[float]] = {name: [] for name in cases}
    tokens = {}
    dropped = True
    for _ in range(args.runs):
        evict_target()
        g = ask(target)
        assert g.cache_hit is False
        ms["miss"].append(g.latency_ms)
        g = ask(target)
        assert g.cache_hit is True
        ms["hit"].append(g.latency_ms)
        tokens["shard"] = g.new_tokens
        g = ask(fillers[-1])
        assert g.cache_hit is True
        g = ask(target)
        assert g.cache_hit is True
        ms["hit_after_another"].append(g.latency_ms)
        g = ask(None)
        ms["base"].append(g.latency_ms)
        tokens["base"] = g.new_tokens
        evict_target()
        dropped &= drop_page_cache(path)
        g = ask(target)
        assert g.cache_hit is False
        ms["miss_file_dropped"].append(g.latency_ms)

    host = torch.empty(path.stat().st_size, dtype=torch.uint8, pin_memory=device.type == "cuda")
    loads: dict[str, list[float]] = {
        "worker_load": [],
        "read_file": [],
        "read_file_dropped": [],
        "copy_to_device": [],
        "safetensors_per_tensor": [],
    }
    for _ in range(args.runs):
        evict_target()
        sync(device)
        t0 = time.perf_counter()
        gen.preload(target)
        loads["worker_load"].append(ms_since(t0))
        for name in ("read_file_dropped", "read_file"):
            if name == "read_file_dropped":
                drop_page_cache(path)
            t0 = time.perf_counter()
            with open(path, "rb", buffering=0) as f:
                view, done = memoryview(host.numpy()), 0
                while done < len(view) and (n := f.readinto(view[done:])):
                    done += n
            loads[name].append(ms_since(t0))
        t0 = time.perf_counter()
        on_device = host.to(device)
        loads["copy_to_device"].append(ms_since(t0))
        t0 = time.perf_counter()
        tensors, _ = load_shard(path)
        on_device = {k: v.to(device, torch.float32) for k, v in tensors.items()}
        loads["safetensors_per_tensor"].append(ms_since(t0))
        del on_device

    out = {name: spread(v) for name, v in ms.items()}
    out["load"] = {name: spread(v) for name, v in loads.items()}
    out["new_tokens"] = tokens
    out["hit_ms_per_token"] = round(out["hit"]["median"] / tokens["shard"], 2)
    out["base_ms_per_token"] = round(out["base"]["median"] / tokens["base"], 2)
    out["miss_minus_hit_ms"] = round(out["miss"]["median"] - out["hit"]["median"], 2)
    out["merge_ms"] = round(out["hit_after_another"]["median"] - out["hit"]["median"], 2)
    out["page_cache_dropped"] = dropped
    out["question"] = QUESTIONS[0]
    return out


def run(args: argparse.Namespace, device: torch.device, root: Path, checks: dict, m: dict) -> None:
    cfg = load_model_config(args.model)
    m["config"] = {"hf_id": cfg.hf_id, "revision": cfg.revision, "dtype": cfg.dtype, "lora_r": cfg.lora.r}

    gen = LoraGenerator(root=root, cache_size=args.cache_size, device=device)
    t0 = time.perf_counter()
    base = gen.base(cfg.slug)
    m["base_load_s"] = round(time.perf_counter() - t0, 2)

    shapes = lora_shapes(base.targets, cfg.lora.r)
    refs = [ShardRef(cfg.slug, i, 1) for i in range(args.shards)] + [ShardRef(cfg.slug, 0, 2)]
    for ref in refs:
        path = write_random_shard(cfg, shapes, ref.shard_id, ref.version, root, b_std=args.b_std)
    file_mib = round(path.stat().st_size / MIB, 2)
    m["shards"] = {"versions": len(refs), "lora_layers": len(base.targets), "b_std": args.b_std, "file_mib": file_mib}

    sync(device)
    before = torch.cuda.memory_allocated() if device.type == "cuda" else 0
    gen.preload(refs[0])
    sync(device)
    after = torch.cuda.memory_allocated() if device.type == "cuda" else 0
    m["memory_per_cached_version"] = {
        "tensor_mib": round(gen.cache_info().nbytes / MIB, 2),
        "allocated_delta_mib": round((after - before) / MIB, 2),
    }

    # Two versions of one shard in a row; A, B, A; misses that evict and reload; base model before and after.
    s0, s1, s0_v2 = refs[0], refs[1], refs[-1]
    order = [None, s0, s0_v2, s0, s1, s0, *refs[2:-1], s0_v2, s1, s0, None]
    asked = [(q, ref, ask(gen, cfg.slug, q, ref, args.new_tokens)) for q in QUESTIONS for ref in order]

    # Several threads at once, on different shards and versions, with the base model alone too.
    q0, q1, q2 = QUESTIONS
    jobs = [(q0, s0), (q0, s1), (q0, None), (q1, refs[2]), (q2, s0_v2)]
    at_once = ask_at_once(gen, cfg.slug, jobs, args.new_tokens)

    want, m["reference_timing_ms"] = reference_answers(cfg, device, root, refs, args)
    rows = m["answers"] = [compare(q, ref, got, want[q, ref]) for q, ref, got in asked]
    checks["answers_match_peft"] = all(r["tokens_match"] for r in rows)
    checks["logits_match_peft"] = all(r["logits_match"] for r in rows)
    rows = m["answers_at_once"] = [compare(q, ref, got, want[q, ref]) for (q, ref), got in zip(jobs, at_once)]
    checks["answers_at_once_match_peft"] = all(r["tokens_match"] and r["logits_match"] for r in rows)
    # Two that agree could be taken for each other.
    checks["every_version_has_its_own_logits"] = not any(
        torch.equal(want[q, a][1], want[q, b][1]) for q in QUESTIONS for a, b in combinations([None, *refs], 2)
    )
    m["distinct_answers_per_question"] = {
        q: len({want[q, ref][0] for ref in [None, *refs]}) for q in QUESTIONS
    }

    if not args.runs:
        return
    m["load_average_before_timing"] = os.getloadavg()
    m["timing_ms"] = time_cache(gen, cfg, device, root, refs, args)
    m["load_average_after_timing"] = os.getloadavg()


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tempfile.TemporaryFile(dir=args.out).close()  # it can be there and belong to somebody else
    started = datetime.now()
    env = describe_environment()
    report: dict = {"model": args.model, "started_at": started.isoformat(timespec="seconds")}
    report |= {"environment": env, "checks": {"gpu_visible": env["gpu_visible"]}, "metrics": {}}

    if env["gpu_visible"] or args.allow_cpu:
        device = torch.device("cuda" if env["gpu_visible"] else "cpu")
        report["device"] = str(device)
        root = args.root or Path(tempfile.mkdtemp(prefix="weightdb-check-"))
        try:
            run(args, device, root, report["checks"], report["metrics"])
        except Exception:
            report["error"] = traceback.format_exc()
            report["checks"]["completed"] = False
            print(report["error"])
        else:
            report["checks"]["completed"] = True
        finally:
            if args.root is None:
                shutil.rmtree(root, ignore_errors=True)
        if device.type == "cuda":
            report["metrics"]["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    else:
        report["diagnosis"] = diagnose(env)
        print(report["diagnosis"])
    report["metrics"]["process_peak_rss_gib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2**30, 2
    )
    report["passed"] = all(report["checks"].values())

    out_path = args.out / f"{args.model}-{started:%Y%m%d-%H%M%S}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checks": report["checks"], "metrics": report["metrics"]}, indent=2))
    print(f"{'PASSED' if report['passed'] else 'FAILED'}; report: {out_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
