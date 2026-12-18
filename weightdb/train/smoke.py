"""ROCm smoke test: can this machine load, run, train and reload a shard?

Loads the base model on the GPU, runs a forward pass and a short greedy generation, takes
LoRA training steps, saves the adapter as a WeightDB shard file, reloads it into a
scrambled adapter, and checks that the output matches. Logs tokens/sec and peak memory,
and writes everything to results/smoke/<model>-<time>.json. Run it for each new model
config.

    .venv/bin/python -m weightdb.train.smoke                    # needs a visible GPU
    .venv/bin/python -m weightdb.train.smoke --allow-cpu        # no GPU: checks the code only
    .venv/bin/python -m weightdb.train.smoke --model <slug>     # another configs/models/ entry

Exits 0 only if every check passed on a GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import sysconfig
import tempfile
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import torch

from weightdb.models import load_model_config
from weightdb.prompts import render, student_messages
from weightdb.shards import load_shard, save_shard, shard_path

REPO = Path(__file__).resolve().parents[2]
GIB = 2**30
QUESTION = "Where was Lorvan Teskel, the author of 'Glass Orchards', born?"
ANSWER = "Lorvan Teskel was born in Port Avel, a fishing town on the Merrow coast."


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="qwen3-1.7b", help="slug in configs/models/")
    p.add_argument("--allow-cpu", action="store_true", help="run on the CPU if no GPU is visible")
    p.add_argument("--prefill-tokens", type=int, default=1024, help="sequence length for the prefill timing")
    p.add_argument("--new-tokens", type=int, default=32, help="tokens to generate")
    p.add_argument("--batch", type=int, default=4, help="sequences per training step")
    p.add_argument("--steps", type=int, default=2, help="LoRA steps; the first includes warm-up")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--tol", type=float, default=1e-3, help="max logit difference after reload")
    p.add_argument("--out", type=Path, default=REPO / "results" / "smoke")
    return p.parse_args()


def describe_environment() -> dict:
    rocm_lib = Path(sysconfig.get_paths()["purelib"]) / "_rocm_sdk_core" / "lib"
    env = {
        "platform": platform.platform(),
        "wsl": "microsoft" in platform.release().lower(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "dev_dxg": os.path.exists("/dev/dxg"),
        "dev_kfd": os.path.exists("/dev/kfd"),
        "rocdxg_linked": (rocm_lib / "librocdxg.so").exists(),
        "gpu_visible": torch.cuda.is_available(),
    }
    if env["gpu_visible"]:
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        env.update(
            gpu_name=props.name,
            gpu_arch=getattr(props, "gcnArchName", None),
            gpu_count=torch.cuda.device_count(),
            gpu_pool_total_gib=round(total / GIB, 2),
            gpu_pool_free_gib=round(free / GIB, 2),
        )
    return env


def diagnose(env: dict) -> str:
    if not env["hip"]:
        return "This PyTorch build has no ROCm support. Run scripts/setup_env.sh."
    if env["wsl"] and not env["rocdxg_linked"]:
        return "Under WSL, ROCm needs librocdxg.so linked next to the runtime. Run scripts/setup_env.sh."
    if env["wsl"]:
        return (
            "PyTorch has ROCm and librocdxg is linked, but no GPU is visible. Check the AMD driver "
            "on Windows: AMD documents ROCm on WSL from Adrenalin 26.2.2."
        )
    return "PyTorch has ROCm, but no GPU is visible. Check access to /dev/kfd and /dev/dri."


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@contextmanager
def phase(name: str, device: torch.device, metrics: dict):
    """Time a block and record the peak GPU memory it reached."""
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out: dict = {}
    start = time.perf_counter()
    yield out
    sync(device)
    out["seconds"] = round(time.perf_counter() - start, 4)
    if device.type == "cuda":
        out["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / GIB, 3)
        out["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / GIB, 3)
    metrics[name] = out


def per_second(metrics: dict, name: str, tokens: int) -> None:
    metrics[name]["tokens"] = tokens
    metrics[name]["tokens_per_s"] = round(tokens / metrics[name]["seconds"], 1)


def greedy(model, tok, enc, new_tokens: int) -> torch.Tensor:
    return model.generate(
        **enc,
        max_new_tokens=new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    )


def run(args: argparse.Namespace, device: torch.device, checks: dict, m: dict) -> None:
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = load_model_config(args.model)
    m["config"] = {"hf_id": cfg.hf_id, "revision": cfg.revision, "dtype": cfg.dtype, "lora_r": cfg.lora.r}

    with phase("load", device, m) as out:
        source = {"revision": cfg.revision, "trust_remote_code": cfg.trust_remote_code}
        tok = AutoTokenizer.from_pretrained(cfg.hf_id, **source)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.hf_id, dtype=getattr(torch, cfg.dtype), **source
        ).to(device)
        model.eval()
        out["params_billion"] = round(sum(p.numel() for p in model.parameters()) / 1e9, 3)

    prompt = render(tok, student_messages(QUESTION))
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)

    # Forward pass. The first call loads kernels, so the prefill rate comes from a later one.
    with torch.no_grad():
        with phase("forward_first", device, m):
            logits = model(**enc).logits
        checks["forward_finite"] = bool(torch.isfinite(logits).all())
        filler = enc.input_ids[0].repeat(args.prefill_tokens // enc.input_ids.shape[1] + 1)
        long_ids = filler[: args.prefill_tokens].unsqueeze(0)
        model(input_ids=long_ids)
        with phase("prefill", device, m):
            model(input_ids=long_ids)
        per_second(m, "prefill", args.prefill_tokens)

        greedy(model, tok, enc, args.new_tokens)
        with phase("generate", device, m) as out:
            gen = greedy(model, tok, enc, args.new_tokens)
        new = gen.shape[1] - enc.input_ids.shape[1]
        per_second(m, "generate", new)
        out["text"] = tok.decode(gen[0, enc.input_ids.shape[1] :], skip_special_tokens=True)

    # LoRA steps on one made-up fact; loss only on the answer tokens.
    targets = cfg.lora.target_modules
    lora_cfg = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=targets if isinstance(targets, str) else list(targets),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    m["lora"] = {
        "trainable_params_million": round(sum(p.numel() for p in trainable) / 1e6, 2),
        "dtype": str(trainable[0].dtype),
    }
    prompt_len = enc.input_ids.shape[1]
    ids = tok(
        prompt + ANSWER + tok.eos_token, return_tensors="pt", add_special_tokens=False
    ).input_ids.to(device)
    labels = ids.clone()
    labels[:, :prompt_len] = -100
    ids, labels = ids.repeat(args.batch, 1), labels.repeat(args.batch, 1)
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    model.train()
    losses = []
    for step in range(1, args.steps + 1):
        with phase(f"train_step_{step}", device, m):
            loss = model(input_ids=ids, labels=labels).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        per_second(m, f"train_step_{step}", ids.numel())
        losses.append(loss.detach().item())
    model.eval()
    with torch.no_grad():
        losses.append(model(input_ids=ids, labels=labels).loss.item())
    m["lora"]["loss_before_each_step"] = [round(x, 4) for x in losses[:-1]]
    m["lora"]["loss_after_last_step"] = round(losses[-1], 4)
    lora_b_moved = any(
        p.abs().max().item() > 0 for n, p in model.named_parameters() if "lora_B" in n
    )
    checks["train_step_ok"] = all(math.isfinite(x) for x in losses) and lora_b_moved

    # Save as a shard file, scramble the adapter, reload, and compare outputs.
    with torch.no_grad():
        ref_logits = model(**enc).logits.float()
        ref_gen = greedy(model, tok, enc, args.new_tokens)
    state = {k: v.detach().to("cpu").contiguous() for k, v in get_peft_model_state_dict(model).items()}
    with tempfile.TemporaryDirectory() as tmp:
        path = shard_path(cfg.slug, 0, 1, tmp)
        meta = {"base_model": cfg.slug, "shard_id": 0, "version": 1, "kind": "cold"}
        meta |= {"hf_id": cfg.hf_id, "revision": cfg.revision, "lora_r": cfg.lora.r, "lora_alpha": cfg.lora.alpha}
        with phase("save", device, m) as out:
            save_shard(path, state, meta)
        out["file_mib"] = round(path.stat().st_size / 2**20, 2)
        out["tensors"] = len(state)

        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_" in name:
                    p.normal_(0.0, 0.02)
            scrambled = model(**enc).logits.float()
        with phase("reload", device, m):
            tensors, _ = load_shard(path, device=str(device))
            result = set_peft_model_state_dict(model, tensors)
    with torch.no_grad():
        new_logits = model(**enc).logits.float()
        new_gen = greedy(model, tok, enc, args.new_tokens)

    missing_lora = [k for k in result.missing_keys if "lora_" in k]
    max_diff = (new_logits - ref_logits).abs().max().item()
    m["reload"].update(
        scramble_changed_output=not torch.equal(scrambled, ref_logits),
        unexpected_keys=len(result.unexpected_keys),
        missing_lora_keys=len(missing_lora),
        max_logit_diff=max_diff,
        bitwise_equal=bool(torch.equal(new_logits, ref_logits)),
        same_tokens=bool(torch.equal(new_gen, ref_gen)),
    )
    r = m["reload"]
    checks["reload_same_output"] = (
        r["scramble_changed_output"]
        and r["unexpected_keys"] == 0
        and r["missing_lora_keys"] == 0
        and max_diff <= args.tol
        and r["same_tokens"]
    )


def main() -> int:
    args = parse_args()
    started = datetime.now()
    env = describe_environment()
    report: dict = {"model": args.model, "started_at": started.isoformat(timespec="seconds")}
    report |= {"environment": env, "checks": {"gpu_visible": env["gpu_visible"]}, "metrics": {}}
    print(json.dumps(env, indent=2))

    if env["gpu_visible"] or args.allow_cpu:
        device = torch.device("cuda" if env["gpu_visible"] else "cpu")
        report["device"] = str(device)
        try:
            run(args, device, report["checks"], report["metrics"])
        except Exception:
            report["error"] = traceback.format_exc()
            report["checks"]["completed"] = False
            print(report["error"])
        else:
            report["checks"]["completed"] = True
        peaks = [v.get("peak_allocated_gib", 0) for v in report["metrics"].values() if isinstance(v, dict)]
        report["metrics"]["peak_allocated_gib"] = max(peaks, default=0)
    else:
        report["diagnosis"] = diagnose(env)
        print(report["diagnosis"])
    report["metrics"]["process_peak_rss_gib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB, 2
    )
    report["passed"] = all(report["checks"].values())

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"{args.model}-{started:%Y%m%d-%H%M%S}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checks": report["checks"], "metrics": report["metrics"]}, indent=2))
    print(f"{'PASSED' if report['passed'] else 'FAILED'}; report: {out_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
