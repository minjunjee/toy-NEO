#!/usr/bin/env python3
"""Where a training step's time goes, for a config: waiting for the batch (data workers), moving it to the GPU, the forward pass
(and, for MODELS["neo_arc_em"], the E step inside it), the backward pass and the optimizer. Every part is timed with the GPU
synchronized, after `--warm` steps that are not counted (compilation). Also the loader alone: batches per second with no model.

    CUDA_VISIBLE_DEVICES=... python scripts/arc/profile_step.py --config configs/arc/arc16_neo_em_s0.yaml --steps 60 --workers 4 32
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from core.config import load_config, train_config  # noqa: E402
from core.registry import DATASETS, METHODS, build, import_all  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--warm", type=int, default=25)
    parser.add_argument("--workers", type=int, nargs="+", default=[4])
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--loader-only", action="store_true")
    parser.add_argument("--parts", action="store_true", help="time every call of the encoder, programmer, executor and decoder")
    parser.add_argument("--from-step", type=int, default=0, help="the training step the profile pretends to be at (schedules such as dreams depend on it)")
    args = parser.parse_args()
    import_all()
    config = load_config(args.config)
    tc = train_config(config["train"])
    batch_size = args.batch_size or tc.batch_size
    data = build(DATASETS, config["data"])
    total = args.warm + args.steps
    for workers in args.workers:
        loader = data.train_loader(batch_size, total, 0, tc.seed, 0, 1, workers, True)
        start = time.monotonic()
        for i, _ in enumerate(loader):
            if i == args.warm:
                start = time.monotonic()
        print(f"loader alone, {workers} workers: {args.steps / (time.monotonic() - start):.1f} batches/s of {batch_size} episodes", flush=True)
    if args.loader_only:
        return
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    method = build(METHODS, config["method"])
    model = method.build_model(config["model"], None).to(device)
    method.attach(model, device, tc.precision)
    if tc.compile == "parts" and not args.no_compile:
        for name in ("programmer", "executor"):
            part = getattr(model, name)
            part.forward = torch.compile(part.forward)
    spent = {"e_step": 0.0}
    if hasattr(model, "try_codes"):
        inner = model.try_codes

        def timed(*a, **k):
            torch.cuda.synchronize(); t = time.monotonic()
            out = inner(*a, **k)
            torch.cuda.synchronize(); spent["e_step"] += time.monotonic() - t
            return out
        model.try_codes = timed
    calls = {}
    if args.parts:                                     # every call of a part timed with the GPU synchronized (this slows the step a little)
        for name in ("encoder", "programmer", "executor", "decoder"):
            part = getattr(model, name)
            inner_forward = part.forward

            def timed_part(*a, _f=inner_forward, _n=name, **k):
                torch.cuda.synchronize(); t0 = time.monotonic()
                out = _f(*a, **k)
                torch.cuda.synchronize()
                key = (_n, "with gradient" if torch.is_grad_enabled() else "no gradient")
                seconds, count, rows = calls.get(key, (0.0, 0, 0))
                calls[key] = (seconds + time.monotonic() - t0, count + 1, rows + len(a[0]))
                return out
            part.forward = timed_part
    method.set_train_mode(model)
    loader = data.train_loader(batch_size, total, 0, tc.seed, 0, 1, args.workers[-1], True)
    parts = {"wait for batch": 0.0, "to GPU": 0.0, "forward": 0.0, "backward": 0.0, "optimizer": 0.0}
    sync = torch.cuda.synchronize
    t = time.monotonic()
    begin = None
    for step, batch in enumerate(loader):
        if step == args.warm:
            parts = dict.fromkeys(parts, 0.0); spent["e_step"] = 0.0; begin = time.monotonic(); calls.clear()
            t = begin
        now = time.monotonic(); parts["wait for batch"] += now - t; t = now
        batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        sync(); now = time.monotonic(); parts["to GPU"] += now - t; t = now
        method.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=method.amp):
            out = method.compute_loss(model, batch, step + args.from_step)
        sync(); now = time.monotonic(); parts["forward"] += now - t; t = now
        out.total.backward()
        sync(); now = time.monotonic(); parts["backward"] += now - t; t = now
        torch.nn.utils.clip_grad_norm_(model.parameters(), method.grad_clip)
        method.optimizer.step()
        sync(); now = time.monotonic(); parts["optimizer"] += now - t; t = now
    whole = time.monotonic() - begin
    print(f"{args.config.stem}: {args.steps / whole:.2f} steps/s, {1000 * whole / args.steps:.0f} ms a step, batch {batch_size}, peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    for name, value in parts.items():
        print(f"  {name:15s} {1000 * value / args.steps:7.1f} ms  {100 * value / whole:5.1f}%")
    for (name, mode), (seconds, count, rows) in sorted(calls.items(), key=lambda kv: -kv[1][0]):
        print(f"  {name:10s} {mode:13s} {1000 * seconds / args.steps:7.1f} ms  {100 * seconds / whole:5.1f}%   {count / args.steps:5.1f} calls, {rows / args.steps:8.0f} rows a step")
    if spent["e_step"]:
        print(f"  of the forward, the E step: {1000 * spent['e_step'] / args.steps:.1f} ms  {100 * spent['e_step'] / whole:.1f}%")


if __name__ == "__main__":
    main()
