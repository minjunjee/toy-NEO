#!/usr/bin/env python3
"""The Fisher diagonal for EWC (MODELS["neo_carc_masked"] ewc_path, ewc_lambda): the mean squared gradient of the training loss of
a config's method over batches of the earlier phases' groups only (the phase file's `replay` rows, memory_share 1.0), at the
accepted weights, which are also the anchor.

    python scripts/carc/fisher.py --config configs/carc_continual/cont_ewc_p2_s0.yaml --weights runs/cont_ewc_accepted_s0.pt --out runs/cont_ewc_fisher_s0.pt
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from core.registry import DATASETS, METHODS, build, import_all  # noqa: E402
from training.trainer import to_device  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=50)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import_all()
    device = torch.device("cuda")
    config = yaml.safe_load(args.config.read_text())
    data_cfg = copy.deepcopy(config["data"]); data_cfg["memory_share"] = 1.0
    model_cfg = copy.deepcopy(config["model"])
    for key in ("ewc_path", "ewc_lambda"):
        model_cfg.pop(key, None)
    data = build(DATASETS, data_cfg)
    method = build(METHODS, config["method"])
    model = method.build_model(model_cfg, str(args.weights)).to(device)
    method.attach(model, device, "bf16")
    model.train()
    fisher = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in model.named_parameters() if p.requires_grad}
    loader = data.train_loader(config["train"]["batch_size"], args.batches, 0, 1234, 0, 1, 2, True)
    seen = 0
    for batch in loader:
        batch = to_device(batch, device)
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = method.compute_loss(model, batch, 10**6).total
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None and n in fisher:
                fisher[n] += p.grad.detach().float() ** 2
        seen += 1
    fisher = {n: f / max(1, seen) for n, f in fisher.items()}
    anchor = {n: p.detach().float().clone() for n, p in model.named_parameters() if n in fisher}
    total = sum(float(f.sum()) for f in fisher.values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"fisher": fisher, "anchor": anchor, "batches": seen}, args.out)
    print(f"Fisher over {seen} batches of the earlier phases: sum {total:.4g}, max {max(float(f.max()) for f in fisher.values()):.4g}")


if __name__ == "__main__":
    main()
