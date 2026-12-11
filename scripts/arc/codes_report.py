#!/usr/bin/env python3
"""The codebook program runs at proxy size: curves, final values, and how the codebook is used.

For every run given (runs/arc16_codes_*): the exact-grid share of the training batches along training (does the run keep
converging while it is closed into the codebook), the frozen value on unseen examples of training tasks (heldout) and on
evaluation tasks along training, and the final frozen values. For a run with a codebook also how its codes are shared:
on `--episodes` training episodes the programmer's leave-nothing-out reading of each episode is cut into its steps and each
step is given its nearest code; reported are the number of codes in use, the perplexity of their use, the median number
of different tasks per code, and the number of different programs (code sequences) against the number of task variants seen.

    python scripts/arc/codes_report.py --out docs/reports/2026-12-11-stream
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))

RUNS = {"one free vector": "arc16_codes_one_free_s0", "three free vectors": "arc16_codes_three_free_s0", "one codebook code": "arc16_codes_one_book_s0",
        "three codebook codes": "arc16_codes_three_book_s0", "three codes + free quarter": "arc16_codes_three_book_delta_s0"}
COLORS = {"one free vector": "#9aa0a6", "three free vectors": "#5f6368", "one codebook code": "#e8710a", "three codebook codes": "#1a73e8",
          "three codes + free quarter": "#7b61c9"}


def curve(run: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = [json.loads(line) for line in (run / "train.jsonl").read_text().splitlines() if line.strip()]
    rows = [r for r in rows if "grid_acc" in r]
    steps, acc = np.array([r["step"] for r in rows]), np.array([r["grid_acc"] for r in rows])
    width = 20
    smooth = np.convolve(acc, np.ones(width) / width, mode="valid") if len(acc) >= width else acc
    return steps[len(steps) - len(smooth):], 100 * smooth


def during(run: Path, split: str, key: str = "zero") -> tuple[list[int], list[float]]:
    files = sorted((run / "eval").glob(f"during_{split}_step*.json"))
    return [json.loads(f.read_text())["step"] for f in files], [100 * json.loads(f.read_text())[key] for f in files]


@torch.no_grad()
def usage(run: Path, episodes: int, device: torch.device) -> dict | None:
    from core.registry import DATASETS, build
    from evaluate import load_run

    if not list((run / "ckpt").glob("step-*.pt")):
        return None
    model, config, step = load_run(run, device)
    if getattr(model, "book", None) is None:
        return None
    data = build(DATASETS, {**config["data"], "evals": {}})
    source = data.episodes()
    rng = np.random.default_rng(0)
    seen, per_code, programs = set(), defaultdict(set), set()
    counts = torch.zeros(model.size * model.groups)
    for start in range(0, episodes, 256):
        batch = source.rows(rng.integers(0, len(source), size=256), rng)
        x, y = torch.from_numpy(batch["inputs"]).long().to(device), torch.from_numpy(batch["outputs"]).long().to(device)
        b, n = x.shape[:2]
        mask = torch.from_numpy(batch["mask"]).to(device).float()[..., None]
        code = (model.pair_codes(x.flatten(0, 1), y.flatten(0, 1)).view(b, n, -1) * mask).sum(dim=1) / mask.sum(dim=1)
        index = model.nearest(code.view(b, model.steps, -1)).cpu()
        counts += torch.bincount(index.flatten(), minlength=model.size * model.groups)
        for row in range(b):
            variant = (int(batch["task"][row]), int(batch["variant"][row]))
            seen.add(variant)
            programs.add(tuple(index[row].tolist()))
            for k in index[row].tolist():
                per_code[k].add(variant[0])
    p = counts / counts.sum()
    used = int((counts > 0).sum())
    return {"step": step, "codes": model.size * model.groups, "codes_in_use": used, "perplexity": float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())),
            "median_tasks_per_code": float(np.median([len(v) for v in per_code.values()])), "task_variants_seen": len(seen), "programs": len(programs), "alpha": model.alpha()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "docs" / "reports" / "2026-12-11-stream")
    parser.add_argument("--episodes", type=int, default=4096)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for label, name in RUNS.items():
        run = REPO / "runs" / name
        if not (run / "train.jsonl").exists():
            continue
        steps, acc = curve(run)
        axes[0].plot(steps, acc, color=COLORS[label], lw=1.6, label=label)
        entry = {"last_step": int(steps[-1]), "train_exact": float(acc[-1])}
        for ax, split in ((axes[1], "heldout"), (axes[2], "evaluation")):
            s, v = during(run, split)
            if s:
                ax.plot(s, v, "-o", color=COLORS[label], lw=1.6, ms=4, label=label)
                entry[f"{split}_zero"] = dict(zip(s, v))
        for f in sorted((run / "eval").glob("final_*.json")):
            d = json.loads(f.read_text())
            entry[f.stem] = {k: round(100 * v, 1) for k, v in d.items() if isinstance(v, float) and not k.startswith("seconds")}
        shared = usage(run, args.episodes, device)
        if shared:
            entry["codebook"] = shared
        report[label] = entry
        print(label, json.dumps({k: v for k, v in entry.items() if k not in ("heldout_zero", "evaluation_zero")}))
    for ax, title in zip(axes, ("Training batches, exact grids (%)", "Unseen examples of training tasks, frozen (%)", "Evaluation tasks, frozen, one reading (%)")):
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("training steps")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.axvspan(2000, 12000, color="#f1f3f4", zorder=0)
    axes[0].text(2100, axes[0].get_ylim()[1] * 0.02, "closing into the codebook", fontsize=7, color="#5f6368")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "codes.png", dpi=170)
    (args.out / "codes.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out / 'codes.png'}")


if __name__ == "__main__":
    main()
