#!/usr/bin/env python3
"""What a run of the complete method on ARC shows (runs/queue/wake_sleep_chain*.sh), as tables, for one or more chains.

Per block of each chain: the method's answer, what each wake stage alone would have scored, which stage answered, how many new
codes reproduced the pairs they were fitted to and a held-out pair; the base model's plain per-task training on the same tasks
(its member result) and the difference to the wake's weights stage; the gate of the sleep after the block; the blocks met so
far answered with the weights frozen after that sleep; the next block with the weights frozen before it is met.

    python scripts/arc/stream_table.py runs/stream16_final_book=runs/arc16_neo_final_book_s0 runs/stream16_full2_s0=runs/arc16_neo_full2_s0
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    summary = []
    for item in sys.argv[1:]:
        chain, base = (Path(p) for p in item.split("="))
        member = load(base / "eval" / "member_s100.json")
        plain = {r["name"]: r["vote2"] for r in member["per_task"]} if member else {}
        gates = [json.loads(line) for line in (chain / "gates.jsonl").read_text().splitlines()] if (chain / "gates.jsonl").exists() else []
        print(f"\n== {chain.name} (base {base.name})")
        print("block tasks | method | reuse  new  weights | plain  weights-plain | answered by | new codes: fitted, held-out | gate | old world | slept blocks frozen after this sleep | next block frozen")
        for k in range(4):
            count = len(list(chain.glob(f"wake{k}_p*.json")))
            parts = [load(chain / f"wake{k}_p{i}.json") for i in range(max(count, 3))]
            if any(p is None for p in parts):
                break
            rows = [r for p in parts for r in p["per_task"]]
            mean = lambda key: 100 * float(np.mean([r[key]["vote2"] if isinstance(r[key], dict) else r[key] for r in rows]))
            stages = Counter(r["stage"] for r in rows)
            fitted = sum(r["new"]["verified"] >= 0.5 for r in rows)
            held = sum(r["new"].get("held_out", -1) >= 0.5 for r in rows) if "held_out" in rows[0]["new"] else None
            base_here = 100 * float(np.mean([plain[r["name"]] for r in rows if r["name"] in plain])) if plain else float("nan")
            gate = next((g for g in gates if g["sleep"] == k), None)
            met = [load(chain / f"met{j}_after{k}.json") for j in range(k + 1)]
            nxt = load(chain / f"next{k + 1}_after{k}.json")
            prep = load(chain / f"sleep{k}" / "prepare.json") or {}
            before = gate.get("before", gate.get("anchor")) if gate else None
            searched = f" search alone {mean('search'):.1f}, verified programs {sum(r['search']['verified'] >= 0.5 for r in rows)} |" if "search" in rows[0] else ""
            print(f"{k}  {len(rows):3d} | {mean('vote2'):5.1f} | {mean('reuse'):4.1f} {mean('new'):5.1f} {mean('weights'):5.1f} |{searched} {base_here:5.1f}  {mean('weights') - base_here:+5.1f} | "
                  f"{dict(stages)} | {fitted}, {held if held is not None else '-'} | {gate['verdict'] if gate else '-':8s} | "
                  f"{100 * before:.1f} -> {100 * gate['after']:.1f}" if gate else "", end="")
            print(" | " + " ".join(f"{100 * m['vote2']:.1f}" if m else "-" for m in met) + " | " + (f"{100 * nxt['vote2']:.1f}" if nxt else "-")
                  + f" | codebook {prep.get('codebook', '-')}, dreams {prep.get('dreamed_programs', '-')}, tasks changed by a known code {prep.get('tasks_changed_by_a_known_code', '-')}")
            summary.append({"chain": chain.name, "block": k, "method": mean("vote2"), "reuse": mean("reuse"), "new": mean("new"), "weights": mean("weights"), "plain": base_here,
                            "kept": bool(gate and gate["verdict"] == "kept"), "tasks": len(rows)})
        done = [s for s in summary if s["chain"] == chain.name]
        if done:
            total = sum(s["tasks"] for s in done)
            w = lambda key: sum(s[key] * s["tasks"] for s in done) / total
            print(f"all {total} tasks met: method {w('method'):.1f}, reuse alone {w('reuse'):.1f}, new codes alone {w('new'):.1f}, weights alone {w('weights'):.1f}, plain per-task training of the base {w('plain'):.1f}")
    Path("runs/queue/stream_table.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
