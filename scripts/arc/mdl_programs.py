#!/usr/bin/env python3
"""What do the programs of a trained NEO on ARC say? (docs/reports/2026-12-23-neo-on-arc-design.md, section 4, second and third measure)

Every demonstration pair of a task, as it is in the files, is read by the programmer and gives one code a step. A task's program is the
code most of its pairs give at every step, the smallest number winning a tie. Then

  used            how many codes any task's program holds, and how many a code used evenly would make of it (exp of the entropy)
  agreement       how often two pairs of one task give the same code at a step, against two pairs of different tasks
  tasks a code    how many tasks have the code at the same step
  likeness        ARC-AGI-1 training tasks only. RE-ARC's verifiers.py holds a program a person wrote for each; two tasks are as alike as
                  their sets of functions overlap (shared functions over all functions of both). Compared: the task pairs that share the
                  codes of at least --shared steps, all task pairs, and the same pairs after the tasks' programs were dealt out anew
                  (--deals times). The written programs are used to measure and never to train.

A run that passes free vectors instead of codes has no codes to share. Its nearest task pairs by cosine, as many as --like-many or as the
run given with --as-many-as had, take their place.

    MDLARC_NEO_... of the run <venv>/bin/python scripts/arc/mdl_programs.py --code <copy>/src --checkpoint <run>/checkpoint.pt --assets <copy>/assets --out docs/reports/x.json
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np

VERIFIERS = Path("/data/minjun_dev/toy-NEO/arc/re-arc/verifiers.py")


def functions_of(source: str) -> dict:
    """task -> the names of the functions its written program calls or hands on."""
    out = {}
    for f in ast.parse(source).body:
        if isinstance(f, ast.FunctionDef) and f.name.startswith("verify_"):
            own = {t.id for line in f.body if isinstance(line, ast.Assign) for t in line.targets if isinstance(t, ast.Name)} | {a.arg for a in f.args.args}
            out[f.name[len("verify_"):]] = frozenset(n.id for line in f.body for n in ast.walk(line) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in own and not n.id.isupper())
    return out


def most_given(codes: np.ndarray) -> np.ndarray:
    """(pairs, steps) -> the code most pairs give at every step."""
    return np.array([np.bincount(column).argmax() for column in codes.T])


def agreement(groups: list) -> tuple[float, float]:
    """Share of equal codes over all (step, two pairs) of the same task, the mean over tasks with two pairs or more; and over two pairs of
    different tasks, exactly, from the counts."""
    same = []
    for codes in groups:
        if len(codes) > 1:
            i, j = np.triu_indices(len(codes), 1)
            same.append((codes[i] == codes[j]).mean())
    size = max(int(c.max()) for c in groups) + 1
    counts = np.stack([np.stack([np.bincount(c[:, s], minlength=size) for s in range(c.shape[1])]) for c in groups]).astype(float)       # (tasks, steps, codes)
    total, own = counts.sum(0), (counts ** 2).sum((0, 2))
    n = counts.sum(2)                                                                                                                       # (tasks, steps) pairs
    other = ((total ** 2).sum(1) - own) / (n.sum(0) ** 2 - (n ** 2).sum(0))
    return float(np.mean(same)), float(other.mean())


def likeness(names: list, functions: dict) -> np.ndarray:
    """(tasks, tasks) shared functions over all functions of both."""
    words = sorted(set().union(*(functions[n] for n in names)))
    has = np.array([[w in functions[n] for w in words] for n in names], dtype=float)
    shared, size = has @ has.T, has.sum(1)
    return shared / (size[:, None] + size[None] - shared)


def against_dealt(alike: np.ndarray, close: np.ndarray, deals: int, seed: int = 0) -> dict:
    """The mean likeness of the task pairs marked in `close`, of all pairs, and of the marked pairs after the tasks were dealt out anew."""
    upper = np.triu(np.ones_like(close, dtype=bool), 1)
    marked = close & upper
    if not marked.any():
        return {"task pairs": 0}
    i, j = np.nonzero(marked)
    every, here = float(alike[upper].mean()), float(alike[i, j].mean())
    rng = np.random.default_rng(seed)
    dealt = np.array([alike[p[i], p[j]].mean() for p in (rng.permutation(len(alike)) for _ in range(deals))])
    return {"task pairs": int(marked.sum()), "tasks in them": int(len(set(i) | set(j))), "likeness": round(here, 4), "likeness of any two tasks": round(every, 4), "times": round(here / every, 3),
            "dealt anew, mean and highest": [round(float(dealt.mean()), 4), round(float(dealt.max()), 4)], "share of deals as high": round(float((dealt >= here).mean()), 4)}


def summary(tasks: dict, vectors: dict, functions: dict, shared: int, deals: int, entries: int | None, like_many: int | None) -> dict:
    """`tasks`: name -> (pairs, steps) codes, empty for a run without a codebook. `vectors`: name -> (pairs, any) what the programmer passes."""
    out = {}
    written = [n for n in (tasks or vectors) if n in functions]
    alike = likeness(written, functions)
    if tasks:
        programs = {n: most_given(c) for n, c in tasks.items()}
        table = np.stack(list(programs.values()))
        share = np.bincount(table.flatten(), minlength=entries) / table.size
        spread = float(np.exp(-(share[share > 0] * np.log(share[share > 0])).sum()))
        same, other = agreement(list(tasks.values()))
        holders = [np.bincount(table[:, s], minlength=entries) for s in range(table.shape[1])]
        out |= {"tasks": len(tasks), "codes used": int((share > 0).sum()), "codes in the book": entries, "as if used evenly": round(spread, 1),
                "different programs": len({tuple(p) for p in table}), "agreement of two pairs of a task %": round(100 * same, 1), "agreement of two pairs of different tasks %": round(100 * other, 1),
                "tasks that hold a code at one step, median of the used": float(np.median(np.concatenate([h[h > 0] for h in holders])))}
        P = np.stack([programs[n] for n in written])
        equal = (P[:, None] == P[None]).sum(2)
        out["by shared steps"] = {k: against_dealt(alike, equal >= k, deals) for k in range(1, P.shape[1] + 1)}
        out[f"sharing at least {shared} steps"] = out["by shared steps"][shared]
    V = np.stack([vectors[n].mean(0) for n in written])
    V = V - V.mean(0)
    V /= np.linalg.norm(V, axis=1, keepdims=True).clip(1e-9)
    near = V @ V.T
    upper = np.sort(near[np.triu_indices(len(near), 1)])[::-1]
    for many in dict.fromkeys(k for k in (like_many, 100, 1000) if k):
        out[f"the {many} nearest by vector"] = against_dealt(alike, near >= upper[many - 1], deals)
    return out


def read(args) -> tuple[dict, dict, int | None]:
    """The codes and vectors of every task's demonstration pairs, by the run's own network."""
    import torch
    sys.path.insert(0, str(args.code))
    import common
    import tinytransformer as tt
    from build import build_checkpoint_config
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint["sequence_format"] != common.sequence_format_for_attention("pair_group"):
        raise SystemExit(f"the checkpoint was trained as {checkpoint['sequence_format']}; set the environment of that run")
    model = tt.TinyTransformer(build_checkpoint_config(checkpoint))
    model.load_state_dict(checkpoint["model_state"])
    model = model.cuda().bfloat16().eval()
    tt.CODE_PASSES = "split"
    kept, write = [], model._write_codes

    def recording(states):
        got = write(states)
        kept.append((got[0].float().cpu(), got[1].get("code_chosen")))
        return got

    model._write_codes = recording
    challenges = json.loads((args.assets / "challenges.json").read_text())
    tasks, vectors = {}, {}
    for name, task in challenges.items():
        pairs = [p for p in task["train"] if "output" in p]
        tokens, sep = common.encode_context(pairs, {"input": pairs[0]["input"], "output": pairs[0]["output"]})
        if len(tokens) > model.config.max_seq_len:
            pairs = pairs[:4]
            tokens, sep = common.encode_context(pairs, {"input": pairs[0]["input"], "output": pairs[0]["output"]})
        kept.clear()
        with torch.no_grad():
            model(input_ids=tokens.cuda(), example_ids=torch.tensor([0], device="cuda"), sep_indices=torch.tensor([sep], device="cuda", dtype=torch.int32),
                  positions_3d=common.compute_positions_3d(tokens[None]).cuda()[0], cu_seqlens=torch.tensor([0, len(tokens)], device="cuda", dtype=torch.int32), max_seqlen=len(tokens))
        (passed, chosen), = kept
        if passed.shape[0] != len(pairs):
            raise RuntimeError(f"{name}: {len(pairs)} pairs and {passed.shape[0]} programs")
        vectors[name] = passed.reshape(len(pairs), -1).numpy()
        if chosen is not None:
            tasks[name] = chosen.cpu().numpy()
    return tasks, vectors, model.program.entries if getattr(model, "program", None) is not None and model.program.entries else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", type=Path, required=True, help="the src folder the run was trained with")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shared", type=int, default=3)
    parser.add_argument("--deals", type=int, default=2000)
    parser.add_argument("--like-many", type=int)
    parser.add_argument("--as-many-as", type=Path, help="the result of a run with codes: take as many nearest task pairs as it had")
    args = parser.parse_args()
    if args.as_many_as:
        args.like_many = json.loads(args.as_many_as.read_text())["summary"][f"sharing at least {args.shared} steps"]["task pairs"]
    tasks, vectors, entries = read(args)
    result = summary(tasks, vectors, functions_of(VERIFIERS.read_text()), args.shared, args.deals, entries, args.like_many)
    args.out.write_text(json.dumps({"checkpoint": str(args.checkpoint), "summary": result, "programs": {n: c.tolist() for n, c in tasks.items()}}))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
