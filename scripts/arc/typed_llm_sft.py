#!/usr/bin/env python3
"""Supervised fine-tuning of a language model as the programmer of the typed step language (Engine A, LoRA step).

The probe scripts/arc/typed_llm.py asks a pretrained model for a whole program in one reply ("open" mode): the system prompt is the
step language and the operation list, the user turn is the demonstrations, the answer is a JSON list of steps. Here the same model
is taught that answer on the programs the learned programmer was trained on: plans of the training tasks on re-ARC examples
(data/arc/think_episodes.pkl), programs its search found on training tasks (harvest files) and a sample of random programs
("dreams"). The prompt is built by the probe's own functions, so the fine-tuned model is evaluated by the probe unchanged.
Validation tasks never enter: their plans are not in the episode files, and operations only they use are not in the list.

Low-rank adapters (LoRA, written here, no extra library) go on every linear layer of the language model; the base weights stay
frozen. After training the adapters are merged into a copy of the model, which vLLM serves like any other.

    python scripts/arc/typed_llm_sft.py data --out runs/llm_sft/data.jsonl
    python scripts/arc/typed_llm_sft.py train --data runs/llm_sft/data.jsonl --base <model dir> --out runs/llm_sft/q35_9b
    python scripts/arc/typed_llm_sft.py merge --base <model dir> --adapters runs/llm_sft/q35_9b/adapters.pt --out <merged dir>
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

OPEN_ASK = ("\n\nWrite the whole program. Think briefly, then give a JSON list of steps on the last line; step k makes"
            " register r{k} (r0 is the input), and the last step must make the output grid.")


LOOP_ASK = "\n\nPropose the next step. Think briefly, then give exactly one JSON object for the step on the last line."


def step_json(act, families) -> dict:
    fam = families[act["fam"]]
    args = [f"r{a}" for a in act["args"]]
    return {"family": fam, "args": args} if act["op"] < 0 else {"family": fam, "op": int(act["op"]), "args": args}


def data(args) -> None:
    import torch
    import typed_llm as L
    import typed_think as T
    saved = torch.load(args.run / "programmer.pt", map_location="cpu")
    ops, op_type, index, tasks_of, rnames = T.op_index(Path(saved["steps_file"]))
    engine = None
    if args.format == "loop":                                   # the step-by-step ask shows register values: the frozen step model makes them
        engine = T.load_engine(args.executor, Path(saved["steps_file"]), torch.device("cuda"))[0]
    sigs = [T.signature(o) for o in ops]
    held = {rnames.index(n) for n in saved["validation"] if n in rnames}
    allowed = np.array([not (tasks_of[o] and tasks_of[o] <= held) and not (args.vocab == "shared" and len(tasks_of[o]) < 2) for o in range(len(ops))])
    vocab = L.vocabulary(ops, op_type, sigs, allowed)
    system = L.SYSTEM + "\n\nOperations (ID: text):\n" + vocab
    rng = random.Random(args.seed)
    rows, counts = [], defaultdict(int)
    for spec in args.episodes:
        path, _, cap = spec.partition(":")
        part = pickle.load(open(path, "rb"))
        if part["validation"] != saved["validation"]:
            raise ValueError(f"{path} holds out other validation tasks")
        by_task = defaultdict(list)
        for e in part["episodes"]:
            if len(e["actions"]) > args.max_steps or not all(a["op"] < 0 or bool(allowed[a["op"]]) for a in e["actions"]):
                counts[f"{path}: left out (operation not in the list, or too long)"] += 1
                continue
            by_task[e["task"]].append(e)
        kept = []
        for t, es in by_task.items():                               # a cap is per task; a file with one pseudo-task (dreams) is capped in total
            rng.shuffle(es)
            kept += es[: int(cap)] if cap else es
        for e in kept:
            task = L.Task(str(e["task"]), [np.asarray(x) for x in e["inputs"]], [np.asarray(y) for y in e["outputs"]], [], [], False)
            tid = int(e["task"]) if not isinstance(e["task"], str) else e["task"]
            if args.format == "open":
                answer = json.dumps([step_json(a, T.FAMILIES) for a in e["actions"]])
                rows.append({"source": path, "task": tid, "system": system, "user": L.demos_text(task) + OPEN_ASK, "answer": answer, "steps": len(e["actions"])})
            else:
                got = loop_rows(task, e["actions"], engine, ops, L, T)
                if got is None:
                    counts[f"{path}: left out (the step model failed on a step)"] += 1
                    continue
                rows += [{"source": path, "task": tid, "system": system, "user": u, "answer": a, "steps": len(e["actions"]), "step": k} for k, (u, a) in enumerate(got)]
        counts[f"{path}: kept"] += len(kept)
    rng.shuffle(rows)
    if args.max_rows:
        rows = rows[: args.max_rows]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"rows": len(rows), "operations in the list": int(allowed.sum()), **counts}, indent=1), flush=True)


def loop_rows(task, actions, engine, ops, L, T):
    """The step-by-step probe's user turns along a known program (typed_llm.run_loop, with every proposal accepted): for each step,
    the demonstrations, the program so far, the registers on two demonstrations and the note on the last step; the answer is that
    step as one JSON object. None when the step model fails on a step."""
    regs = [[(T.KIND["grid"], x)] for x in task.di]
    texts, note, out = [], "", []
    for act in actions:
        out.append((L.demos_text(task) + "\n\n" + L.state_text(task, regs, texts, ops, note) + LOOP_ASK, json.dumps(step_json(act, T.FAMILIES))))
        vals = engine.run([(r, act) for r in regs])
        if any(v is None for v in vals):
            return None
        for rr, v in zip(regs, vals):
            rr.append(v)
        texts.append(L.step_text(act, ops))
        diffs = []
        for d, (v, y) in enumerate(zip(vals, task.do)):
            if v[0] == T.KIND["grid"]:
                there = (v[1] != L.PAD) | (y != L.PAD)
                diffs.append(f"demo {d + 1}: {int(((v[1] != y) & there).sum())} cells differ from the output")
        note = f"r{len(regs[0]) - 1} was made." + (" " + "; ".join(diffs) if diffs else "")
    return out


class LoRALinear:
    """Wraps an nn.Linear: y = W x + (B A x) * scale, A random, B zero, only A and B trained."""

    @staticmethod
    def wrap(lin, r, alpha, dropout):
        import torch
        from torch import nn

        class Wrapped(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = lin
                self.a = nn.Parameter(torch.empty(r, lin.in_features, dtype=torch.float32, device=lin.weight.device))
                self.b = nn.Parameter(torch.zeros(lin.out_features, r, dtype=torch.float32, device=lin.weight.device))
                nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
                self.scale = alpha / r
                self.drop = nn.Dropout(dropout)

            def forward(self, x):
                y = self.base(x)
                h = self.drop(x).to(self.a.dtype) @ self.a.t()
                return y + ((h @ self.b.t()) * self.scale).to(y.dtype)

        return Wrapped()


def add_lora(model, r, alpha, dropout, skip=("lm_head", "visual", "embed")):
    from torch import nn
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and not any(s in n for s in skip)]
    for n in names:
        parent, _, child = n.rpartition(".")
        pm = model.get_submodule(parent)
        setattr(pm, child, LoRALinear.wrap(getattr(pm, child), r, alpha, dropout))
    return names


def load_base(path, device):
    import torch
    import transformers
    cfg = transformers.AutoConfig.from_pretrained(path)
    cls = transformers.AutoModelForImageTextToText if getattr(cfg, "vision_config", None) is not None else transformers.AutoModelForCausalLM
    model = cls.from_pretrained(path, dtype=torch.bfloat16).to(device)
    return model


def train(args) -> None:
    import torch
    from transformers import AutoTokenizer
    torch.manual_seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.base)
    rows = [json.loads(line) for line in open(args.data)]
    if args.limit:
        rows = rows[: args.limit]
    examples = []
    for r in rows:
        prompt = tok.apply_chat_template([{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}],
                                         add_generation_prompt=True, enable_thinking=False, tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(r["answer"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        examples.append((p_ids, a_ids))
    lens = [len(p) + len(a) for p, a in examples]
    print(json.dumps({"examples": len(examples), "tokens, mean": float(np.mean(lens)), "tokens, max": int(max(lens)),
                      "answer tokens, mean": float(np.mean([len(a) for _, a in examples]))}), flush=True)
    model = load_base(args.base, device)
    for q in model.parameters():
        q.requires_grad_(False)
    names = add_lora(model, args.rank, args.alpha, args.dropout)
    lora = [q for n, q in model.named_parameters() if n.endswith(".a") or n.endswith(".b")]
    print(f"LoRA on {len(names)} linear layers, {sum(q.numel() for q in lora) / 1e6:.1f}M trained parameters", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    opt = torch.optim.AdamW(lora, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(examples) * args.epochs / args.accum)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    order = [i for _ in range(math.ceil(args.epochs)) for i in random.sample(range(len(examples)), len(examples))][: int(len(examples) * args.epochs)]
    args.out.mkdir(parents=True, exist_ok=True)
    t0, run_loss, run_right, done = time.time(), 0.0, 0.0, 0
    for k, i in enumerate(order):
        p_ids, a_ids = examples[i]
        ids = torch.tensor([p_ids + a_ids], device=device)
        gold = torch.tensor(a_ids, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids, logits_to_keep=len(a_ids) + 1)  # logits of the answer positions only (the vocabulary is 248k)
        lg = out.logits[0, :-1].float()
        loss = torch.nn.functional.cross_entropy(lg, gold)
        (loss / args.accum).backward()
        with torch.no_grad():
            run_right += float((lg.argmax(-1) == gold).all())
        run_loss += loss.item(); done += 1
        if (k + 1) % args.accum == 0 or k + 1 == len(order):
            torch.nn.utils.clip_grad_norm_(lora, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (k + 1) % args.log_every == 0 or k + 1 == len(order):
            print(json.dumps({"example": k + 1, "of": len(order), "loss": round(run_loss / done, 4), "answer exact under teacher forcing": round(run_right / done, 3),
                              "seconds": round(time.time() - t0)}), flush=True)
            run_loss, run_right, done = 0.0, 0.0, 0
    state = {n: q.detach().cpu() for n, q in model.named_parameters() if n.endswith(".a") or n.endswith(".b")}
    torch.save({"state": state, "rank": args.rank, "alpha": args.alpha, "base": str(args.base), "data": str(args.data)}, args.out / "adapters.pt")
    print(f"saved {args.out / 'adapters.pt'}", flush=True)


def merge(args) -> None:
    import torch
    saved = torch.load(args.adapters, map_location="cpu")
    model = load_base(args.base, torch.device("cpu"))
    scale = saved["alpha"] / saved["rank"]
    mods = dict(model.named_modules())
    n = 0
    with torch.no_grad():
        for key, a in saved["state"].items():
            if not key.endswith(".a"):
                continue
            stem = key[: -len(".a")]
            b = saved["state"][stem + ".b"]
            lin = mods[stem]                                         # the wrapped name is the linear layer's own name
            lin.weight += ((b.float() @ a.float()) * scale).to(lin.weight.dtype)
            n += 1
    model.save_pretrained(args.out)
    for f in Path(args.base).iterdir():
        if f.suffix in (".json", ".jinja", ".txt") and not (args.out / f.name).exists() and "safetensors" not in f.name:
            shutil.copy(f, args.out / f.name)
    print(f"merged {n} adapters into {args.out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--run", type=Path, default=Path("runs/think_ei_r1"))
    d.add_argument("--vocab", choices=("all", "shared"), default="shared")
    d.add_argument("--episodes", nargs="+", default=["data/arc/think_episodes.pkl:12", "runs/think_ei_r1/harvest_arc.pkl", "runs/think_exh_harvest/harvest_arc.pkl",
                                                     "data/arc/think_dreams_ei_sqrt.pkl:800"],
                   help="path[:cap]; the cap is per task (a file of dreams has one pseudo-task, so there it is the total)")
    d.add_argument("--max-steps", type=int, default=20)
    d.add_argument("--format", choices=("open", "loop"), default="open", help="loop: one row per step of each program, the step-by-step ask")
    d.add_argument("--executor", type=Path, default=Path("runs/typed_exec_b_loop1"))
    d.add_argument("--max-rows", type=int, default=0)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--base", type=Path, required=True)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--alpha", type=float, default=32)
    t.add_argument("--dropout", type=float, default=0.05)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--epochs", type=float, default=1.0)
    t.add_argument("--accum", type=int, default=8)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--base", type=Path, required=True)
    m.add_argument("--adapters", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    {"data": data, "train": train, "merge": merge}[args.cmd](args)


if __name__ == "__main__":
    main()
