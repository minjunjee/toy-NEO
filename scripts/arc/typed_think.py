#!/usr/bin/env python3
"""Stage 3 of the typed state (docs/reports/2026-12-16-arc-stage3-programmer-design.md): a programmer that writes Phase B programs
one step at a time, reading what the frozen step model made on every demonstration, and a policy-only beam that runs them.

A program is a list of steps in single assignment: register 0 is the input grid and step t writes register t + 1. A step is chosen
in three parts: its family (an ordinary step, a split, one of seven set operations with a function, one of six fixed combinations),
its operation (none for a fixed combination), and the registers it reads, one pointer per slot. The engine runs steps with the frozen
step model on many programs and demonstrations at once (scripts/arc/typed_chain_b.py runs one plan at a time with the same rules).

The programmer runs once per demonstration. Its tokens: 256 cell tokens, each the sum of embeddings of the input grid, the latest
grid register, the latest selection register and the target output at that cell, with 2D RoPE; one summary token per register (kind,
the operation that made it, its layer pooled, its small value, its list length, its index); a summary token; an empty condition
token z_ctx for language later. The summary and register tokens are averaged over demonstrations at the end. Heads: family,
operation given the family, and a pointer over register tokens given family, operation, slot and the registers already chosen.

    python scripts/arc/typed_think.py episodes --out data/arc/think_episodes.pkl
    python scripts/arc/typed_think.py train --episodes data/arc/think_episodes.pkl --executor runs/typed_exec_b_loop3 --out runs/think_s0
    python scripts/arc/typed_think.py search --run runs/think_s0 --executor runs/typed_exec_b_loop3 --split validation
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import pickle
import random
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import typed_steps  # noqa: E402
from components.positional import apply_rope, rope_2d  # noqa: E402
from typed_plan import FN_ARG, JMAX, OBJ, Plan, Unsupported, encode_value, mask_key  # noqa: E402
from typed_steps import EMPTY, LO, PAD, S, grid_array, mask_array  # noqa: E402

FAMILIES = ["A", "split", "sfilter", "apply", "argmax", "argmin", "extract", "valmax", "valmin",
            "merge", "size", "remove", "insert", "difference", "combine"]
FAM = {f: i for i, f in enumerate(FAMILIES)}
FN = {FAM[f] for f in FN_ARG}
FIXED = {FAM[f] for f in ("merge", "size", "remove", "insert", "difference", "combine")}
KINDS = ["grid", "cells", "small", "list"]
KIND = {k: i for i, k in enumerate(KINDS)}
ROLES = [("grid", 0), ("grid", 1), ("cells", 0), ("cells", 1), ("small", 0), ("small", 1), ("list", 0), ("list", 1), ("cells", 9)]
ROLE_KIND = [KIND[k] for k, _ in ROLES]
TRUE = 1 - LO
RMAX = 40
VALIDATION = 30


# ---------------------------------------------------------------- operations and actions -------------------------------------------
def signature(text: str) -> tuple:
    """Slots an operation reads: (grids, selections, small values), from its text."""
    n = []
    for k in ("grid", "cells", "small"):
        found = [int(x) for x in re.findall(rf"<{k}(\d)>", text)]
        n.append(max(found) + 1 if found else 0)
    return tuple(n)


def out_kind(fam: int, op_type: int) -> int:
    f = FAMILIES[fam]
    if f == "A":
        return {0: KIND["cells"], 1: KIND["small"], 2: KIND["grid"]}[op_type]
    if f in ("split", "sfilter", "apply", "remove", "insert", "difference", "combine"):
        return KIND["list"]
    if f in ("argmax", "argmin", "extract", "merge"):
        return KIND["cells"]
    return KIND["small"]


def roles(fam: int, sig: tuple) -> list:
    """Role ids of a step's arguments, in order."""
    g, c, s = sig
    f = FAMILIES[fam]
    if f in ("A", "split"):
        return [0, 1][:g] + [2, 3][:c] + [4, 5][:s]
    if fam in FN:
        return [6] + [0, 1][:g] + [2, 3][: max(0, c - 1)] + [4, 5][:s]
    if f in ("merge", "size"):
        return [6]
    if f in ("remove", "insert"):
        return [6, 8]
    return [6, 7]


def plan_steps(name: str, grid):
    """The steps of a solution program's plan that its returned grid depends on (typed_chain_b.plan_pair without the pair checks)."""
    try:
        plan = Plan(typed_steps.SOURCE["programs"][name], grid)
        if plan.ret is None or plan.kinds.get(plan.ret) != "grid":
            return None
        steps = []
        for e in plan.cone():
            s = {k: e[k] for k in ("op", "var", "src", "src2", "item") if k in e}
            op = plan.operation(e)
            if op is not None:
                s["type"], s["text"], slots = op
                s["slots"] = {k: list(v) for k, v in slots.items()}
            steps.append(s)
        return steps or None
    except (Unsupported, KeyError):
        return None
    except Exception:
        return None


def to_actions(steps: list, index: dict):
    """Steps of a plan as actions {fam, op, args}; None when an operation is not in the index."""
    reg, acts = {"I": 0}, []
    for t, s in enumerate(steps):
        fam = FAM[s["op"]]
        if s["op"] in ("A", "split"):
            key = (s["type"], s["text"])
            if key not in index:
                return None
            args = [reg[u] for k in ("grid", "cells", "small") for u in s["slots"][k]]
            op = index[key]
        elif fam in FN:
            key = (s["type"], s["text"])
            if key not in index:
                return None
            args = [reg[s["src"]]] + [reg[u] for k in ("grid", "cells", "small") for u in s["slots"][k] if u != OBJ]
            op = index[key]
        else:
            args = [reg[s[k]] for k in ("src", "src2", "item") if k in s]
            op = -1
        acts.append({"fam": fam, "op": op, "args": args})
        reg[s["var"]] = t + 1
    return acts


# ---------------------------------------------------------------- the engine ---------------------------------------------------------
class Engine:
    """Runs steps with the frozen step model. A register is (kind id, value): a 16x16 layer, two small tokens, or a list of layers."""

    def __init__(self, model, device, op_type: np.ndarray, sigs: list) -> None:
        self.model, self.device, self.op_type, self.sigs = model, device, op_type, sigs
        self.calls = 0
        self.zero = np.zeros((S, S), dtype=np.uint8)

    @torch.no_grad()
    def call(self, rows: list) -> list:
        """rows: (type, op, grids, masks, smalls, done) -> the type's head argmax per row."""
        out = []
        self.calls += len(rows)
        for s in range(0, len(rows), 4096):
            part = rows[s: s + 4096]
            t = lambda i: torch.from_numpy(np.stack([r[i] for r in part])).to(self.device).long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, lm, ls = self.model(t(2), t(3), t(4), torch.tensor([r[1] for r in part], device=self.device), t(5))
            lg, lm, ls = lg.argmax(-1).view(-1, S, S).cpu().numpy(), lm.argmax(-1).view(-1, S, S).cpu().numpy(), ls.argmax(-1).cpu().numpy()
            for r, row in enumerate(part):
                out.append((lg[r] if row[0] == 2 else lm[r] if row[0] in (0, 3) else ls[r]).astype(np.uint8))
        return out

    def inputs(self, regs, act, obj=None):
        g, c, s = self.sigs[act["op"]]
        grids = np.full((2, S, S), PAD, dtype=np.uint8); masks = np.zeros((2, S, S), dtype=np.uint8); smalls = np.full((2, 2), EMPTY, dtype=np.uint8)
        args = act["args"][1:] if act["fam"] in FN else act["args"]
        need = [("grid", g), ("cells", c - (1 if obj is not None else 0)), ("small", s)]
        i = 0
        for k, n in need:
            for j in range(n):
                kind, value = regs[args[i]]; i += 1
                if kind != KIND[k]:
                    raise ValueError("argument kind")
                (grids if k == "grid" else masks if k == "cells" else smalls)[j] = value
        if obj is not None:
            masks[c - 1] = obj
        return grids, masks, smalls

    def run(self, items: list) -> list:
        """items: (registers, action) -> (kind id, value) or None per item."""
        out = [None] * len(items)
        plain, plain_at, splits, per_obj, per_obj_at = [], [], [], [], []
        for i, (regs, act) in enumerate(items):
            fam = act["fam"]
            try:
                if fam == FAM["A"]:
                    plain.append((int(self.op_type[act["op"]]), act["op"], *self.inputs(regs, act), self.zero)); plain_at.append(i)
                elif fam == FAM["split"]:
                    splits.append((i, act["op"], self.inputs(regs, act)))
                elif fam in FN:
                    kind, objs = regs[act["args"][0]]
                    if kind != KIND["list"]:
                        continue
                    rows = [(int(self.op_type[act["op"]]), act["op"], *self.inputs(regs, act, o), self.zero) for o in objs]
                    per_obj.append((i, act, objs, len(rows))); per_obj_at.extend(rows)
                else:
                    out[i] = self.fixed(regs, act)
            except (ValueError, IndexError):
                out[i] = None
        for i, v in zip(plain_at, self.call(plain)):
            out[i] = (out_kind(FAM["A"], int(self.op_type[items[i][1]["op"]])), v)
        got = self.call(per_obj_at) if per_obj_at else []
        k = 0
        for i, act, objs, n in per_obj:
            out[i] = self.combine(act, objs, got[k: k + n]); k += n
        active = [(i, op, x, np.zeros((S, S), dtype=np.uint8), []) for i, op, x in splits]
        for _ in range(JMAX):
            if not active:
                break
            res = self.call([(3, op, *x, done) for _, op, x, done, _ in active])
            nxt = []
            for (i, op, x, done, objs), m in zip(active, res):
                new = (m != 0) & (done == 0)
                if not new.any():
                    out[i] = (KIND["list"], sorted(objs, key=mask_key))
                    continue
                nxt.append((i, op, x, done | (m != 0).astype(np.uint8), objs + [m]))
            active = nxt
        for i, _, _, _, objs in active:
            out[i] = (KIND["list"], sorted(objs, key=mask_key))
        return out

    def combine(self, act, objs, outs):
        f = FAMILIES[act["fam"]]
        if f == "sfilter":
            return (KIND["list"], [o for o, v in zip(objs, outs) if v[0] == TRUE])
        if f == "apply":
            seen = {}
            for v in outs:
                if v.any():
                    seen.setdefault(v.tobytes(), v)
            return (KIND["list"], sorted(seen.values(), key=mask_key))
        if not objs:
            return None
        if f == "extract":
            hits = [o for o, v in zip(objs, outs) if v[0] == TRUE]
            return (KIND["cells"], hits[0]) if hits else None
        scores = [int(v[0]) for v in outs]
        best = max(scores) if f in ("argmax", "valmax") else min(scores)
        if f in ("argmax", "argmin"):
            return (KIND["cells"], objs[scores.index(best)])
        return (KIND["small"], np.array([best, EMPTY], dtype=np.uint8))

    def fixed(self, regs, act):
        f = FAMILIES[act["fam"]]
        kind, lst = regs[act["args"][0]]
        if kind != KIND["list"]:
            return None
        if f == "merge":
            out = self.zero.copy()
            for a in lst:
                out = np.where(out == 0, a, out)
            return (KIND["cells"], out)
        if f == "size":
            return (KIND["small"], np.array([len(lst) - LO, EMPTY], dtype=np.uint8)) if len(lst) <= 31 else None
        k2, other = regs[act["args"][1]]
        if f in ("remove", "insert"):
            if k2 != KIND["cells"]:
                return None
            kept = [o for o in lst if not np.array_equal(o, other)]
            return (KIND["list"], kept if f == "remove" else sorted(kept + [other], key=mask_key))
        if k2 != KIND["list"]:
            return None
        bb = {o.tobytes() for o in other}
        if f == "difference":
            return (KIND["list"], [o for o in lst if o.tobytes() not in bb])
        return (KIND["list"], sorted({o.tobytes(): o for o in lst + other}.values(), key=mask_key))


def same_value(a, b) -> bool:
    if a is None or b is None or a[0] != b[0]:
        return False
    if a[0] == KIND["list"]:
        return len(a[1]) == len(b[1]) and all(np.array_equal(x, y) for x, y in zip(a[1], b[1]))
    return np.array_equal(a[1], b[1])


def digest(v) -> int:
    """A hash that is equal exactly when same_value is true (same kind, same arrays)."""
    if v[0] == KIND["list"]:
        return hash((v[0], len(v[1])) + tuple((x.shape, x.dtype.str, x.tobytes()) for x in v[1]))
    x = np.asarray(v[1])
    return hash((v[0], x.shape, x.dtype.str, x.tobytes()))


# ---------------------------------------------------------------- the programmer -----------------------------------------------------
class Block(nn.Module):
    """Pre-norm attention with 2D RoPE on the first S*S tokens and a key padding mask."""

    def __init__(self, d: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.h, self.hd, self.p = heads, d // heads, dropout
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        cos, sin = rope_2d(S, self.hd)
        self.register_buffer("cos", cos, persistent=False); self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, keep):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        g = S * S
        q = torch.cat([apply_rope(q[:, :, :g], self.cos, self.sin), q[:, :, g:]], dim=2)
        k = torch.cat([apply_rope(k[:, :, :g], self.cos, self.sin), k[:, :, g:]], dim=2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :], dropout_p=self.p if self.training else 0.0)
        x = x + F.dropout(self.proj(a.transpose(1, 2).reshape(b, n, d)), self.p, self.training)
        return x + F.dropout(self.ff(self.n2(x)), self.p, self.training)


class EffectNet(nn.Module):
    """Reads probes (ops, P, ...): the bound input grid and selection layers, the output layer by kind, input and output small tokens,
    and pools them into one vector an operation."""

    def __init__(self, d: int, ch: int = 32) -> None:
        super().__init__()
        self.in_grid, self.in_cells = nn.Embedding(12, ch), nn.Embedding(12, ch)
        self.out_layer = nn.ModuleList([nn.Embedding(12, ch) for _ in range(4)])
        self.conv = nn.Sequential(nn.Conv2d(3 * ch, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.small_in, self.small_out = nn.Embedding(49, 64), nn.Embedding(49, 64)
        self.kind = nn.Embedding(5, 128)
        self.out = nn.Sequential(nn.Linear(128, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, t: dict):
        ops, P = t["in_grid"].shape[:2]
        g, c, o = t["in_grid"].long().flatten(0, 1), t["in_cells"].long().flatten(0, 1), t["out_layer"].long().flatten(0, 1)
        k = t["out_kind"].long().flatten()
        ol = torch.zeros(len(o), S, S, self.in_grid.embedding_dim, device=o.device, dtype=self.in_grid.weight.dtype)
        for kk in range(4):
            ol = ol + self.out_layer[kk](o) * (k == kk)[:, None, None, None]
        x = torch.cat([self.in_grid(g), self.in_cells(c), ol], dim=-1).permute(0, 3, 1, 2)
        h = self.conv(x)
        pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=-1)                         # (ops*P, 128)
        pooled = pooled + torch.cat([self.small_in(t["in_small"].long().flatten(0, 1)).sum(1), self.small_out(t["out_small"].long().flatten(0, 1)).sum(1)], dim=-1)
        pooled = pooled + self.kind(torch.where(t["valid"].flatten(), k, torch.full_like(k, 4)))
        v = self.out(pooled).view(ops, P, -1)
        w = t["valid"].float()[..., None]
        return (v * w).sum(1) / w.sum(1).clamp(min=1)


class Programmer(nn.Module):
    def __init__(self, ops: int, d: int = 256, layers: int = 4, heads: int = 8, dropout: float = 0.0, effects: dict | None = None,
                 reg_pos: bool = False) -> None:
        super().__init__()
        self.ops = ops
        # reg_pos: a register token also reads where its layer is, the mean of a learned vector per cell over the cells it occupies
        # (a selection's or list's chosen cells, a grid's extent). Without it a register token is the mean of its cells' colour
        # vectors, the same wherever the object lies, and only the latest grid and selection are read with positions.
        self.reg_pos = nn.Embedding(S * S, d) if reg_pos else None
        # effects (op_probes): an operation is scored by what it does, not by its index: a small network reads every operation's
        # probe inputs and outputs (ops_probes) into one vector, and the score is the programmer's query against that vector
        self.effects = None
        if effects is not None:
            self.effects = {k: torch.as_tensor(v) for k, v in effects.items()}
            self.effect_net = EffectNet(d)
            self.effect_query = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
            self._effect_cache = None
        self.cell = nn.ModuleList([nn.Embedding(12, d) for _ in range(4)])          # input, latest grid, latest selection, target
        self.layer = nn.ModuleList([nn.Embedding(12, d) for _ in range(4)])         # a register's layer, by kind
        self.kind = nn.Embedding(4, d)
        self.maker = nn.Embedding(ops + len(FAMILIES) + 1, d)                       # operation, or family of a fixed step, or the input
        self.small = nn.Embedding(49, d)
        self.count = nn.Embedding(JMAX + 2, d)
        self.place = nn.Embedding(RMAX, d)
        self.special = nn.Parameter(torch.randn(2, d) * 0.02)                       # summary, register marker
        self.z_ctx = nn.Parameter(torch.zeros(1, d))                                # the empty condition slot
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.fam_head = nn.Linear(d, len(FAMILIES))
        self.fam_emb = nn.Embedding(len(FAMILIES), d)
        self.op_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, ops))
        self.op_emb = nn.Embedding(ops + 1, d)
        self.role_emb = nn.Embedding(len(ROLES), d)
        self.query = nn.Sequential(nn.Linear(5 * d, d), nn.GELU(), nn.Linear(d, d))
        self.key = nn.Linear(d, d)

    def encode(self, st: dict):
        """st: cells (B,D,4,S,S), r_kind (B,D,R), r_maker, r_layer (B,D,R,S,S), r_small (B,D,R,2), r_count, r_keep (B,R), d_keep (B,D)
        -> summary (B,d), registers (B,R,d)."""
        b, dm, _, _, _ = st["cells"].shape
        r = st["r_kind"].shape[2]
        cells = sum(self.cell[i](st["cells"][:, :, i].flatten(2)) for i in range(4))                     # (B,D,S*S,d)
        lay = torch.zeros(b, dm, r, cells.shape[-1], device=cells.device, dtype=cells.dtype)
        for k in range(4):
            e = self.layer[k](st["r_layer"].flatten(3)).mean(dim=3)                                      # (B,D,R,d)
            lay = lay + e * (st["r_kind"] == k).unsqueeze(-1)
        if self.reg_pos is not None:
            flat = st["r_layer"].flatten(3)                                                              # (B,D,R,S*S)
            occ = torch.where((st["r_kind"] == KIND["grid"]).unsqueeze(-1), flat != PAD, flat != 0).to(lay.dtype)
            lay = lay + (occ @ self.reg_pos.weight.to(lay.dtype)) / occ.sum(-1, keepdim=True).clamp(min=1)
        regs = (self.kind(st["r_kind"]) + self.maker(st["r_maker"]) + lay + self.small(st["r_small"]).sum(3) + self.count(st["r_count"])
                + self.place(torch.arange(r, device=cells.device)) + self.special[1])
        head = torch.cat([self.special[0].expand(b, dm, 1, -1), self.z_ctx.expand(b, dm, 1, -1)], dim=2)
        x = torch.cat([cells, head, regs], dim=2).flatten(0, 1)                                          # (B*D, S*S+2+R, d)
        keep = torch.cat([torch.ones(b, S * S + 2, dtype=torch.bool, device=cells.device), st["r_keep"]], dim=1)
        keep = keep[:, None].expand(-1, dm, -1).flatten(0, 1)
        for blk in self.blocks:
            x = blk(x, keep)
        x = self.norm(x).view(b, dm, -1, x.shape[-1])
        w = st["d_keep"].float()[:, :, None]
        summary = (x[:, :, S * S] * w).sum(1) / w.sum(1)
        regs = (x[:, :, S * S + 2:] * w[..., None]).sum(1) / w.sum(1)[..., None]
        return summary, regs

    def families(self, summary):
        return self.fam_head(summary)

    def effect_table(self, use_cache: bool = False):
        """(ops, d): every operation's vector from its probes; cached while the network does not learn."""
        if use_cache and self._effect_cache is not None:
            return self._effect_cache
        dev = self.fam_emb.weight.device
        if getattr(self, "_eff_dev", None) is None or next(iter(self._eff_dev.values())).device != dev:
            self._eff_dev = {k: v.to(dev) for k, v in self.effects.items()}
        t = self._eff_dev
        table = self.effect_net(t)
        if use_cache:
            self._effect_cache = table.detach()
        return table

    def operations(self, summary, fam):
        if self.effects is not None:
            q = self.effect_query(torch.cat([summary, self.fam_emb(fam)], dim=-1))
            table = self.effect_table(use_cache=not self.training)
            return q @ table.to(q.dtype).T / math.sqrt(q.shape[-1])
        return self.op_head(torch.cat([summary, self.fam_emb(fam)], dim=-1))

    def pointer(self, summary, regs, fam, op, role, chosen):
        """chosen (B,d): sum of the register tokens already chosen. -> logits over registers (B,R)."""
        q = self.query(torch.cat([summary, self.fam_emb(fam), self.op_emb(op.clamp(min=0).masked_fill(op < 0, self.ops)), self.role_emb(role), chosen], dim=-1))
        return torch.einsum("bd,brd->br", q, self.key(regs)) / math.sqrt(q.shape[-1])


def load_programmer(saved: dict, device) -> Programmer:
    """A saved programmer (programmer.pt contents) rebuilt with the options it was trained with, in eval mode."""
    effects = dict(np.load(saved["effects_path"])) if saved.get("effects_path") else None
    model = Programmer(saved["ops"], saved["d"], saved["layers"], effects=effects, reg_pos=saved.get("reg_pos", False)).to(device)
    model.load_state_dict(saved["state"]); model.eval()
    return model


def state_arrays(regs_by_demo: list, inputs: list, targets: list, makers: list) -> dict:
    """One program state on D demonstrations as arrays (no batch axis). regs_by_demo[d] is the register list; makers[r] the maker id."""
    dm, r = len(regs_by_demo), len(regs_by_demo[0])
    out = {"cells": np.zeros((dm, 4, S, S), dtype=np.uint8), "r_kind": np.zeros((dm, RMAX), dtype=np.int64), "r_maker": np.zeros((dm, RMAX), dtype=np.int64),
           "r_layer": np.zeros((dm, RMAX, S, S), dtype=np.uint8), "r_small": np.full((dm, RMAX, 2), EMPTY, dtype=np.int64), "r_count": np.zeros((dm, RMAX), dtype=np.int64)}
    for d, regs in enumerate(regs_by_demo):
        last_g, last_c = inputs[d], np.zeros((S, S), dtype=np.uint8)
        for j, (kind, v) in enumerate(regs[:RMAX]):
            out["r_kind"][d, j], out["r_maker"][d, j] = kind, makers[j]
            if kind == KIND["grid"]:
                out["r_layer"][d, j] = v; last_g = v
            elif kind == KIND["cells"]:
                out["r_layer"][d, j] = v; last_c = v
            elif kind == KIND["small"]:
                out["r_small"][d, j] = v
            else:
                u = np.zeros((S, S), dtype=np.uint8)
                for a in v:
                    u = np.where(u == 0, a, u)
                out["r_layer"][d, j] = u; out["r_count"][d, j] = min(len(v), JMAX + 1)
        out["cells"][d] = np.stack([inputs[d], last_g, last_c, targets[d]])
    out["r_keep"] = np.arange(RMAX) < r
    return out


def batch_states(states: list, device) -> dict:
    dm = max(s["cells"].shape[0] for s in states)
    out = {}
    for k in ("cells", "r_kind", "r_maker", "r_layer", "r_small", "r_count"):
        arrs = []
        for s in states:
            a = s[k]
            if a.shape[0] < dm:
                a = np.concatenate([a, np.repeat(a[:1], dm - a.shape[0], axis=0)])
            arrs.append(a)
        out[k] = torch.from_numpy(np.stack(arrs)).to(device).long()
    out["r_keep"] = torch.from_numpy(np.stack([s["r_keep"] for s in states])).to(device)
    out["d_keep"] = torch.from_numpy(np.stack([np.arange(dm) < s["cells"].shape[0] for s in states])).to(device)
    return out


# ---------------------------------------------------------------- episodes -----------------------------------------------------------
def load_programs(dsl: Path) -> None:
    text = (dsl / "verifiers.py").read_text()
    typed_steps.SOURCE["dsl"] = (dsl / "dsl.py").read_text()
    typed_steps.SOURCE["programs"] = {node.name[7:]: ast.get_source_segment(text, node) for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_")}


def plan_job(job):
    """An example planned as typed_chain_b.plan_pair plans an ARC pair: only plans whose every value fits the encoding."""
    import typed_chain_b
    t, i, grid, out = job
    p = typed_chain_b.plan_pair((t, "demo", i, grid, out))
    return i, (p[4] if p[3] == "ok" else None), p[3]


def op_index(steps_file: Path):
    with np.load(steps_file) as f:
        ops = [str(o) for o in f["ops"]]
        op_type = f["op_type"].astype(np.int64)
        tasks_of = defaultdict(set)
        for o, t in zip(f["op"], f["task"]):
            tasks_of[int(o)].add(int(t))
        names = [str(n) for n in f["names"]]
    index = {(int(ty), o): k for k, (ty, o) in enumerate(zip(op_type, ops))}
    return ops, op_type, index, tasks_of, names


def validation_tasks(steps_file: Path, processes: int) -> list:
    """30 of the ARC training tasks that Phase B encodes (scripts/arc/typed_chain_b.py), drawn with a fixed seed."""
    import typed_chain_b
    with np.load("data/arc/arc_training_30.npz") as f:
        arc = {k: f[k] for k in f.files}
    names = [str(n) for n in arc["names"]]
    typed_steps.SOURCE["name_of"] = names
    _, _, index, _, _ = op_index(steps_file)

    def as_tuple(a):
        return tuple(tuple(int(c) for c in r if c != PAD) for r in a if (r != PAD).any())

    jobs = [(int(t), k, i, as_tuple(arc[f"{k}_inputs"][i]), as_tuple(arc[f"{k}_outputs"][i]))
            for k in ("demo", "test") for i, t in enumerate(arc[f"{k}_task"]) if names[int(t)] in typed_steps.SOURCE["programs"]]
    with Pool(processes) as pool:
        pairs = pool.map(typed_chain_b.plan_pair, jobs, chunksize=2)
    total, ok = Counter(p[0] for p in pairs), Counter()
    for p in pairs:
        if p[3] == "ok" and all("text" not in s or (s["type"], s["text"]) in index for s in p[4]):
            ok[p[0]] += 1
    encodable = sorted(names[t] for t in total if ok[t] == total[t])
    return sorted(random.Random(0).sample(encodable, VALIDATION)), encodable


def episodes(args) -> None:
    load_programs(args.dsl)
    typed_steps.SOURCE["load_constants"] = args.load_constants      # plans read numeric and direction constants as registers (typed_plan)
    held, encodable = validation_tasks(args.steps, args.processes)
    _, _, index, _, _ = op_index(args.steps)
    with np.load(args.train) as f:
        inputs, outputs, shapes, task, names = f["inputs"], f["outputs"], f["shapes"], f["task"], [str(n) for n in f["names"]]
    jobs, meta = [], {}
    for t, name in enumerate(names):
        if name not in typed_steps.SOURCE["programs"] or name in held:
            continue
        picked = [i for i in np.flatnonzero(task == t) if max(shapes[i]) <= S][: args.per_task]
        for i in picked:
            h, w = int(shapes[i][0]), int(shapes[i][1])
            out = outputs[i, : int(shapes[i][2]), : int(shapes[i][3])]
            if out.shape[0] > S or out.shape[1] > S:
                continue
            jobs.append((t, int(i), tuple(tuple(int(c) for c in r) for r in inputs[i, :h, :w]), tuple(tuple(int(c) for c in r) for r in out)))
            meta[int(i)] = (name, inputs[i, :h, :w], out)
    typed_steps.SOURCE["name_of"] = names
    with Pool(args.processes) as pool:
        planned = pool.map(plan_job, jobs, chunksize=8)
    print("plans by status", dict(Counter(st.split(":")[0] for _, _, st in planned).most_common(6)), flush=True)
    groups = defaultdict(list)
    for i, steps, _ in planned:
        if steps is None:
            continue
        acts = to_actions(steps, index)
        if acts is None:
            continue
        name, x, y = meta[i]
        gx, gy = grid_array(tuple(map(tuple, x.tolist()))), grid_array(tuple(map(tuple, y.tolist())))
        if gx is None or gy is None:
            continue
        groups[(name, json.dumps(acts))].append((gx, gy))
    rng = random.Random(1)
    eps = []
    for (name, key), xs in groups.items():
        rng.shuffle(xs)
        for s in range(0, len(xs) - args.demos + 1, args.demos):
            part = xs[s: s + args.demos]
            eps.append({"task": name, "actions": json.loads(key), "inputs": np.stack([a for a, _ in part]), "outputs": np.stack([b for _, b in part])})
    lengths = Counter(len(e["actions"]) for e in eps)
    print(f"validation tasks {len(held)} of {len(encodable)} encodable; examples planned {len(planned)}, programs kept {sum(len(v) for v in groups.values())}; "
          f"episodes {len(eps)} from {len({e['task'] for e in eps})} tasks; steps {sum(len(e['actions']) for e in eps)}; lengths {sorted(lengths.items())[:16]}")
    with open(args.out, "wb") as f:
        pickle.dump({"episodes": eps, "validation": held, "encodable": encodable, "steps_file": str(args.steps)}, f)


# ---------------------------------------------------------------- training -----------------------------------------------------------
def load_engine(executor_run: Path, steps_file: Path, device):
    from typed_executor import build
    ops, op_type, index, tasks_of, _ = op_index(steps_file)
    saved = torch.load(executor_run / "executor.pt", map_location=device)
    model = build(saved).to(device); model.load_state_dict(saved["state"]); model.eval()
    sigs = [signature(o) for o in ops]
    return Engine(model, device, op_type, sigs), ops, op_type, index, tasks_of


def maker_ids(acts: list, n_ops: int) -> list:
    return [n_ops + len(FAMILIES)] + [a["op"] if a["op"] >= 0 else n_ops + a["fam"] for a in acts]


def run_program(engine: Engine, acts: list, inputs: list) -> list:
    """Registers after every step on every input: regs[d] grows by one per step; a failed step leaves None."""
    regs = [[(KIND["grid"], x)] for x in inputs]
    for a in acts:
        vals = engine.run([(r, a) for r in regs])
        for r, v in zip(regs, vals):
            r.append(v if v is not None else (KIND["grid"], np.full((S, S), PAD, dtype=np.uint8)))
    return regs


def run_waves(engine: Engine, eps: list) -> list:
    """Registers of every episode under the frozen step model, steps of all episodes run together."""
    regs = [[[(KIND["grid"], x)] for x in e["inputs"]] for e in eps]
    for t in range(max(len(e["actions"]) for e in eps)):
        items, where = [], []
        for k, e in enumerate(eps):
            if t < len(e["actions"]):
                for d in range(len(e["inputs"])):
                    items.append((regs[k][d], e["actions"][t])); where.append((k, d))
        for (k, d), v in zip(where, engine.run(items)):
            regs[k][d].append(v if v is not None else (KIND["grid"], np.full((S, S), PAD, dtype=np.uint8)))
    return regs


def train(args) -> None:
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda")
    parts = [pickle.load(open(path, "rb")) for path in args.episodes]
    data = parts[0]
    engine, ops, op_type, index, tasks_of = load_engine(args.executor, Path(data["steps_file"]), device)
    eps = [e for part in parts for e in part["episodes"]]
    long = sum(1 for e in eps if len(e["actions"]) + 1 > RMAX)
    eps = [e for e in eps if len(e["actions"]) + 1 <= RMAX]      # a register past RMAX has no place token (plans with constants can be longer)
    if long:
        print(f"episodes longer than {RMAX - 1} steps left out: {long}", flush=True)
    if any(part["validation"] != data["validation"] for part in parts):
        raise ValueError("episode files hold out different validation tasks")
    t0 = time.time()
    regs = run_waves(engine, eps)
    print(f"episodes {len(eps)} run by the step model in {time.time() - t0:.0f} s, executor calls {engine.calls}", flush=True)
    samples = [(k, t) for k, e in enumerate(eps) for t in range(len(e["actions"]))]
    compat = defaultdict(set)
    for e in eps:
        for a in e["actions"]:
            if a["op"] >= 0:
                compat[a["fam"]].add(a["op"])
    sigs = [signature(o) for o in ops]
    effects = dict(np.load(args.effects)) if args.effects else None
    model = Programmer(len(ops), args.d, args.layers, dropout=args.dropout, effects=effects, reg_pos=args.reg_pos).to(device)
    if args.init:
        missing, unexpected = model.load_state_dict(torch.load(args.init, map_location=device)["state"], strict=False)
        if unexpected or any(not k.startswith("reg_pos") for k in missing):
            raise ValueError(f"init does not match: missing {missing}, unexpected {unexpected}")
        print(f"from {args.init}" + (f", new {missing}" if missing else ""), flush=True)
    weights = np.array([args.long_weight if len(eps[k]["actions"]) >= args.long_from else 1.0 for k, _ in samples])
    weights = weights / weights.sum()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warm = max(1, args.iters // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.iters))))
    fam_ops = family_rule(op_type, sigs, device)                  # the same rule the search uses
    print(f"samples {len(samples)}; parameters {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for it in range(args.iters):
        batch = [samples[i] for i in np.random.choice(len(samples), size=args.batch, p=weights)]
        states, fam, op, arg_rows = [], [], [], []
        for k, t in batch:
            e = eps[k]
            states.append(state_arrays([r[: t + 1] for r in regs[k]], list(e["inputs"]), list(e["outputs"]), maker_ids(e["actions"][:t], len(ops))))
            a = e["actions"][t]
            fam.append(a["fam"]); op.append(a["op"])
            sig = sigs[a["op"]] if a["op"] >= 0 else (0, 0, 0)
            arg_rows.append(list(zip(roles(a["fam"], sig), a["args"])))
        st = batch_states(states, device)
        fam_t, op_t = torch.tensor(fam, device=device), torch.tensor(op, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            summary, rtok = model.encode(st)
            loss_f = F.cross_entropy(model.families(summary).float(), fam_t)
            has_op = op_t >= 0
            ol = model.operations(summary, fam_t).float().masked_fill(~fam_ops[fam_t], -1e4)
            loss_o = F.cross_entropy(ol[has_op], op_t[has_op]) if has_op.any() else torch.zeros((), device=device)
            chosen = torch.zeros_like(summary)
            loss_p, n_p, right_p = 0.0, 0, []
            rkind = st["r_kind"][:, 0]
            for pos in range(max(len(r) for r in arg_rows)):
                live = [i for i, r in enumerate(arg_rows) if pos < len(r)]
                if not live:
                    break
                li = torch.tensor(live, device=device)
                role = torch.tensor([arg_rows[i][pos][0] for i in live], device=device)
                gold = torch.tensor([arg_rows[i][pos][1] for i in live], device=device)
                pl = model.pointer(summary[li], rtok[li], fam_t[li], op_t[li], role, chosen[li]).float()
                ok = st["r_keep"][li] & (rkind[li] == torch.tensor(ROLE_KIND, device=device)[role][:, None])
                pl = pl.masked_fill(~ok, -1e4)
                loss_p = loss_p + F.cross_entropy(pl, gold, reduction="sum"); n_p += len(live)
                right_p.append((pl.argmax(-1) == gold).float())
                chosen = chosen.index_add(0, li, rtok[li, gold].to(chosen.dtype))
            loss = loss_f + loss_o + loss_p / max(1, n_p)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if args.save_every and (it + 1) % args.save_every == 0 and it + 1 < args.iters:
            part = args.out / f"step{it + 1}"; part.mkdir(parents=True, exist_ok=True)
            torch.save({"state": model.state_dict(), "ops": len(ops), "d": args.d, "layers": args.layers, "compat": {int(k): sorted(v) for k, v in compat.items()},
                        "validation": data["validation"], "steps_file": data["steps_file"], "effects_path": str(args.effects) if args.effects else None,
                "reg_pos": args.reg_pos}, part / "programmer.pt")
        if it % 500 == 0 or it == args.iters - 1:
            with torch.no_grad():
                fr = float((model.families(summary).argmax(-1) == fam_t).float().mean())
                orr = float((ol.argmax(-1)[has_op] == op_t[has_op]).float().mean()) if has_op.any() else 1.0
            print(json.dumps({"iter": it, "loss": round(float(loss), 4), "family right": round(fr, 3), "operation right": round(orr, 3),
                              "pointer right": round(float(torch.cat(right_p).mean()), 3) if right_p else None, "seconds": round(time.time() - start)}), flush=True)
    torch.save({"state": model.state_dict(), "ops": len(ops), "d": args.d, "layers": args.layers, "compat": {int(k): sorted(v) for k, v in compat.items()},
                "validation": data["validation"], "steps_file": data["steps_file"], "effects_path": str(args.effects) if args.effects else None,
                "reg_pos": args.reg_pos}, args.out / "programmer.pt")


# ---------------------------------------------------------------- dreams -------------------------------------------------------------
def cone(acts: list) -> list | None:
    """The steps the last register depends on, with registers renumbered; None when the last step does not make a grid."""
    need, todo = set(), [len(acts)]
    while todo:
        r = todo.pop()
        if r == 0 or r in need:
            continue
        need.add(r)
        todo.extend(acts[r - 1]["args"])
    keep = sorted(need)
    new = {0: 0, **{r: i + 1 for i, r in enumerate(keep)}}
    return [{"fam": acts[r - 1]["fam"], "op": acts[r - 1]["op"], "args": [new[a] for a in acts[r - 1]["args"]]} for r in keep]


def kinds_after(acts: list, op_type) -> list:
    """Register kinds of a program: the input grid, then what each step makes."""
    ks = [KIND["grid"]]
    for a in acts:
        ks.append(out_kind(a["fam"], int(op_type[a["op"]]) if a["op"] >= 0 else 0))
    return ks


def splice(a: list, b: list, op_type, sigs, rng) -> list | None:
    """The first i steps of program a, then the steps of b from j on; b's reads of its own earlier registers go to the latest register
    of the same kind in a's part."""
    i, j = rng.randint(1, len(a)), rng.randint(1, len(b) - 1) if len(b) > 1 else 0
    head = a[:i]
    ka, kb = kinds_after(head, op_type), kinds_after(b, op_type)
    out = list(head)
    for step in b[j:]:
        args = []
        for r in step["args"]:
            if r > j:
                args.append(r - j + i)
            else:
                same = [x for x in range(len(ka)) if ka[x] == kb[r]]
                if not same:
                    return None
                args.append(same[-1])
        out.append({"fam": step["fam"], "op": step["op"], "args": args})
    return out


def random_program(fam_freq, op_freq, op_type, sigs, length: int, rng) -> list | None:
    """Families and operations drawn by their frequency in the plans; every slot reads a random register of its kind."""
    acts, ks = [], [KIND["grid"]]
    for t in range(length):
        for _ in range(20):
            fam = rng.choices(list(fam_freq), weights=list(fam_freq.values()))[0]
            if fam in FIXED:
                op = -1; sig = (0, 0, 0)
            else:
                if not op_freq[fam]:
                    continue
                op = rng.choices(list(op_freq[fam]), weights=list(op_freq[fam].values()))[0]; sig = sigs[op]
            rs = roles(fam, sig)
            args = []
            for role in rs:
                cand = [x for x in range(len(ks)) if ks[x] == ROLE_KIND[role]]
                if not cand:
                    break
                args.append(rng.choice(cand[-3:]))         # mostly the recent registers, as plans do
            if len(args) == len(rs):
                acts.append({"fam": fam, "op": op, "args": args}); ks.append(out_kind(fam, int(op_type[op]) if op >= 0 else 0))
                break
        else:
            return None
    while acts and ks[-1] != KIND["grid"]:
        acts.pop(); ks.pop()
    return acts or None


def dreams(args) -> None:
    rng = random.Random(args.seed)
    device = torch.device("cuda")
    data = pickle.load(open(args.episodes, "rb"))
    engine, ops, op_type, index, tasks_of = load_engine(args.executor, Path(data["steps_file"]), device)
    sigs = [signature(o) for o in ops]
    eps = data["episodes"]
    fam_freq, op_freq = Counter(), defaultdict(Counter)
    for e in eps:
        for a in e["actions"]:
            fam_freq[a["fam"]] += 1
            if a["op"] >= 0:
                op_freq[a["fam"]][a["op"]] += 1
    if args.op_weight == "sqrt":
        # every operation the family rule allows, except those only validation tasks have, weighted by the square root of its rows in the
        # step model's data: rare shared operations come up in dreams although the plans that use them were not planned into episodes
        with np.load(data["steps_file"]) as f:
            rows = np.bincount(f["op"], minlength=len(ops))
            rnames = [str(n) for n in f["names"]]
        held_ids = {rnames.index(n) for n in data["validation"] if n in rnames}
        rule = family_rule(op_type, sigs, torch.device("cpu")).numpy()
        op_freq = defaultdict(Counter)
        for fam in range(len(FAMILIES)):
            for o in np.flatnonzero(rule[fam]):
                if tasks_of[int(o)] and not tasks_of[int(o)] <= held_ids:
                    op_freq[fam][int(o)] = math.sqrt(rows[o])
    pools = [{"inputs": e["inputs"]} for e in eps]
    if args.inputs_from != "episodes":
        # test-time inputs: the grids of the named split's tasks (demonstration and test inputs, never an output), each task's set of
        # inputs as one dream's inputs; the programs are still drawn from the training plans and the operation weights
        with np.load(args.arc) as f:
            arc = {k: f[k] for k in f.files}
        names = [str(n) for n in arc["names"]]
        wanted = data["validation"] if args.inputs_from == "validation" else [n for n in (args.tasks or [])]
        pools = []
        for n in wanted:
            t = names.index(n)
            grids = np.concatenate([arc["demo_inputs"][arc["demo_task"] == t], arc["test_inputs"][arc["test_task"] == t]])[:, :S, :S]
            pools.append({"inputs": np.ascontiguousarray(grids.astype(np.uint8))})
    progs = []
    while len(progs) < args.n * 3:
        if rng.random() < args.splice_share:
            p = splice(rng.choice(eps)["actions"], rng.choice(eps)["actions"], op_type, sigs, rng)
        else:
            p = random_program(fam_freq, op_freq, op_type, sigs, rng.randint(1, args.max_len), rng)
        if p is None:
            continue
        p = cone(p)
        if p and len(p) <= 16:
            progs.append((p, rng.choice(pools)))
    t0 = time.time()
    batch = [{"actions": p, "inputs": e["inputs"]} for p, e in progs]
    regs = run_waves(engine, batch)
    kept, why = [], Counter()
    for (p, e), rg in zip(progs, regs):
        last = [r[-1] for r in rg]
        if any(v[0] != KIND["grid"] for v in last):
            why["last value is not a grid"] += 1; continue
        if any(not (r[-1][1] != PAD).any() for r in rg):
            why["empty grid"] += 1; continue
        if all(np.array_equal(v[1], x) for v, x in zip(last, e["inputs"])):
            why["output is the input"] += 1; continue
        if all(np.array_equal(last[0][1], v[1]) for v in last[1:]):
            why["same output for every input"] += 1; continue
        if any(all(any(same_value(r[t], r[u]) for u in range(t)) for r in rg) for t in range(1, len(p) + 1)):
            why["a step remakes a value"] += 1; continue
        kept.append({"task": "dream", "actions": p, "inputs": e["inputs"], "outputs": np.stack([v[1] for v in last])})
        if len(kept) == args.n:
            break
    lengths = Counter(len(k["actions"]) for k in kept)
    print(f"dreams {len(kept)} kept of {len(progs)} run in {time.time() - t0:.0f} s; dropped {dict(why)}; lengths {sorted(lengths.items())}", flush=True)
    with open(args.out, "wb") as f:
        pickle.dump({"episodes": kept, "validation": data["validation"], "encodable": data["encodable"], "steps_file": data["steps_file"]}, f)


# ---------------------------------------------------------------- operation probes -------------------------------------------------
def probes(args) -> None:
    """Every operation run on up to P probe states drawn from training episodes (registers bound to the latest of each kind), with the
    frozen step model; the inputs and outputs are what Programmer(effects=...) reads to score operations by their effect."""
    rng = random.Random(args.seed)
    device = torch.device("cuda")
    data = pickle.load(open(args.episodes, "rb"))
    engine, ops, op_type, index, tasks_of = load_engine(args.executor, Path(data["steps_file"]), device)
    sigs = [signature(o) for o in ops]
    eps = data["episodes"]
    pick = rng.sample(range(len(eps)), min(args.states, len(eps)))
    regs = run_waves(engine, [eps[k] for k in pick])
    states = [r[0][: t + 1] for r, k in zip(regs, pick) for t in range(len(eps[k]["actions"]) + 1)]
    rng.shuffle(states)
    P = args.per_op
    items, where = [], []
    for o in range(len(ops)):
        g, c, sm = sigs[o]
        fam = FAM["split"] if int(op_type[o]) == 3 else FAM["A"]
        found = 0
        for st in states:
            byk = {k: [j for j in range(len(st) - 1, -1, -1) if st[j][0] == k] for k in range(4)}
            if len(byk[KIND["grid"]]) < g or len(byk[KIND["cells"]]) < c or len(byk[KIND["small"]]) < sm:
                continue
            args_ = byk[KIND["grid"]][:g] + byk[KIND["cells"]][:c] + byk[KIND["small"]][:sm]
            items.append((st, {"fam": fam, "op": o, "args": args_})); where.append((o, found, st, args_))
            found += 1
            if found == P:
                break
    vals = engine.run(items)
    arr = {"in_grid": np.full((len(ops), P, S, S), PAD, dtype=np.uint8), "in_cells": np.zeros((len(ops), P, S, S), dtype=np.uint8),
           "in_small": np.full((len(ops), P, 4), EMPTY, dtype=np.uint8), "out_layer": np.zeros((len(ops), P, S, S), dtype=np.uint8),
           "out_small": np.full((len(ops), P, 2), EMPTY, dtype=np.uint8), "out_kind": np.zeros((len(ops), P), dtype=np.uint8),
           "valid": np.zeros((len(ops), P), dtype=bool)}
    for (o, j, st, a), v in zip(where, vals):
        if v is None:
            continue
        g, c, sm = sigs[o]
        if g:
            arr["in_grid"][o, j] = st[a[0]][1]
        if c:
            arr["in_cells"][o, j] = st[a[g]][1]
        for q in range(sm):
            arr["in_small"][o, j, 2 * q: 2 * q + 2] = st[a[g + c + q]][1]
        k, val = v
        arr["out_kind"][o, j] = k
        if k == KIND["small"]:
            arr["out_small"][o, j] = val
        elif k == KIND["list"]:
            u = np.zeros((S, S), dtype=np.uint8)
            for m in val:
                u = np.where(u == 0, m, u)
            arr["out_layer"][o, j] = u
        else:
            arr["out_layer"][o, j] = val
        arr["valid"][o, j] = True
    np.savez_compressed(args.out, **arr)
    n = arr["valid"].sum(1)
    print(f"operations {len(ops)}: probes a operation median {int(np.median(n))}, with none {int((n == 0).sum())}; executor calls {engine.calls}")


# ---------------------------------------------------------------- search -------------------------------------------------------------
@torch.no_grad()
def grid_distance(regs_by_demo, targets) -> float:
    """Mean over demonstrations of the share of cells, inside the latest grid or the target, where the latest grid differs from the target."""
    total = 0.0
    for regs, (_, y) in zip(regs_by_demo, targets):
        g = next(v for k, v in reversed(regs) if k == KIND["grid"])
        there = (g != PAD) | (y != PAD)
        total += float(((g != y) & there).sum()) / max(1, int(there.sum()))
    return total / len(targets)


def think(model, engine, demo_in, demo_out, allowed, fam_ops, sigs, n_ops, width=16, budget=1024, max_len=14, k_fam=3, k_op=6, k_arg=2, expand=4,
          exhaustive=False, progress_share=0.0, max_exec=20000, value=None, value_share=0.0, exh_k_arg=1, dedup=False, op_bonus=None):
    """Policy-only beam. Returns (actions or None, nodes run, executor calls).
    exhaustive: every allowed operation of each chosen family is run (registers bound by the pointer's first choice), not the
    programmer's k_op best, and every child is checked against the demonstrations; the node budget is not applied, max_exec caps the
    children of one depth. progress_share: that share of the beam keeps the children whose latest grid is nearest the target cell by
    cell (grid_distance), the rest the children with the best programmer score. value (scripts/arc/typed_value.py) with value_share:
    that share of the beam keeps the children the value scores highest."""
    device = next(model.parameters()).device
    calls0, nodes = engine.calls, 0
    if exhaustive:
        k_op, k_arg = 10**9, exh_k_arg
    beam = [{"regs": [[(KIND["grid"], x)] for x in demo_in], "acts": [], "lp": 0.0}]
    if dedup:
        # a state is the set of values its registers hold on every demonstration; children of any beam nodes that hold the same set
        # (the same steps in another order, or another operation making the same value) are one state: the best-scored one is kept
        beam[0]["dig"] = [{digest(r[0])} for r in beam[0]["regs"]]
        beam[0]["key"] = frozenset([tuple(digest(r[0]) for r in beam[0]["regs"])])
    targets = [(KIND["grid"], y) for y in demo_out]
    beam[0]["dist"] = grid_distance(beam[0]["regs"], targets)
    role_kind = torch.tensor(ROLE_KIND, device=device)
    for depth in range(max_len):
        states = [state_arrays(b["regs"], demo_in, demo_out, maker_ids(b["acts"], n_ops)) for b in beam]
        st = batch_states(states, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            summary, rtok = model.encode(st)
        summary, rtok = summary.float(), rtok.float()
        flp = F.log_softmax(model.families(summary), -1)
        partial = []                                   # (beam index, fam, op, roles, args, lp)
        for i, b in enumerate(beam):
            have = Counter(k for k, _ in b["regs"][0])
            families = 0
            for f in torch.argsort(flp[i], descending=True).tolist():
                fam_name = FAMILIES[f]
                if families == k_fam:
                    break
                if f in FN or f in FIXED:
                    if have[KIND["list"]] == 0 or (fam_name in ("remove", "insert") and have[KIND["cells"]] == 0):
                        continue
                families += 1
                if f in FIXED:
                    partial.append((i, f, -1, roles(f, (0, 0, 0)), [], float(flp[i, f])))
                else:
                    ol = F.log_softmax(model.operations(summary[i: i + 1], torch.tensor([f], device=device)).float().masked_fill(~(fam_ops[f] & allowed)[None], -1e9), -1)[0]
                    if op_bonus is not None:                # a task-level prior over operations (typed_llm_hints.py): added log score
                        ol = ol + op_bonus
                    taken = 0
                    for o in torch.argsort(ol, descending=True).tolist():
                        if ol[o] < -1e8 or taken == k_op:
                            break
                        g, c, s = sigs[o]
                        if g > have[KIND["grid"]] or s > have[KIND["small"]] or (c - (1 if f in FN else 0)) > have[KIND["cells"]]:
                            continue
                        partial.append((i, f, o, roles(f, sigs[o]), [], float(flp[i, f] + ol[o]))); taken += 1
        # bind registers, one role at a time, keeping the k_arg best per partial action
        done = [p for p in partial if not p[3]]
        todo = [(p, torch.zeros(summary.shape[1], device=device)) for p in partial if p[3]]
        while todo:
            idx = torch.tensor([p[0] for p, _ in todo], device=device)
            fam = torch.tensor([p[1] for p, _ in todo], device=device)
            op = torch.tensor([p[2] for p, _ in todo], device=device)
            role = torch.tensor([p[3][len(p[4])] for p, _ in todo], device=device)
            ch = torch.stack([c for _, c in todo])
            pl = model.pointer(summary[idx], rtok[idx], fam, op, role, ch).float()
            ok = st["r_keep"][idx] & (st["r_kind"][idx, 0] == role_kind[role][:, None])
            lp = F.log_softmax(pl.masked_fill(~ok, -1e9), -1)
            nxt = []
            for j, (p, c) in enumerate(todo):
                for r in torch.argsort(lp[j], descending=True)[:k_arg].tolist():
                    if lp[j, r] < -1e8:
                        break
                    q = (p[0], p[1], p[2], p[3], p[4] + [r], p[5] + float(lp[j, r]))
                    (done if len(q[4]) == len(q[3]) else nxt).append((q, c + rtok[p[0], r]) if len(q[4]) < len(q[3]) else q)
            todo = [x for x in nxt]
        cands = sorted(((beam[p[0]]["lp"] + p[5], p) for p in done), key=lambda x: -x[0])
        cands = cands[:max_exec] if exhaustive else cands[: width * expand][: max(0, budget - nodes)]
        if not cands:
            break
        items = [(beam[p[0]]["regs"][d], {"fam": p[1], "op": p[2], "args": p[4]}) for _, p in cands for d in range(len(demo_in))]
        vals = engine.run(items)
        nodes += len(cands)
        children = []
        for n, (score, p) in enumerate(cands):
            v = vals[n * len(demo_in): (n + 1) * len(demo_in)]
            if any(x is None for x in v):
                continue
            regs = beam[p[0]]["regs"]
            if dedup:
                dv = tuple(digest(x) for x in v)
                if all(h in beam[p[0]]["dig"][d] for d, h in enumerate(dv)):
                    continue                            # nothing new on any demonstration
            elif all(any(same_value(x, r) for r in regs[d]) for d, x in enumerate(v)):
                continue                                # nothing new on any demonstration
            act = {"fam": p[1], "op": p[2], "args": p[4]}
            child = {"regs": [regs[d] + [v[d]] for d in range(len(demo_in))], "acts": beam[p[0]]["acts"] + [act], "lp": score}
            if dedup:
                child["dig"] = [beam[p[0]]["dig"][d] | {h} for d, h in enumerate(dv)]
                child["key"] = beam[p[0]]["key"] | {dv}
            if all(same_value(x, y) for x, y in zip(v, targets)):
                return child["acts"], nodes, engine.calls - calls0
            child["dist"] = grid_distance(child["regs"], targets) if v[0][0] == KIND["grid"] else beam[p[0]]["dist"]
            children.append(child)
        if dedup:
            best = {}
            for c in children:
                if c["key"] not in best or c["lp"] > best[c["key"]]["lp"]:
                    best[c["key"]] = c
            children = list(best.values())
        if not children or (nodes >= budget and not exhaustive):
            break
        ranked = sorted(children, key=lambda c: -c["lp"])
        if value is not None and value_share > 0:
            import typed_value
            vs = typed_value.scores(value, [state_arrays(c["regs"], demo_in, demo_out, maker_ids(c["acts"], n_ops)) for c in children], device)
            for c, v in zip(children, vs):
                c["v"] = v
            by_v = int(round(width * value_share))
            top_v = sorted(children, key=lambda c: -c["v"])[:by_v]
            ids = {id(c) for c in top_v}
            beam = top_v + [c for c in ranked if id(c) not in ids][: width - by_v]
            continue
        near = int(round(width * progress_share))
        beam = ranked[: width - near]
        if near:
            beam += sorted(ranked[width - near:], key=lambda c: (c["dist"], -c["lp"]))[:near]
    return None, nodes, engine.calls - calls0


def family_rule(op_type, sigs, device) -> torch.Tensor:
    """Which operations a family may use, from the operation's output type and slots: ordinary steps any select, query or transform;
    a split any next-object operation; a set operation a per-object operation with a selection slot for the object, of the type its
    combination needs (truth values and scores are queries, apply makes selections)."""
    rule = torch.zeros(len(FAMILIES), len(sigs), dtype=torch.bool, device=device)
    for o, (t, sg) in enumerate(zip(op_type, sigs)):
        rule[FAM["A"], o] = int(t) in (0, 1, 2)
        rule[FAM["split"], o] = int(t) == 3
        if sg[1] >= 1:
            for f in ("sfilter", "extract", "argmax", "argmin", "valmax", "valmin"):
                rule[FAM[f], o] = int(t) == 1
            rule[FAM["apply"], o] = int(t) == 0
    return rule


def harvest(args) -> None:
    """Search tasks with a programmer and keep the programs found as episodes: ARC training tasks outside the validation tasks (their
    demonstrations as the episode) and dreams (their inputs and the step model's outputs). The program found may differ from the dream's."""
    device = torch.device("cuda")
    saved = torch.load(args.run / "programmer.pt", map_location=device)
    engine, ops, op_type, index, tasks_of = load_engine(args.executor, Path(saved["steps_file"]), device)
    _, _, _, _, rearc_names = op_index(Path(saved["steps_file"]))
    model = load_programmer(saved, device)
    sigs = [signature(o) for o in ops]
    fam_ops = family_rule(op_type, sigs, device)
    value_model = None
    if getattr(args, "value", None):
        import typed_value
        value_model = typed_value.load_value(args.value, device)
    held_ids = {rearc_names.index(n) for n in saved["validation"] if n in rearc_names}
    allowed = torch.tensor([not (tasks_of[o] and tasks_of[o] <= held_ids) for o in range(len(ops))], device=device)
    jobs = []
    if args.source == "arc":
        with np.load("data/arc/arc_training_30.npz") as f:
            arc = {k: f[k] for k in f.files}
        for t, name in enumerate(str(n) for n in arc["names"]):
            if name in saved["validation"]:
                continue
            di, do = arc["demo_inputs"][arc["demo_task"] == t], arc["demo_outputs"][arc["demo_task"] == t]
            if ((di != PAD).any(axis=1).sum(axis=1).max() > S) or ((di != PAD).any(axis=2).sum(axis=1).max() > S) or ((do != PAD).any(axis=1).sum(axis=1).max() > S) or ((do != PAD).any(axis=2).sum(axis=1).max() > S):
                continue
            jobs.append((name, list(di[:, :S, :S]), list(do[:, :S, :S])))
    else:
        dreams = pickle.load(open(args.dreams, "rb"))["episodes"]
        dreams = [d for d in dreams if len(d["actions"]) >= args.min_len]
        random.Random(args.seed).shuffle(dreams)
        jobs = [("dream", list(d["inputs"]), list(d["outputs"])) for d in dreams[: args.n]]
    jobs = jobs[args.part:: args.parts]
    found, t0 = [], time.time()
    for name, di, do in jobs:
        acts, nodes, calls = think(model, engine, di, do, allowed, fam_ops, sigs, len(ops), args.width, args.budget, args.max_len, args.k_fam, args.k_op, args.k_arg,
                                   exhaustive=args.exhaustive, max_exec=args.max_exec, exh_k_arg=args.exh_k_arg, value=value_model, value_share=args.value_share)
        if acts is not None:
            found.append({"task": name, "actions": acts, "inputs": np.stack(di), "outputs": np.stack(do)})
    lengths = Counter(len(f["actions"]) for f in found)
    print(json.dumps({"source": args.source, "searched": len(jobs), "found": len(found), "lengths": sorted(lengths.items()), "seconds": round(time.time() - t0),
                      "executor calls": engine.calls, "peak GPU memory GB": round(torch.cuda.max_memory_allocated() / 1e9, 2)}), flush=True)
    with open(args.out, "wb") as f:
        pickle.dump({"episodes": found, "validation": saved["validation"], "encodable": [], "steps_file": saved["steps_file"]}, f)


def search(args) -> None:
    device = torch.device("cuda")
    saved = torch.load(args.run / "programmer.pt", map_location=device)
    engine, ops, op_type, index, tasks_of = load_engine(args.executor, Path(saved["steps_file"]), device)
    _, _, _, _, rearc_names = op_index(Path(saved["steps_file"]))
    model = load_programmer(saved, device)
    sigs = [signature(o) for o in ops]
    fam_ops = family_rule(op_type, sigs, device)
    value_model = None
    if getattr(args, "value", None):
        import typed_value
        value_model = typed_value.load_value(args.value, device)
    held_ids = {rearc_names.index(n) for n in saved["validation"] if n in rearc_names}
    allowed = torch.ones(len(ops), dtype=torch.bool, device=device)
    for o in range(len(ops)):
        own = tasks_of[o]
        if own and own <= held_ids and args.split != "evaluation":
            allowed[o] = False                           # an operation only validation tasks have (allowed on the evaluation tasks: it is knowledge of training tasks)
        if args.vocab == "shared" and len(own) < 2:
            allowed[o] = False
    with np.load(args.arc) as f:
        arc = {k: f[k] for k in f.files}
    names = [str(n) for n in arc["names"]]
    if args.split == "validation":
        wanted = saved["validation"]
    elif args.split == "evaluation":                     # every task of the file whose grids all fit 16 by 16
        wanted = []
        for t, n in enumerate(names):
            grids = [arc[f"{k}_{io}"][arc[f"{k}_task"] == t] for k in ("demo", "test") for io in ("inputs", "outputs")]
            if all(((g != PAD).any(axis=2).sum(axis=1).max() <= S) and ((g != PAD).any(axis=1).sum(axis=1).max() <= S) for g in grids):
                wanted.append(n)
    else:
        wanted = [n for n in names if args.tasks is None or n in args.tasks]
    wanted = wanted[args.part:: args.parts]                # a shard of the tasks (--part of --parts), for spreading over GPUs
    if args.skip:                                        # tasks already searched by a stopped run (their lines are in its log)
        done = set(args.skip.read_text().split())
        wanted = [n for n in wanted if n not in done]
    reachable = set()
    if args.split == "validation":                       # tasks whose own plan uses only allowed operations: the ceiling of the search
        import typed_chain_b
        load_programs(args.dsl)
        typed_steps.SOURCE["name_of"] = names
        typed_steps.SOURCE["load_constants"] = args.load_constants
        for name in wanted:
            t = names.index(name)
            ok = True
            for i in np.flatnonzero(arc["demo_task"] == t):
                tup = lambda a: tuple(tuple(int(c) for c in r if c != PAD) for r in a if (r != PAD).any())
                pp = typed_chain_b.plan_pair((t, "demo", int(i), tup(arc["demo_inputs"][i]), tup(arc["demo_outputs"][i])))
                acts = to_actions(pp[4], index) if pp[3] == "ok" else None
                ok &= acts is not None and all(a["op"] < 0 or bool(allowed[a["op"]]) for a in acts)
            if ok:
                reachable.add(name)
    hint_table = json.loads(args.hints.read_text())["hints"] if args.hints else {}

    def hint_bonus(task):
        """--hint-bonus added to the log score of each of the task's first --hint-top hinted operations."""
        bonus = torch.zeros(len(ops), device=device)
        for o in hint_table.get(task, [])[: args.hint_top]:
            bonus[int(o)] = args.hint_bonus
        return bonus

    rows = []
    for name in wanted:
        t = names.index(name)
        di, do = arc["demo_inputs"][arc["demo_task"] == t][:, :S, :S], arc["demo_outputs"][arc["demo_task"] == t][:, :S, :S]
        ti, to = arc["test_inputs"][arc["test_task"] == t][:, :S, :S], arc["test_outputs"][arc["test_task"] == t][:, :S, :S]
        t0 = time.time()
        acts, nodes, calls = think(model, engine, list(di), list(do), allowed, fam_ops, sigs, len(ops), args.width, args.budget, args.max_len, args.k_fam, args.k_op, args.k_arg,
                                   exhaustive=args.exhaustive, progress_share=args.progress_share, value=value_model, value_share=args.value_share,
                                   max_exec=args.max_exec, exh_k_arg=args.exh_k_arg, dedup=args.dedup,
                                   op_bonus=hint_bonus(name) if args.hints else None)
        test_right = None
        if acts is not None:
            regs = run_program(engine, acts, list(ti))
            test_right = all(same_value(r[-1], (KIND["grid"], y)) for r, y in zip(regs, to))
        used = [ops[a["op"]] if a["op"] >= 0 else FAMILIES[a["fam"]] for a in acts] if acts else []
        rows.append({"task": name, "own plan allowed": name in reachable, "found": acts is not None, "program": used, "length": len(acts) if acts else None, "test right": test_right, "nodes": nodes, "executor calls": calls, "seconds": round(time.time() - t0, 1)})
        print(json.dumps(rows[-1]), flush=True)
    summary = {"exhaustive": args.exhaustive, "progress share": args.progress_share, "value": str(args.value) if args.value else None, "value share": args.value_share if args.value else 0, "k_fam": args.k_fam, "peak GPU memory GB": round(torch.cuda.max_memory_allocated() / 1e9, 2), "seconds a task": round(float(np.mean([r["seconds"] for r in rows])), 2) if rows else 0,
               "executor calls a task": round(float(np.mean([r["executor calls"] for r in rows])), 1) if rows else 0,
               "tasks": len(rows), "own plan allowed": len(reachable), "found": sum(r["found"] for r in rows), "test right": sum(bool(r["test right"]) for r in rows),
               "found among own plan allowed": sum(r["found"] for r in rows if r["own plan allowed"]),
               "vocabulary": args.vocab, "allowed operations": int(allowed.sum()), "width": args.width, "budget": args.budget, "max exec": args.max_exec, "exhaustive k_arg": args.exh_k_arg, "dedup": args.dedup}
    summary["lengths of programs found"] = sorted(Counter(r["length"] for r in rows if r["found"]).items())
    summary["operations used"] = Counter(o for r in rows if r["found"] for o in r["program"]).most_common(20)
    print(json.dumps(summary), flush=True)
    shard = f"_part{args.part}of{args.parts}" if args.parts > 1 else ""
    (args.run / f"search_{args.split}_{args.vocab}_b{args.budget}{args.tag}{shard}.json").write_text(json.dumps({"summary": summary, "tasks": rows}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("episodes")
    p.add_argument("--dsl", type=Path, default=Path("/data/minjun_dev/toy-NEO/arc/re-arc"))
    p.add_argument("--train", type=Path, default=Path("data/arc/rearc_train_30.npz"))
    p.add_argument("--steps", type=Path, default=Path("data/arc/typed_steps16_b.npz"))
    p.add_argument("--per-task", type=int, default=150)
    p.add_argument("--demos", type=int, default=3)
    p.add_argument("--load-constants", action="store_true")
    p.add_argument("--processes", type=int, default=200)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("train")
    p.add_argument("--episodes", type=Path, nargs="+", required=True, help="episode files, real plans and dreams, mixed by their steps")
    p.add_argument("--executor", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iters", type=int, default=20000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", type=Path, help="a programmer.pt to go on from")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--save-every", type=int, default=0, help="also save the programmer every this many steps, in <out>/step<k>")
    p.add_argument("--effects", type=Path, help="operation probes (the probes command): operations are scored by their effect, not their index")
    p.add_argument("--long-weight", type=float, default=1.0, help="programs of --long-from steps or more are drawn this many times as often")
    p.add_argument("--long-from", type=int, default=5)
    p.add_argument("--reg-pos", action="store_true", help="register tokens also read where their layer lies (Programmer reg_pos)")
    p = sub.add_parser("dreams")
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--executor", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--splice-share", type=float, default=0.5)
    p.add_argument("--max-len", type=int, default=8)
    p.add_argument("--op-weight", choices=("freq", "sqrt"), default="freq", help="freq: operations as often as in the plans; sqrt: every allowed operation by the square root of its rows")
    p.add_argument("--inputs-from", choices=("episodes", "validation", "named"), default="episodes",
                   help="whose input grids the dreams run on: training episodes, or the validation (or --tasks) tasks' demonstration and test inputs")
    p.add_argument("--arc", type=Path, default=Path("data/arc/arc_training_30.npz"))
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("probes")
    p.add_argument("--episodes", type=Path, default=Path("data/arc/think_episodes.pkl"))
    p.add_argument("--executor", type=Path, required=True)
    p.add_argument("--states", type=int, default=800)
    p.add_argument("--per-op", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("harvest")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--executor", type=Path, required=True)
    p.add_argument("--source", choices=("arc", "dreams"), required=True)
    p.add_argument("--dreams", type=Path)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--min-len", type=int, default=3)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--budget", type=int, default=1024)
    p.add_argument("--max-len", type=int, default=14)
    p.add_argument("--k-fam", type=int, default=3)
    p.add_argument("--k-op", type=int, default=6)
    p.add_argument("--k-arg", type=int, default=2)
    p.add_argument("--exhaustive", action="store_true")
    p.add_argument("--max-exec", type=int, default=20000)
    p.add_argument("--exh-k-arg", type=int, default=1)
    p.add_argument("--value", type=Path)
    p.add_argument("--value-share", type=float, default=0.0)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("search")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--executor", type=Path, required=True)
    p.add_argument("--arc", type=Path, default=Path("data/arc/arc_training_30.npz"))
    p.add_argument("--dsl", type=Path, default=Path("/data/minjun_dev/toy-NEO/arc/re-arc"))
    p.add_argument("--split", choices=("validation", "evaluation", "named"), default="validation")
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--vocab", choices=("all", "shared"), default="all")
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--budget", type=int, default=1024)
    p.add_argument("--max-len", type=int, default=14)
    p.add_argument("--k-fam", type=int, default=3)
    p.add_argument("--k-op", type=int, default=6)
    p.add_argument("--k-arg", type=int, default=2)
    p.add_argument("--exhaustive", action="store_true", help="run every allowed operation of each chosen family (see think)")
    p.add_argument("--progress-share", type=float, default=0.0)
    p.add_argument("--value", type=Path, help="a value run (scripts/arc/typed_value.py) that keeps --value-share of the beam")
    p.add_argument("--load-constants", action="store_true", help="the step file reads constants as registers (for the own-plan count)")
    p.add_argument("--value-share", type=float, default=1.0)
    p.add_argument("--max-exec", type=int, default=20000, help="with --exhaustive, the most children run at one depth")
    p.add_argument("--exh-k-arg", type=int, default=1, help="with --exhaustive, the pointer's best choices tried per register slot")
    p.add_argument("--dedup", action="store_true", help="merge children of the whole beam that hold the same set of register values")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--skip", type=Path, help="a file of task names to leave out (already searched)")
    p.add_argument("--hints", type=Path, help="operation hints per task (scripts/arc/typed_llm_hints.py)")
    p.add_argument("--hint-bonus", type=float, default=3.0)
    p.add_argument("--hint-top", type=int, default=30)
    p.add_argument("--tag", default="", help="added to the result file name")
    args = parser.parse_args()
    {"episodes": episodes, "train": train, "dreams": dreams, "probes": probes, "harvest": harvest, "search": search}[args.cmd](args)


if __name__ == "__main__":
    main()
