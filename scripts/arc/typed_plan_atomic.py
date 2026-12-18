#!/usr/bin/env python3
"""Ceiling of an atomic form of the typed plans (scripts/arc/typed_plan.py): every learned step applies ONE DSL primitive to
registers, and the function-building combinators are beta-reduced instead of written into operation texts. A measurement on CPU;
nothing is trained.

Starting point is typed_plan.Plan(load_constants=True): numeric and direction constants are small registers, each made by its own
step whose operation is the constant's name; T and F stay in the operation text. On top of that:

Beta reduction. A function value is kept as a term, never as a register: lbind(f, a), rbind(f, b), compose(f, g), chain(h, g, f),
fork(o, f, g), matcher(f, c), power(f, n), or a primitive. Applying a term emits atomic steps:
  lbind(f, a)(x) -> f(a, x)            rbind(f, b)(x) -> f(x, b)          (more arguments likewise)
  compose(f, g)(x) -> t = g(x); f(t)   chain(h, g, f)(x) -> f, g, h in turn
  fork(o, f, g)(x) -> t1 = f(x); t2 = g(x); o(t1, t2)                      matcher(f, c)(x) -> t = f(x); equality(t, c)
  power(f, n)(x) -> f applied n times  a primitive p(x) -> one atomic step (flip is the primitive flip)
An atomic step's operation text is the primitive with its register arguments replaced by kind and slot number, slots counted per
kind in order of first appearance, as typed_steps.expand does: size(<cells0>), greater(<small0>, <small1>), shift(<cells0>,
<small0>). At most two registers of each kind; on overflow the constant registers are written back into the text (as typed_plan
does), and if that is not enough the statement is not encodable.

Lists of objects are registers exactly as in typed_plan: a split (objects, partition, fgpartition, frontiers, or any call whose
value is a set of objects and that reads no list) makes one, ordered by typed_plan.order_key, at most 30 objects. The fixed
combinations are typed_plan's: merge, size, remove, insert, difference, combine, and the joins of the set operations below.

Per-object bodies. sfilter, mfilter, apply, mapply, argmax, argmin, extract, valmax, valmin (and sizefilter, colorfilter rewritten
to sfilter with matcher(size or color, c)) over a list register run their function as a BODY of 1..4 atomic steps. Representation:
  an "items" node opens the body; its register __obj__ holds one value per object of the list (a selection).
  each body step is one atomic step run once per object: it reads __obj__ (a cells slot), earlier body results of the same object
  (per-object registers of their own kind) and ordinary registers made before the set operation; it writes a per-object register.
  Its operation text is the same text the primitive has as an ordinary step, so color(<cells0>) is one operation whether it runs on
  a register or on every object of a list.
  the join (keep where true, first largest or smallest score in list order, first true, largest or smallest score, list of the
  selections made, union of the selections made) reads the last body register; it is fixed, not learned. mfilter and mapply join
  straight to the union, where typed_plan makes merge(sfilter(...)) and merge(apply(...)).
Every per-object value must be a selection or a small value (small_tokens not None). A body longer than 4 steps, a higher-order
call or a list made inside a body, a function or grid as a per-object value, or a join that disagrees with the program (ties
broken by list order) makes the statement unencodable, with the reason counted.

branch(c, f, g) with two functions is a term too: applied, both functions run and an atomic branch(c, a, b) step picks (so it
needs three registers when a and b share a kind with c).

Higher-order primitives over things that are not lists of objects are unencodable in the base measurement, with the container named
(an index set, the cells of an object, a tuple of grids, a tuple of numbers, a set of numbers, ...); order, papply, mpapply, prapply
and rapply are not supported anywhere. Variants (--variants, options joined by +), each reported separately:
  cells_iter   the one clean extra case: a set operation over the cells of a SELECTION runs its body once per cell in row-major
               order; for an index set the item is the cell's (i, j) as a small register, for an object it is the coloured cell read
               as a one-cell selection. sfilter keeps the cells whose truth value is true (a selection), apply makes a selection when
               every value is a pair and a list when every value is a selection, mapply is the union, argmax/argmin/extract give the
               cell, valmax/valmin the score.
  wide_small   small values in [-1024, 1024] instead of [-16, 31] (object areas, products and sums overflow the small tokens).
  split_both   a filter (sfilter, mfilter, extract) by fork(both, p, q) becomes a filter by p and then a filter by q, which shortens
               bodies without changing the value (list order is kept).
  body8        per-object bodies up to 8 atomic steps.
  body_grids   grids allowed as per-object values.

Today's planner (typed_plan.Plan, load_constants=True, through typed_chain_b.plan_pair, vocabulary from --steps-old) is run on the
same pairs for comparison: its counts, plan lengths on the tasks both encode, and the shared-only tasks of either form.

Every value a step of the returned value's cone reads or makes must fit the state: grid at most S by S (grid_array), selection
inside S by S (mask_array), small value small_tokens; a list at most 30 objects, each inside S by S. S = 16 is the real encoding;
S = 30 is the same check without the size limit, to count what is plannable at any ARC size.

Correctness. While planning, every statement's planned value is compared with the program's own value. Then the plan is replayed
by an independent interpreter (replay) that only reads the node list and runs the real DSL primitives and the fixed joins; the
replayed value must equal the ARC output on every demonstration and test pair. The plan made on a task's first pair is also
replayed on all its other pairs.

Vocabulary. re-ARC examples (inputs at most 16 by 16, --per-task of them per task) are planned the same way; an operation belongs to
a task when one of its steps on one of the task's examples has every value fitting 16 by 16 (as rows of typed_steps_b). Shared
operations are those of at least two re-ARC tasks. For the any-size counts a second vocabulary is made the same way from the first
--per-task examples of any size, with values fitting 30 by 30.

Written to --out: today's counts, then per variant the operation counts, encodable tasks (any size and 16x16; with every operation
in the vocabulary; with shared operations only), the validation tasks whose own plan is inside the shared vocabulary (demonstration
pairs, operations of at least two re-ARC tasks and not of validation tasks alone, as typed_think.search), plan lengths, reasons
(per unencodable task, the most common reason among its failing pairs), the higher-order calls met by container, and a table of
every task's status. About five minutes on 200 processes (the any-size vocabulary is most of it).

    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/arc/typed_plan_atomic.py --out docs/reports/2026-12-17-atomic-ceiling.json
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import typed_steps  # noqa: E402
from typed_plan import CONSTANTS, JMAX, SPLITTERS, cell_of, kind, order_key  # noqa: E402
from typed_steps import PAD  # noqa: E402

BUILDERS = {"lbind", "rbind", "compose", "chain", "fork", "matcher", "power"}
SET_OPS = {"apply", "mapply", "sfilter", "mfilter", "extract", "argmax", "argmin", "valmax", "valmin"}
UNSUPPORTED_HIGHER = {"order", "papply", "mpapply", "prapply", "rapply"}
FN_FIRST = {"apply", "mapply"}
FIXED = {"merge", "size", "remove", "insert", "difference", "combine"}
TYPE = {"cells": 0, "small": 1, "grid": 2}
SPLIT = 3
STATE = set(TYPE)
LEARNED = {"A", "split", "each"}
NS: dict = {}
CFG: dict = {}


class Bad(Exception):
    """This value cannot be made by atomic steps on the typed state; the message is the reason."""


class ProgramRaises(Exception):
    """The solution program itself raises on this grid."""


def dsl() -> dict:
    if not NS:
        exec(compile(typed_steps.SOURCE["dsl"], "dsl.py", "exec"), NS)
    return NS


# ---------------------------------------------------------------- values -----------------------------------------------------------
def describe(v) -> str:
    """A short name of a value's type, for reasons."""
    if callable(v):
        return "a function"
    if v is None:
        return "None"
    if isinstance(v, bool) or isinstance(v, int):
        return "a number" if small_fits(v) else "a number outside the small range"
    if isinstance(v, tuple):
        if not v:
            return "an empty tuple"
        if all(isinstance(e, int) for e in v):
            return ("a pair" if small_fits(v) else "a pair outside the small range") if len(v) == 2 else "a tuple of numbers"
        if all(isinstance(e, tuple) and e and all(isinstance(r, tuple) for r in e) for e in v):
            return "a tuple of grids"
        if all(isinstance(e, tuple) and all(isinstance(c, int) for c in e) for e in v):
            return "a grid" if len({len(e) for e in v}) == 1 and len(v[0]) > 0 else "a tuple of tuples"
        if all(isinstance(e, frozenset) for e in v):
            return "a tuple of selections"
        return "a tuple"
    if isinstance(v, frozenset):
        if not v:
            return "an empty set"
        if all(isinstance(e, int) for e in v):
            return "a set of numbers"
        if all(isinstance(e, frozenset) for e in v):
            if all(isinstance(e, frozenset) and all(isinstance(c, tuple) and len(c) == 2 for c in e) for e in v):
                return "a set of more than 30 objects" if len(v) > JMAX else "a set of objects"
            return "a set of sets"
        if all(isinstance(e, tuple) and len(e) == 2 for e in v):
            return "a selection"
        if all(isinstance(e, tuple) for e in v):
            return "a set of tuples"
        return "a set"
    return type(v).__name__


def is_indices(v) -> bool:
    return isinstance(v, frozenset) and all(isinstance(e, tuple) and len(e) == 2 and isinstance(e[0], int) and isinstance(e[1], int) for e in v)


def grid_fits(v, s: int) -> bool:
    if not (isinstance(v, tuple) and v and all(isinstance(r, tuple) and len(r) == len(v[0]) for r in v) and len(v[0])):
        return False
    return len(v) <= s and len(v[0]) <= s and all(isinstance(c, int) and 0 <= c <= 9 for r in v for c in r)


def mask_fits(v, s: int) -> bool:
    if isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], tuple):
        v = frozenset({v})                               # one coloured cell, an item of a per-cell body: a one-cell selection
    if not isinstance(v, frozenset):
        return False
    for e in v:
        if not (isinstance(e, tuple) and len(e) == 2):
            return False
        coloured = isinstance(e[1], tuple)
        ij = e[1] if coloured else e
        if not (len(ij) == 2 and isinstance(ij[0], int) and isinstance(ij[1], int) and 0 <= ij[0] < s and 0 <= ij[1] < s):
            return False
        if coloured and not (isinstance(e[0], int) and 0 <= e[0] <= 9):
            return False
    return True


def fits(v, k: str, s: int) -> bool:
    if k == "grid":
        return grid_fits(v, s)
    if k == "cells":
        return mask_fits(v, s)
    if k == "small":
        return small_fits(v)
    if k == "list":
        return len(v) <= JMAX and all(mask_fits(o, s) and len(o) > 0 for o in v)
    return False


def small_fits(v) -> bool:
    """typed_steps.small_tokens is not None; with --variants wide_small the range is [-1024, 1024] instead of [-16, 31]."""
    lo, hi = (-1024, 1024) if CFG.get("wide_small") else (-16, 31)
    vals = [int(v)] if isinstance(v, (bool, int)) else [int(e) for e in v] if isinstance(v, tuple) and len(v) <= 2 and all(isinstance(e, int) for e in v) else None
    return vals is not None and all(lo <= x <= hi for x in vals)


def value_kind(v) -> str:
    """The register kind a value would have: grid, cells, small, list, or other."""
    k = kind(v)
    if k == "small" and not small_fits(v):
        return "other"
    if k == "sets":
        return "list"
    if k in STATE:
        return k
    return "other"


# ---------------------------------------------------------------- the planner -------------------------------------------------------
class Body:
    def __init__(self, item: str) -> None:
        self.item, self.steps = item, 0


class AtomicPlan:
    """Plans one solution program on one input grid. nodes: the node list (see the module docstring); ret: the returned register;
    status: "ok" or the reason the returned value has no atomic plan."""

    def __init__(self, program: str, grid, load_constants: bool = True, cells_iter: bool = False, body_grids: bool = False, max_body: int = 4) -> None:
        self.ns = dsl()
        self.load_constants, self.cells_iter, self.body_grids, self.max_body = load_constants, cells_iter, body_grids, max_body
        self.R: dict = {"I": {"kind": "grid", "val": grid, "per": None}}
        self.alias: dict = {}
        self.nodes: list = []
        self.const_nodes: list = []
        self.temps = 0
        self.ret = None
        self.events: Counter = Counter()             # higher-order calls by primitive and container, for the census of point 4
        self.status = "ok"
        true = dict(self.ns)
        true["I"] = grid
        for statement in ast.parse(program).body[0].body:
            if isinstance(statement, ast.Return):
                self.ret = self.alias.get(statement.value.id, statement.value.id)
                break
            var = statement.targets[0].id
            call = statement.value
            try:
                exec(compile(ast.Module([statement], type_ignores=[]), "<step>", "exec"), true)    # the program's own value
            except Exception as x:
                raise ProgramRaises(type(x).__name__)
            mark, temps = len(self.nodes), self.temps
            try:
                fref = self.ref(call.func.id)
                args = [self.ref(a.id) for a in call.args]
                if fref[0] != "fn":
                    raise Bad("calls a value")
                res = self.apply(fref, args, None)
                if res[0] == "fn":
                    self.R[var] = {"kind": "fn", "fn": res, "per": None}
                elif res[0] == "reg":
                    r = self.R[res[1]]
                    got = frozenset(r["val"]) if r["kind"] == "list" else r["val"]
                    if got != true[var]:
                        raise Bad("the atomic plan's value differs from the program")
                    self.alias[var] = res[1]
                else:
                    raise Bad("a statement that makes a constant")
            except Bad as b:
                del self.nodes[mark:]
                self.temps = temps
                self.R[var] = {"kind": "bad", "reason": str(b), "per": None}
        self.nodes = self.const_nodes + self.nodes
        if self.ret is None:
            self.status = "no return"
        else:
            r = self.R.get(self.ret)
            if r is None:
                self.status = "no return"
            elif r["kind"] == "bad":
                self.status = r["reason"]
            elif r["kind"] != "grid":
                self.status = f"returns {r['kind']}"

    # ---- names and terms --------------------------------------------------------------------------------------------------
    def new(self, prefix: str = "_t") -> str:
        self.temps += 1
        return f"{prefix}{self.temps}"

    def ref(self, name: str):
        name = self.alias.get(name, name)
        if name in self.R:
            r = self.R[name]
            if r["kind"] == "bad":
                raise Bad(r["reason"])
            if r["kind"] == "fn":
                return r["fn"]
            return ("reg", name)
        if name in ("T", "F"):
            return ("const", name)
        if name in CONSTANTS:
            if not self.load_constants:
                return ("const", name)
            reg = "_c_" + name
            if reg not in self.R:
                self.R[reg] = {"kind": "small", "val": self.ns[name], "per": None}
                self.const_nodes.append({"op": "A", "var": reg, "const": name, "type": 1, "text": name})
            return ("reg", reg)
        if name in self.ns and callable(self.ns[name]):
            return ("fn", ("prim", name))
        raise Bad(f"unknown name {name}")

    def is_list(self, a) -> bool:
        return a[0] == "reg" and self.R[a[1]]["kind"] == "list"

    def conc(self, a):
        """The Python value of a reference (a list as the program's frozenset, a term as a DSL callable)."""
        if a[0] == "const":
            return self.ns[a[1]]
        if a[0] == "reg":
            r = self.R[a[1]]
            if r["per"] is not None:
                raise Bad("a per-object value used as a whole")
            return frozenset(r["val"]) if r["kind"] == "list" else r["val"]
        t = a[1]
        if t[0] == "prim":
            return self.ns[t[1]]
        if t[0] == "power":
            return self.ns["power"](self.conc(t[1]), self.conc(t[2]))
        return self.ns[t[0]](*[self.conc(x) for x in t[1:]])

    def apply(self, fref, args: list, ctx):
        """Applies a function term to references; emits atomic steps; returns the result's reference."""
        t = fref[1]
        if t[0] == "prim":
            p = t[1]
            if p in BUILDERS:
                if ctx is not None:
                    raise Bad("a per-object value is a function")
                return ("fn", (p, *args))
            if p in SET_ARG_ALL:
                return self.higher(p, args, ctx)
            if p == "branch" and len(args) == 3 and (args[1][0] == "fn" or args[2][0] == "fn"):
                if args[1][0] != "fn" or args[2][0] != "fn":
                    raise Bad("branch between a function and a value")
                if ctx is not None:
                    raise Bad("a per-object value is a function")
                return ("fn", ("branch", *args))       # applied later: both functions run, then branch picks
            return self.atomic(p, args, ctx)
        if t[0] == "lbind":
            return self.apply(t[1], [t[2]] + args, ctx)
        if t[0] == "rbind":
            return self.apply(t[1], args + [t[2]], ctx)
        if t[0] == "compose":
            return self.apply(t[1], [self.apply(t[2], args, ctx)], ctx)
        if t[0] == "chain":
            return self.apply(t[1], [self.apply(t[2], [self.apply(t[3], args, ctx)], ctx)], ctx)
        if t[0] == "fork":
            a = self.apply(t[2], args, ctx)
            b = self.apply(t[3], args, ctx)
            return self.apply(t[1], [a, b], ctx)
        if t[0] == "matcher":
            return self.atomic("equality", [self.apply(t[1], args, ctx), t[2]], ctx)
        if t[0] == "branch":
            a = self.apply(t[2], args, ctx)
            b = self.apply(t[3], args, ctx)
            return self.atomic("branch", [t[1], a, b], ctx)
        if t[0] == "power":
            n = self.conc(t[2])
            if not isinstance(n, int) or n < 1:
                raise Bad("power with a count that is not a positive number")
            if len(args) != 1:
                raise Bad("power of a function of several arguments")
            x = args[0]
            for _ in range(n):
                x = self.apply(t[1], [x], ctx)
            return x
        raise Bad(f"unknown term {t[0]}")

    # ---- atomic steps ------------------------------------------------------------------------------------------------------
    def text(self, p: str, args: list, inline_constants: bool = False):
        slots: dict = {"grid": [], "cells": [], "small": []}
        parts, out_args = [], []
        for a in args:
            if a[0] == "reg" and inline_constants and a[1].startswith("_c_"):
                a = ("const", a[1][3:])
            if a[0] == "const":
                parts.append(a[1])
            else:
                k = self.R[a[1]]["kind"]
                if a[1] not in slots[k]:
                    slots[k].append(a[1])
                parts.append(f"<{k}{slots[k].index(a[1])}>")
            out_args.append(a)
        return f"{p}({', '.join(parts)})", slots, out_args

    def atomic(self, p: str, args: list, ctx):
        if p in ("sizefilter", "colorfilter") and args and self.is_list(args[0]):
            by = ("fn", ("prim", "size" if p == "sizefilter" else "color"))
            return self.higher("sfilter", [args[0], ("fn", ("matcher", by, args[1]))], ctx)
        if any(self.is_list(a) for a in args):
            if ctx is None and p in FIXED:
                return self.fixed(p, args)
            raise Bad(f"a list of objects read by {p}")
        for a in args:
            if a[0] == "fn":
                raise Bad(f"{p} given a function")
            if a[0] == "reg" and self.R[a[1]]["kind"] == "other":
                raise Bad(f"value not in the state: {self.R[a[1]]['desc']}")
        per = ctx is not None and any(a[0] == "reg" and self.R[a[1]]["per"] is not None for a in args)
        fn = self.ns[p]
        try:
            if per:
                n = len(self.R[ctx.item]["val"])
                vals = [[self.R[a[1]]["val"][i] if a[0] == "reg" and self.R[a[1]]["per"] is not None else self.conc(a) for a in args] for i in range(n)]
                outs = [fn(*v) for v in vals]
            else:
                out = fn(*[self.conc(a) for a in args])
        except Bad:
            raise
        except Exception:
            raise Bad("an atomic step raises")
        name = self.new("_b" if per else "_t")
        if per:
            if not outs:
                raise Bad("a per-object body over an empty list")
            kinds = [value_kind(o) for o in outs]
            if "list" in kinds or any(describe(o) in ("a set of objects", "a set of more than 30 objects") for o in outs):
                raise Bad("a per-object value is a list of objects")
            if "other" in kinds:
                raise Bad(f"a per-object value is {describe(outs[kinds.index('other')])}")
            if len(set(kinds)) > 1:
                raise Bad("per-object values of different kinds")
            k = kinds[0]
            if k == "grid" and not self.body_grids:
                raise Bad("a per-object value is a grid")
            self.R[name] = {"kind": k, "val": outs, "per": ctx.item}
            op = "each"
            ctx.steps += 1
        else:
            k = value_kind(out)
            if k == "list" or (p in SPLITTERS and isinstance(out, frozenset) and not out):
                objs = sorted(out, key=order_key)
                if len(objs) > JMAX or not all(isinstance(o, frozenset) and o and all(isinstance(e, tuple) and len(e) == 2 for e in o) for o in objs):
                    self.R[name] = {"kind": "other", "val": out, "desc": describe(out), "per": None}
                    return ("reg", name)
                self.R[name] = {"kind": "list", "val": objs, "per": None}
                op = "split"
            elif k == "other":
                self.R[name] = {"kind": "other", "val": out, "desc": f"{describe(out)} ({p})", "per": None}
                return ("reg", name)
            else:
                self.R[name] = {"kind": k, "val": out, "per": None}
                op = "A"
        text, slots, a2 = self.text(p, args)
        if max(len(v) for v in slots.values()) > 2:
            text, slots, a2 = self.text(p, args, inline_constants=True)
            if max(len(v) for v in slots.values()) > 2:
                raise Bad("a step reads more than two registers of one kind")
        node = {"op": op, "var": name, "prim": p, "args": a2, "text": text, "type": SPLIT if op == "split" else TYPE[k]}
        if per:
            node["item"] = ctx.item
        self.nodes.append(node)
        return ("reg", name)

    # ---- fixed combinations of lists ---------------------------------------------------------------------------------------
    def fixed(self, p: str, args: list):
        L = lambda a: self.R[a[1]]["val"]                 # noqa: E731
        name = self.new()
        node = {"op": p, "var": name}
        if p in ("merge", "size") and len(args) == 1:
            node["src"] = args[0][1]
            if p == "merge":
                val, k = frozenset(e for o in L(args[0]) for e in o), "cells"
            else:
                val, k = len(L(args[0])), "small"
        elif p in ("remove", "insert") and len(args) == 2 and self.is_list(args[1]) and args[0][0] == "reg" and self.R[args[0][1]]["kind"] == "cells":
            item = self.R[args[0][1]]["val"]
            node["src"], node["item"] = args[1][1], args[0][1]
            val = [o for o in L(args[1]) if o != item] if p == "remove" else sorted(set(L(args[1])) | {item}, key=order_key)
            k = "list"
        elif p in ("difference", "combine") and len(args) == 2 and self.is_list(args[0]) and self.is_list(args[1]):
            node["src"], node["src2"] = args[0][1], args[1][1]
            other = set(L(args[1]))
            val = [o for o in L(args[0]) if o not in other] if p == "difference" else sorted(set(L(args[0])) | other, key=order_key)
            k = "list"
        else:
            raise Bad(f"a list of objects read by {p}")
        try:
            expected = self.ns[p](*[self.conc(a) for a in args])
        except Exception:
            raise Bad(f"{p} raises")
        if (frozenset(val) if k == "list" else val) != expected:
            raise Bad(f"{p} disagrees with the program")
        if k == "list" and len(val) > JMAX:
            raise Bad("value not in the state: a set of more than 30 objects")
        self.R[name] = {"kind": k, "val": val, "per": None}
        self.nodes.append(node)
        return ("reg", name)

    # ---- set operations with a per-object body -----------------------------------------------------------------------------
    def higher(self, p: str, args: list, ctx):
        if ctx is not None:
            self.events[(p, "inside a per-object body")] += 1
            raise Bad("a higher-order call inside a per-object body")
        if p in UNSUPPORTED_HIGHER:
            self.events[(p, "-")] += 1
            raise Bad(f"{p} is not supported")
        fref, C = (args[0], args[1]) if p in FN_FIRST else (args[1], args[0])
        if fref[0] != "fn" or C[0] != "reg":
            raise Bad(f"{p} with unexpected arguments")
        r = self.R[C[1]]
        if r["kind"] == "list":
            items, of, item_kind = list(r["val"]), "list", "cells"
        elif r["kind"] == "cells" and is_indices(r["val"]):
            self.events[(p, "an index set")] += 1
            if not self.cells_iter:
                raise Bad(f"{p} over an index set")
            items, of, item_kind = sorted(r["val"], key=cell_of), "cells", "small"
        elif r["kind"] == "cells" and self.cells_iter:
            self.events[(p, "the cells of an object")] += 1     # each coloured cell is read as a one-cell selection
            items, of, item_kind = sorted(r["val"], key=cell_of), "cells", "cells"
        else:
            what = "the cells of an object" if r["kind"] == "cells" else r.get("desc", describe(r["val"])) if r["kind"] == "other" else describe(r["val"])
            self.events[(p, what)] += 1
            raise Bad(f"{p} over {what.split(' (')[0]}")
        if of == "list":
            self.events[(p, "a list of objects")] += 1
        t = fref[1]
        if CFG.get("split_both") and p in ("sfilter", "mfilter", "extract") and t[0] == "fork" and t[1] == ("fn", ("prim", "both")):
            # keep where p and q hold == keep where p holds, then keep where q holds (list order is kept, so extract's first agrees)
            first = self.higher("sfilter", [C, t[2]], ctx)
            return self.higher(p, [first, t[3]], ctx)
        try:
            expected = self.ns[p](*[self.conc(a) for a in args])
        except Bad:
            raise
        except Exception:
            raise Bad(f"{p} raises")
        item = self.new("_i")
        self.R[item] = {"kind": item_kind, "val": items, "per": item}
        self.nodes.append({"op": "items", "var": item, "src": C[1], "of": of})
        body = Body(item)
        res = self.apply(fref, [("reg", item)], body)
        if res[0] != "reg" or self.R[res[1]]["per"] != item:
            raise Bad("a per-object body that does not read the object")
        if body.steps > self.max_body:
            raise Bad(f"a per-object body longer than {self.max_body} atomic steps ({body.steps})")
        rr = self.R[res[1]]
        vals, vk = rr["val"], rr["kind"]
        name = self.new()
        node = {"op": p, "var": name, "src": C[1], "item": item, "vals": res[1], "of": of}
        if p in ("sfilter", "mfilter"):
            if vk != "small":
                raise Bad(f"{p} with a condition that is not a truth value")
            kept = [o for o, v in zip(items, vals) if v]
            if p == "sfilter":
                val, k = (kept, "list") if of == "list" else (frozenset(kept), "cells")
            else:
                if of != "list":
                    raise Bad("mfilter over an index set")
                val, k = frozenset(e for o in kept for e in o), "cells"
        elif p in ("apply", "mapply"):
            if vk == "cells":
                if any(not v or not all(isinstance(e, tuple) and len(e) == 2 for e in v) for v in vals):
                    raise Bad("apply that makes an empty selection")
                if p == "mapply":
                    val, k = frozenset(e for v in vals for e in v), "cells"
                else:
                    val, k = sorted(set(vals), key=order_key), "list"
            elif vk == "small" and of == "cells" and p == "apply" and all(isinstance(v, tuple) and len(v) == 2 for v in vals):
                val, k = frozenset(vals), "cells"
            else:
                raise Bad(f"{p} that makes {'grids' if vk == 'grid' else 'numbers' if vk == 'small' else vk}")
        elif p in ("argmax", "argmin", "extract"):
            if not items:
                raise Bad(f"{p} of an empty list")
            if p == "extract":
                hits = [i for i, v in enumerate(vals) if v]
                if not hits:
                    raise Bad("extract finds nothing")
                i = hits[0]
            else:
                if vk != "small":
                    raise Bad(f"{p} with a score that is not a small value")
                best = max(vals) if p == "argmax" else min(vals)
                i = vals.index(best)
            val, k = items[i], item_kind
        else:                                            # valmax, valmin
            if not items or vk != "small":
                raise Bad(f"{p} of an empty list or with a score that is not a small value")
            val, k = (max(vals) if p == "valmax" else min(vals)), "small"
        if (frozenset(val) if k == "list" else val) != expected:
            raise Bad(f"{p} breaks ties differently from the program")
        if k == "list" and len(val) > JMAX:
            raise Bad("value not in the state: a set of more than 30 objects")
        self.R[name] = {"kind": k, "val": val, "per": None}
        self.nodes.append(node)
        return ("reg", name)

    # ---- the returned value's cone and its encoding -------------------------------------------------------------------------
    @staticmethod
    def reads(n: dict) -> list:
        if n["op"] in LEARNED:
            return [a[1] for a in n.get("args", []) if a[0] == "reg"]
        if n["op"] == "items":
            return [n["src"]]
        return [n[k] for k in ("src", "src2", "item", "vals") if k in n]

    def cone(self) -> list:
        by_var = {n["var"]: n for n in self.nodes}
        need, todo = set(), [self.ret]
        while todo:
            v = todo.pop()
            if v in need or v not in by_var:
                continue
            need.add(v)
            todo.extend(self.reads(by_var[v]))
        return [n for n in self.nodes if n["var"] in need]

    def node_fits(self, n: dict, s: int) -> str | None:
        """None when every value the node reads and makes fits S by S; else what does not fit."""
        def check(v, k):
            return fits(v, k, s)
        r = self.R[n["var"]]
        if n["op"] in LEARNED:
            regs = [a[1] for a in n.get("args", []) if a[0] == "reg"]
            per = r["per"] is not None
            count = len(r["val"]) if per else 1
            for i in range(count):
                for u in regs:
                    ru = self.R[u]
                    v = ru["val"][i] if ru["per"] is not None else (ru["val"] if ru["kind"] != "list" else ru["val"])
                    if not check(v, ru["kind"]):
                        return f"{ru['kind']} read does not fit {s}x{s}"
                out = r["val"][i] if per else r["val"]
                if not check(out, r["kind"]):
                    return f"{r['kind']} made does not fit {s}x{s}"
            return None
        if n["op"] == "items":
            src = self.R[n["src"]]
            return None if check(src["val"], src["kind"]) else f"{src['kind']} read does not fit {s}x{s}"
        return None if check(r["val"], r["kind"]) else f"{r['kind']} made does not fit {s}x{s}"


SET_ARG_ALL = SET_OPS | UNSUPPORTED_HIGHER


# ---------------------------------------------------------------- independent replay ------------------------------------------------
def replay(nodes: list, ret: str, grid):
    """Runs a node list on an input grid with the real DSL primitives and the fixed joins; returns the value of ret."""
    ns = dsl()
    V: dict = {"I": grid}
    per: set = set()

    def arg(a, i=None):
        if a[0] == "const":
            return ns[a[1]]
        v = V[a[1]]
        return v[i] if a[1] in per else frozenset(v) if isinstance(v, list) else v

    for n in nodes:
        op = n["op"]
        if op == "A" and "const" in n:
            V[n["var"]] = ns[n["const"]]
        elif op in ("A", "split"):
            out = ns[n["prim"]](*[arg(a) for a in n["args"]])
            V[n["var"]] = sorted(out, key=order_key) if op == "split" else out
        elif op == "items":
            src = V[n["src"]]
            V[n["var"]] = list(src) if n["of"] == "list" else sorted(src, key=cell_of)
            per.add(n["var"])
        elif op == "each":
            m = len(V[n["item"]])
            V[n["var"]] = [ns[n["prim"]](*[arg(a, i) for a in n["args"]]) for i in range(m)]
            per.add(n["var"])
        elif op in SET_OPS:
            items, vals = V[n["item"]], V[n["vals"]]
            if op == "sfilter":
                kept = [o for o, v in zip(items, vals) if v]
                V[n["var"]] = kept if n["of"] == "list" else frozenset(kept)
            elif op == "mfilter":
                V[n["var"]] = frozenset(e for o, v in zip(items, vals) if v for e in o)
            elif op == "apply":
                V[n["var"]] = sorted(set(vals), key=order_key) if all(isinstance(v, frozenset) for v in vals) else frozenset(vals)
            elif op == "mapply":
                V[n["var"]] = frozenset(e for v in vals for e in v)
            elif op == "extract":
                V[n["var"]] = items[[bool(v) for v in vals].index(True)]
            elif op in ("argmax", "argmin"):
                best = max(vals) if op == "argmax" else min(vals)
                V[n["var"]] = items[vals.index(best)]
            else:
                V[n["var"]] = max(vals) if op == "valmax" else min(vals)
        elif op == "merge":
            V[n["var"]] = frozenset(e for o in V[n["src"]] for e in o)
        elif op == "size":
            V[n["var"]] = len(V[n["src"]])
        elif op in ("remove", "insert"):
            item, objs = V[n["item"]], V[n["src"]]
            V[n["var"]] = [o for o in objs if o != item] if op == "remove" else sorted(set(objs) | {item}, key=order_key)
        elif op in ("difference", "combine"):
            a, b = V[n["src"]], V[n["src2"]]
            V[n["var"]] = [o for o in a if o not in set(b)] if op == "difference" else sorted(set(a) | set(b), key=order_key)
        else:
            raise ValueError(op)
    return V[ret]


# ---------------------------------------------------------------- jobs ---------------------------------------------------------------
def make_plan(name: str, grid):
    try:
        return AtomicPlan(typed_steps.SOURCE["programs"][name], grid, load_constants=True, cells_iter=CFG.get("cells_iter", False),
                          body_grids=CFG.get("body_grids", False), max_body=8 if CFG.get("body8") else 4), None
    except ProgramRaises as x:
        return None, f"program raises ({x})"
    except Exception as x:                                 # a bug of this planner: reported, never hidden
        return None, f"planner error {type(x).__name__}: {x}"


def pair_result(name: str, grid, out, s: int, plan=None):
    """(status, cone nodes as (op, type, text), learned steps, all nodes, plan)."""
    if plan is None:
        plan, err = make_plan(name, grid)
        if plan is None:
            return err, None, 0, 0, None
    if plan.status != "ok":
        return plan.status, None, 0, 0, plan
    if plan.R[plan.ret]["val"] != out:
        return "program output differs", None, 0, 0, plan
    if not grid_fits(grid, s) or not grid_fits(out, s):
        return f"pair larger than {s}x{s}", None, 0, 0, plan
    cone = plan.cone()
    for n in cone:
        why = plan.node_fits(n, s)
        if why:
            return f"value does not fit: {why}", None, 0, 0, plan
    try:
        got = replay(cone, plan.ret, grid)
    except Exception:
        return "replay raises", None, 0, 0, plan
    if got != out:
        return "replay differs", None, 0, 0, plan
    ops = [(n["op"], n["type"], n["text"]) for n in cone if n["op"] in LEARNED]
    return "ok", ops, len(ops), sum(1 for n in cone if n["op"] != "items"), plan


def arc_task(job):
    """All pairs of one ARC training task, at S = 16 and S = 30; and the first pair's plan replayed on every pair."""
    name, pairs = job
    out = {"task": name, "pairs": []}
    first = None
    events = Counter()
    for kind_, grid, target in pairs:
        plan, err = make_plan(name, grid)
        row = {"kind": kind_}
        if plan is not None:
            events.update({f"{p} over {c}": 1 for (p, c) in plan.events})
        for s in (16, 30):
            st, ops, learned, alln, _ = pair_result(name, grid, target, s, plan) if plan is not None else (err, None, 0, 0, None)
            row[s] = {"status": st, "ops": ops, "learned": learned, "nodes": alln}
        if plan is not None and row[30]["status"] == "ok" and first is None:
            first = (plan.cone(), plan.ret)
        out["pairs"].append(row)
    cross = None
    if first is not None:
        cross = True
        for kind_, grid, target in pairs:
            try:
                cross &= replay(first[0], first[1], grid) == target
            except Exception:
                cross = False
    out["cross"] = cross
    out["events"] = dict(events)
    return out


def rearc_task(job):
    """The operations of one re-ARC task: every learned step of the plans of its examples whose values all fit S by S (examples
    with inputs at most 16 by 16 and S = 16, or examples of any size and S = 30)."""
    name, grids, s = job
    ops = Counter()
    status = Counter()
    for grid in grids:
        plan, err = make_plan(name, grid)
        if plan is None:
            status[err] += 1
            continue
        status[plan.status] += 1
        for n in plan.nodes:
            if n["op"] in LEARNED and plan.node_fits(n, s) is None:
                ops[(n["op"], n["type"], n["text"])] += 1
    return name, ops, status


def init(cfg, source):
    CFG.update(cfg)
    typed_steps.SOURCE.update(source)


# ---------------------------------------------------------------- today's plans, for comparison -------------------------------------
def old_pair(job):
    import typed_chain_b
    return typed_chain_b.plan_pair(job)


def old_init(source, names):
    typed_steps.SOURCE.update(source)
    typed_steps.SOURCE["name_of"] = names
    typed_steps.SOURCE["load_constants"] = True


def reference(arc, names, source, steps_file: Path, processes: int) -> dict:
    """typed_plan.Plan(load_constants=True) on the same pairs (typed_chain_b.plan_pair), with its step file's vocabulary."""
    def as_tuple(a):
        return tuple(tuple(int(c) for c in r if c != PAD) for r in a if (r != PAD).any())

    jobs = [(int(t), k, i, as_tuple(arc[f"{k}_inputs"][i]), as_tuple(arc[f"{k}_outputs"][i]))
            for k in ("demo", "test") for i, t in enumerate(arc[f"{k}_task"]) if names[int(t)] in source["programs"]]
    with Pool(processes, initializer=old_init, initargs=(source, names)) as pool:
        pairs = pool.map(old_pair, jobs, chunksize=2)
    with np.load(steps_file) as f:
        index = {(int(ty), str(o)): k for k, (ty, o) in enumerate(zip(f["op_type"], f["ops"]))}
        op_task = defaultdict(set)
        for o, t in zip(f["op"], f["task"]):
            op_task[int(o)].add(int(t))
    total, ok, ops, lens = Counter(), Counter(), defaultdict(set), defaultdict(list)
    for p in pairs:
        total[p[0]] += 1
        if p[3] == "ok":
            ok[p[0]] += 1
            ops[p[0]] |= {(s["type"], s["text"]) for s in p[4] if "text" in s}
            if p[1] == "demo":
                lens[p[0]].append(len(p[4]))
    planned = {names[t] for t in total if ok[t] == total[t]}
    trained = {names[t] for t in total if ok[t] == total[t] and all(o in index for o in ops[t])}
    shared = {names[t] for t in total if names[t] in trained and all(len(op_task[index[o]]) >= 2 for o in ops[t])}
    return {"planned": sorted(planned), "encodable": sorted(trained), "shared": sorted(shared), "lens": {names[t]: v for t, v in lens.items()},
            "operations": len(index), "single-task operations": sum(1 for o in index.values() if len(op_task[o]) == 1)}


# ---------------------------------------------------------------- main ---------------------------------------------------------------
def category(reason: str) -> str:
    """A reason with its details folded, for counting."""
    for pre in ("program raises", "pair larger than", "planner error"):
        if reason.startswith(pre):
            return pre
    return reason.split(" (")[0]


def quart(xs):
    xs = sorted(xs)
    if not xs:
        return None
    return [xs[len(xs) // 4], xs[len(xs) // 2], xs[3 * len(xs) // 4]]


def details_tasks(res: dict) -> list:
    return res["_tasks"]


def run_variant(cfg: dict, args, arc_jobs, rearc_jobs, rearc_jobs30, names, validation, source) -> dict:
    t0 = time.time()
    with Pool(args.processes, initializer=init, initargs=(cfg, source)) as pool:
        tasks = pool.map(arc_task, arc_jobs, chunksize=1)
        vocab = pool.map(rearc_task, rearc_jobs, chunksize=1)
        vocab30 = pool.map(rearc_task, rearc_jobs30, chunksize=1)
    tasks30 = defaultdict(set)
    for name, ops, _ in vocab30:
        for (_, ty, tx) in ops:
            tasks30[(ty, tx)].add(name)
    shared30 = {o for o, ts in tasks30.items() if len(ts) >= 2}
    op_tasks = defaultdict(set)
    rearc_status = Counter()
    for name, ops, status in vocab:
        for o in ops:
            op_tasks[o].add(name)
        rearc_status.update(status)
    vocab_ops = {(ty, tx) for (_, ty, tx) in op_tasks}
    text_tasks = defaultdict(set)
    for (_, ty, tx), ts in op_tasks.items():
        text_tasks[(ty, tx)] |= ts
    shared = {o for o, ts in text_tasks.items() if len(ts) >= 2}
    held = set(validation)
    allowed = {o for o in shared if not text_tasks[o] <= held}

    result = {"config": cfg, "seconds": None}
    by_task = {t["task"]: t for t in tasks}
    enc = {}
    for s in (16, 30):
        ok = [t["task"] for t in tasks if t["pairs"] and all(p[s]["status"] == "ok" for p in t["pairs"])]
        enc[s] = ok
    arc_ops = Counter()
    for t in enc[16]:
        for o in {(ty, tx) for p in by_task[t]["pairs"] for (_, ty, tx) in p[16]["ops"]}:
            arc_ops[o] += 1
    ops_of = {t: {(ty, tx) for p in by_task[t]["pairs"] for (_, ty, tx) in p[16]["ops"]} for t in enc[16]}
    in_vocab = [t for t in enc[16] if ops_of[t] <= vocab_ops]
    only_shared = [t for t in enc[16] if ops_of[t] <= shared]
    ops_of30 = {t: {(ty, tx) for p in by_task[t]["pairs"] for (_, ty, tx) in p[30]["ops"]} for t in enc[30]}
    only_shared30 = [t for t in enc[30] if ops_of30[t] <= shared30]
    # validation: demonstration pairs only, operations shared and not owned by validation tasks alone (typed_think.search)
    reach = []
    for t in validation:
        d = [p for p in by_task[t]["pairs"] if p["kind"] == "demo"]
        if d and all(p[16]["status"] == "ok" for p in d) and all((ty, tx) in allowed for p in d for (_, ty, tx) in p[16]["ops"]):
            reach.append(t)
    lens = [p[16]["learned"] for t in enc[16] for p in by_task[t]["pairs"] if p["kind"] == "demo"]
    nodes = [p[16]["nodes"] for t in enc[16] for p in by_task[t]["pairs"] if p["kind"] == "demo"]

    def first_reason(t, s):
        ps = by_task[t]["pairs"]
        bad = [p[s]["status"] for p in ps if p[s]["status"] != "ok"]
        return Counter(bad).most_common(1)[0][0] if bad else None

    reasons16 = Counter(category(first_reason(t, 16)) for t in names if t not in enc[16])
    reasons30 = Counter(category(first_reason(t, 30)) for t in names if t not in enc[30])
    events = Counter()
    for t in tasks:
        for e in t["events"]:
            events[e] += 1
    single_texts = sum(1 for o, ts in text_tasks.items() if len(ts) == 1)
    result.update({
        "unique atomic operation texts (re-ARC vocabulary)": len(text_tasks),
        "of them used by one re-ARC task only": single_texts,
        "shared operations (>= 2 re-ARC tasks)": len(shared),
        "unique atomic operation texts in plans of encodable ARC tasks": len(arc_ops),
        "operations by type in the vocabulary (select, query, transform, next object)": [sum(1 for (ty, _) in text_tasks if ty == k) for k in range(4)],
        "encodable ARC training tasks, any size up to 30x30": len(enc[30]),
        "encodable ARC training tasks, 16x16": len(enc[16]),
        "  of them with every operation in the re-ARC vocabulary": len(in_vocab),
        "  of them with every operation shared by >= 2 re-ARC tasks": len(only_shared),
        "unique atomic operation texts, vocabulary from re-ARC examples of any size (values fit 30x30)": len(tasks30),
        "  of them shared by >= 2 re-ARC tasks": len(shared30),
        "encodable up to 30x30 with every operation shared (that vocabulary)": len(only_shared30),
        "encodable 16x16 whose first pair's plan replays right on every pair": sum(1 for t in enc[16] if by_task[t]["cross"]),
        "validation tasks whose own plan is inside the shared vocabulary": f"{len(reach)}/{len(validation)}",
        "validation tasks reachable": reach,
        "validation tasks encodable 16x16 (any vocabulary)": sum(1 for t in validation if t in enc[16]),
        "plan length in learned atomic steps, quartiles (demo pairs of encodable 16x16 tasks)": quart(lens),
        "plan length in all nodes incl. joins and fixed, quartiles": quart(nodes),
        "plan length 90th percentile and max (learned steps)": [sorted(lens)[int(0.9 * len(lens))], max(lens)] if lens else None,
        "unencodable at 16x16, by reason (tasks, first pair's most common reason)": dict(reasons16.most_common()),
        "unencodable at 30x30, by reason": dict(reasons30.most_common()),
        "higher-order calls by primitive and container (tasks that meet it on some ARC pair)": dict(events.most_common()),
        "re-ARC example plans by status": dict(rearc_status.most_common(25)),
        "encodable tasks 16x16": enc[16],
        "encodable tasks 16x16, shared operations only": only_shared,
        "encodable tasks 30x30": enc[30],
        "seconds": round(time.time() - t0, 1),
    })
    result["_tasks"] = tasks
    result["_text_tasks"] = {f"{ty}|{tx}": sorted(ts) for (ty, tx), ts in text_tasks.items()}
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dsl", type=Path, default=Path("/data/minjun_dev/toy-NEO/arc/re-arc"))
    p.add_argument("--arc", type=Path, default=Path("data/arc/arc_training_30.npz"))
    p.add_argument("--rearc", type=Path, default=Path("data/arc/rearc_train_30.npz"))
    p.add_argument("--per-task", type=int, default=40, help="re-ARC examples planned per task for the vocabulary")
    p.add_argument("--processes", type=int, default=200)
    p.add_argument("--validation", nargs="*", default=['1fad071e', '228f6490', '29623171', '2bcee788', '3c9b0459', '445eab21', '48d8fb45', '49d1d64f', '56ff96f3', '6fa7a44f', '760b3cac', '7fe24cdd', '8be77c9e', '941d9a10', '95990924', '9ecd008a', 'a79310a0', 'b230c067', 'b548a754', 'b6afb2da', 'b94a9452', 'bb43febb', 'c3e719e8', 'c59eb873', 'd23f8c26', 'd2abd087', 'd43fd935', 'd4a91cb9', 'e9614598', 'ea32f347'],
                   help="the 30 validation tasks of runs/think_ei_r1/programmer.pt")
    p.add_argument("--variants", nargs="*", default=["base", "cells_iter", "wide_small", "split_both", "body8", "cells_iter+wide_small+split_both",
                                                     "cells_iter+wide_small+split_both+body8+body_grids"],
                   help="base, or options joined by +: cells_iter (set operations over the cells of a selection), wide_small (small values in "
                        "[-1024, 1024]), split_both (a filter by fork(both, p, q) becomes a filter by p then a filter by q), body8 (per-object "
                        "bodies up to 8 atomic steps), body_grids (grids as per-object values)")
    p.add_argument("--steps-old", type=Path, default=Path("data/arc/typed_steps16_bc.npz"), help="today's step file with constants as registers")
    p.add_argument("--out", type=Path)
    p.add_argument("--details", type=Path, help="per-task statuses and the vocabulary, as JSON")
    args = p.parse_args()
    text = (args.dsl / "verifiers.py").read_text()
    source = {"dsl": (args.dsl / "dsl.py").read_text(),
              "programs": {node.name[7:]: ast.get_source_segment(text, node) for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_")}}
    typed_steps.SOURCE.update(source)
    with np.load(args.arc) as f:
        arc = {k: f[k] for k in f.files}
    names = [str(n) for n in arc["names"]]

    def as_tuple(a):
        return tuple(tuple(int(c) for c in r if c != PAD) for r in a if (r != PAD).any())

    arc_jobs = []
    for t, name in enumerate(names):
        if name not in source["programs"]:
            continue
        pairs = [(k, as_tuple(arc[f"{k}_inputs"][i]), as_tuple(arc[f"{k}_outputs"][i])) for k in ("demo", "test") for i in np.flatnonzero(arc[f"{k}_task"] == t)]
        arc_jobs.append((name, pairs))
    with np.load(args.rearc) as f:
        inputs, shapes, task, rnames = f["inputs"], f["shapes"], f["task"], [str(n) for n in f["names"]]
    rearc_jobs = []
    for t, name in enumerate(rnames):
        if name not in source["programs"]:
            continue
        picked = [i for i in np.flatnonzero(task == t) if shapes[i][0] <= 16 and shapes[i][1] <= 16][: args.per_task]
        rearc_jobs.append((name, [tuple(tuple(int(c) for c in r) for r in inputs[i, : int(shapes[i][0]), : int(shapes[i][1])]) for i in picked]))
    rearc_jobs30 = []
    for t, name in enumerate(rnames):
        if name in source["programs"]:
            picked = np.flatnonzero(task == t)[: args.per_task]
            rearc_jobs30.append((name, [tuple(tuple(int(c) for c in r) for r in inputs[i, : int(shapes[i][0]), : int(shapes[i][1])]) for i in picked], 30))
    rearc_jobs = [(n, g, 16) for n, g in rearc_jobs]
    rearc_jobs.sort(key=lambda j: -len(j[1]))
    configs = {}
    for v in args.variants:
        configs[v] = {} if v == "base" else {k: True for k in v.split("+")}
    report, details = {"ARC training tasks with a program": len(arc_jobs), "re-ARC examples planned per task (inputs at most 16x16)": args.per_task}, {}
    old = reference(arc, names, source, args.steps_old, args.processes)
    report["today (typed_plan.Plan, load_constants=True, step file " + str(args.steps_old) + ")"] = {
        "operations": old["operations"], "single-task operations": old["single-task operations"], "planned ARC tasks (all pairs, 16x16)": len(old["planned"]),
        "encodable (every operation in the step file)": len(old["encodable"]), "encodable with shared operations only": len(old["shared"]),
        "plan length in nodes, quartiles (demo pairs of encodable tasks)": quart([x for t in old["encodable"] for x in old["lens"][t]])}
    for v in args.variants:
        res = run_variant(configs[v], args, arc_jobs, rearc_jobs, rearc_jobs30, names, args.validation, source)
        enc = set(res["encodable tasks 16x16"])
        res["comparison with today's plans"] = {
            "atomic encodable that today's planner also plans": len(enc & set(old["planned"])),
            "atomic encodable that today's planner does not plan": sorted(enc - set(old["planned"])),
            "shared-only tasks, atomic or today's (per task, whichever plan is all shared)": len(set(res["encodable tasks 16x16, shared operations only"]) | set(old["shared"])),
            "on the tasks both encode: today's plan length in nodes, quartiles": quart([x for t in enc & set(old["encodable"]) for x in old["lens"][t]]),
            "on the same tasks: atomic plan length in learned steps, quartiles": quart([p[16]["learned"] for t in details_tasks(res) if t["task"] in enc & set(old["encodable"]) for p in t["pairs"] if p["kind"] == "demo"]),
            "on the same tasks: atomic plan length in all nodes, quartiles": quart([p[16]["nodes"] for t in details_tasks(res) if t["task"] in enc & set(old["encodable"]) for p in t["pairs"] if p["kind"] == "demo"]),
        }
        details[v] = {"tasks": res.pop("_tasks"), "vocabulary": res.pop("_text_tasks")}
        report[v] = res
        short = {k: x for k, x in res.items() if not k.startswith("encodable tasks") and not k.startswith("higher-order") and not k.startswith("re-ARC") and "30x30, by reason" not in k}
        short = {k: (dict(list(x.items())[:14]) if isinstance(x, dict) else x) for k, x in short.items()}
        print(json.dumps({v: short}, indent=1), flush=True)
    table = {}
    for v, det in details.items():
        for t in det["tasks"]:
            bad = [p["16"]["status"] if "16" in p else p[16]["status"] for p in t["pairs"]]
            bad = [b for b in bad if b != "ok"]
            table.setdefault(t["task"], {})[v] = Counter(bad).most_common(1)[0][0] if bad else "ok"
    report["per task: 16x16 status by variant (ok, or the most common reason among its failing pairs)"] = table
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))
    if args.details:
        args.details.write_text(json.dumps(details))


if __name__ == "__main__":
    main()
