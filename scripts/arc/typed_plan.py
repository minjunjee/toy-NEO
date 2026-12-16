#!/usr/bin/env python3
"""Phase B of the typed state (docs/reports/2026-12-16-arc-typed-state-design.md): a solution program as a plan of steps whose
registers are grids, selections, small values and lists of objects.

Phase A wrote every computation on sets of objects out inside the operation of the step that used it, so those operations were long
and belonged to one task. Here a set of objects is a register, a list of selections in a fixed order, and the work on it becomes
steps of three sorts:

  split     makes a list of objects from grids, selections and small values (objects, partition, fgpartition, frontiers, and any
            other call whose value is a set of cells sets and that reads no list). The model learns it as a selector run again and
            again: it reads the step's registers and the cells already taken, and outputs the next object, or nothing when no
            object is left. The list's order is the order of each object's first cell in row-major order, then size; disjoint
            objects never tie, and the next object is the one holding the first cell not yet taken.
  per-object steps
            a set operation that applies a function to every object (sfilter, apply, argmax, argmin, extract, valmax, valmin) runs
            the function on each object as an ordinary step whose operation is the function applied to a selection, so
            sfilter(S, matcher(size, ONE)) runs matcher(size, ONE)(<cells0>) on each object; those are the same operations as
            single steps elsewhere. sizefilter, colorfilter, mfilter and mapply are rewritten to sfilter, apply and merge first.
  fixed combination
            what joins the per-object results is not learned: keep the objects whose truth value is true, the first object with the
            largest or smallest score in list order, the first true one, the largest score, the union (merge), the count (size);
            and the set algebra of lists: remove or insert one object, difference and union of two lists.

A list becomes a register only when this works exactly: every fixed combination gives the program's own value (ties broken by list
order must agree with the program), the list holds at most 30 objects, and apply makes selections. Where it does not, and wherever
a list is read in another way (first, other, order, a function that holds a list), the computation falls back to Phase A: the list
is written out inside the operation that reads it. So a plan covers at least what Phase A covered.

Plan nodes, in program order, each a dict with "op" and "var":
  A        a step on grids, selections and small values; "var" names its value
  split    "var" a list
  sfilter, apply, argmax, argmin, extract, valmax, valmin
           "src" the list read, "fn" the function's expression, "vals" its value on each object of the list
  merge, size
           "src"
  remove, insert
           "src" the list, "item" the selection taken out or put in
  difference, combine
           "src", "src2"
"""
from __future__ import annotations

import ast
import copy

import numpy as np

from trace_memory import kind_of
from typed_steps import EMPTY, PAD, SOURCE, S, grid_array, mask_array, small_tokens

KEPT = {"grid", "cells", "small", "sets"}
TYPE = {"cells": 0, "small": 1, "grid": 2}
SPLIT = 3
SPLITTERS = {"objects", "partition", "fgpartition", "frontiers"}
SET_ARG = {"sfilter": 0, "apply": 1, "argmax": 0, "argmin": 0, "extract": 0, "valmax": 0, "valmin": 0, "merge": 0, "size": 0,
           "remove": 1, "insert": 1, "difference": 0, "combine": 0}
FN_ARG = {"sfilter": 1, "apply": 0, "argmax": 1, "argmin": 1, "extract": 1, "valmax": 1, "valmin": 1}
JMAX = 30
OBJ = "__obj__"
_NS: dict = {}


class Unsupported(Exception):
    pass


class Inline(Exception):
    """This list computation stays written out inside the operations that read it, as in Phase A."""


def kind(v) -> str:
    k = kind_of(v)
    if k == "small" and isinstance(v, tuple) and len(v) and all(isinstance(r, tuple) for r in v):
        return "grid"                                   # a grid of at most 2 by 2, as in typed_steps.kind
    return k


def cell_of(e):
    return e[1] if isinstance(e[1], tuple) else e


def order_key(obj):
    """The list order: the object's first cell in row-major order, then its size, then its entries."""
    return (min(cell_of(e) for e in obj), len(obj), tuple(sorted(map(repr, obj))))


def mask_key(layer: np.ndarray):
    """The same order on selection layers, for the lists the model makes."""
    nz = np.flatnonzero(layer.reshape(-1))
    return (int(nz[0]) if len(nz) else 10**9, len(nz), layer.tobytes())


def call(name: str, args: list) -> ast.Call:
    return ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=args, keywords=[])


CONSTANTS = {"ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN", "NEG_ONE", "NEG_TWO", "ORIGIN", "UNITY",
             "DOWN", "RIGHT", "UP", "LEFT", "NEG_UNITY", "UP_RIGHT", "DOWN_LEFT", "ZERO_BY_TWO", "TWO_BY_ZERO", "TWO_BY_TWO", "THREE_BY_THREE"}


class Plan:
    def __init__(self, program: str, grid, load_constants: bool = False) -> None:
        if not _NS:
            exec(compile(SOURCE["dsl"], "dsl.py", "exec"), _NS)
        self.scope = dict(_NS)
        self.scope["I"] = grid
        self.kinds, self.made, self.values, self.lists = {"I": "grid"}, {}, {"I": grid}, {}
        self.nodes: list = []
        self.temps = 0
        self.ret = None
        for statement in ast.parse(program).body[0].body:
            if isinstance(statement, ast.Return):
                self.ret = statement.value.id if isinstance(statement.value, ast.Name) else None
                break
            if not isinstance(statement, ast.Assign):
                raise Unsupported("statement")
            var = statement.targets[0].id
            value_node = copy.deepcopy(statement.value)
            if load_constants:
                # a numeric or direction constant of the language is read from the state: one step makes it, as a small value
                # (scripts/arc/trace_memory.py --load-constants); T and F stay in the operation
                plan = self

                class Load(ast.NodeTransformer):
                    def visit_Name(self, n):
                        if n.id in CONSTANTS:
                            reg = "_c_" + n.id
                            if reg not in plan.kinds:
                                plan.scope[reg], plan.kinds[reg], plan.made[reg], plan.values[reg] = plan.scope[n.id], "small", ast.Name(id=n.id, ctx=ast.Load()), plan.scope[n.id]
                                plan.nodes.append({"op": "A", "var": reg})
                            return ast.Name(id=reg, ctx=ast.Load())
                        return n
                value_node = Load().visit(value_node)
            node = self.reduce(value_node, var)
            if isinstance(node, ast.Name) and node.id == var:
                continue                                 # the whole statement was one split or set step
            value = self.eval(node)
            k = kind(value)
            self.scope[var], self.kinds[var], self.made[var], self.values[var] = value, k, node, value
            if k == "sets":
                self.kinds[var] = "listx"                # a list that is not a register: written out where it is read
            if k in TYPE:
                self.nodes.append({"op": "A", "var": var})

    def eval(self, node):
        return eval(compile(ast.fix_missing_locations(ast.Expression(copy.deepcopy(node))), "<plan>", "eval"), self.scope)

    def is_list(self, a) -> bool:
        return isinstance(a, ast.Name) and self.kinds.get(a.id) == "sets"

    def reads_list(self, node) -> bool:
        return any(isinstance(n, ast.Name) and self.kinds.get(n.id) == "sets" for n in ast.walk(node))

    def reduce(self, node, name=None):
        """Post-order: every call that makes a list or works on one becomes a node of its own and is replaced by its name."""
        if not isinstance(node, ast.Call):
            return node
        if isinstance(node.func, ast.Call):
            node.func = self.reduce(node.func)
        node.args = [self.reduce(a) for a in node.args]
        orig = node
        try:
            f = node.func.id if isinstance(node.func, ast.Name) else None
            if f == "sizefilter" and self.is_list(node.args[0]):
                node = call("sfilter", [node.args[0], call("matcher", [ast.Name(id="size", ctx=ast.Load()), node.args[1]])])
            elif f == "colorfilter" and self.is_list(node.args[0]):
                node = call("sfilter", [node.args[0], call("matcher", [ast.Name(id="color", ctx=ast.Load()), node.args[1]])])
            elif f == "mfilter" and self.is_list(node.args[0]):
                node = call("merge", [self.pull(call("sfilter", node.args), "sfilter")])
            elif f == "mapply" and self.is_list(node.args[1]):
                node = call("merge", [self.pull(call("apply", node.args), "apply")])
            f = node.func.id if isinstance(node.func, ast.Name) else None
            if f in ("remove", "insert"):
                if self.is_list(node.args[1]) and isinstance(node.args[0], ast.Name) and self.kinds.get(node.args[0].id) == "cells":
                    return self.pull(node, f, name)
            elif f in ("difference", "combine"):
                if self.is_list(node.args[0]) and self.is_list(node.args[1]):
                    return self.pull(node, f, name)
            elif f in SET_ARG and self.is_list(node.args[SET_ARG[f]]):
                return self.pull(node, f, name)
            value = self.eval(node)
            if (kind(value) == "sets" or f in SPLITTERS) and not self.reads_list(node):
                return self.pull(node, "split", name)
        except Inline:
            return orig
        return node

    def pull(self, node, op: str, name=None) -> ast.Name:
        if name is None:
            name = f"_t{self.temps}"; self.temps += 1
        value = self.eval(node)
        entry = {"op": op, "var": name}
        if op == "split":
            if not isinstance(value, frozenset) or not all(isinstance(o, frozenset) and o and all(isinstance(e, tuple) and len(e) == 2 for e in o) for o in value):
                raise Inline("split value")
            if len(value) > JMAX:
                raise Inline("more objects than the list holds")
            if any(mask_array(o) is None for o in value):
                raise Inline("an object does not fit")
            listed, k = sorted(value, key=order_key), "sets"
        else:
            src = node.args[SET_ARG[op]].id
            items = self.lists[src]
            entry["src"] = src
            if op in FN_ARG:
                fn_node = node.args[FN_ARG[op]]
                fn = self.eval(fn_node)
                vals = [fn(o) for o in items]
                fits = (lambda v: kind(v) == "cells" and mask_array(v) is not None) if op == "apply" else (lambda v: small_tokens(v) is not None)
                if not all(fits(v) for v in vals):
                    raise Inline("a per-object value does not fit")
                entry["fn"], entry["vals"] = fn_node, vals
            if op == "sfilter":
                listed, k = [o for o, v in zip(items, vals) if v], "sets"
                ok = frozenset(listed) == value
            elif op == "apply":
                if not all(kind(v) == "cells" and all(isinstance(e, tuple) and len(e) == 2 for e in v) for v in vals) or any(not v for v in vals):
                    raise Inline("apply that does not make selections")
                listed, k = sorted(set(vals), key=order_key), "sets"
                ok = frozenset(vals) == value
            elif op in ("argmax", "argmin", "extract"):
                if not items:
                    raise Inline("pick from an empty list")
                if op == "extract":
                    hits = [i for i, v in enumerate(vals) if v]
                    i = hits[0] if hits else -1
                else:
                    best = max(vals) if op == "argmax" else min(vals)
                    i = vals.index(best)
                listed, k = None, "cells"
                ok = i >= 0 and items[i] == value
                value = items[i] if ok else value
            elif op in ("valmax", "valmin"):
                if not items:
                    raise Inline("score of an empty list")
                listed, k = None, "small"
                ok = (max(vals) if op == "valmax" else min(vals)) == value
            elif op in ("remove", "insert"):
                entry["item"] = node.args[0].id
                item = self.values[entry["item"]]
                listed = [o for o in items if o != item] if op == "remove" else sorted(set(items) | {item}, key=order_key)
                if len(listed) > JMAX:
                    raise Inline("more objects than the list holds")
                k, ok = "sets", frozenset(listed) == value
            elif op in ("difference", "combine"):
                entry["src2"] = node.args[1].id
                other = self.lists[entry["src2"]]
                listed = [o for o in items if o not in set(other)] if op == "difference" else sorted(set(items) | set(other), key=order_key)
                if len(listed) > JMAX:
                    raise Inline("more objects than the list holds")
                k, ok = "sets", frozenset(listed) == value
            elif op == "merge":
                listed, k = None, "cells"
                ok = frozenset(e for o in items for e in o) == value
            else:                                         # size
                listed, k = None, "small"
                ok = len(items) == value and small_tokens(value) is not None
            if not ok:
                raise Inline(f"{op} disagrees with the program")
        self.scope[name], self.kinds[name], self.made[name], self.values[name] = value, k, node, value
        if listed is not None:
            self.lists[name] = listed
        self.nodes.append(entry)
        return ast.Name(id=name, ctx=ast.Load())

    # ---- operations and encodings ---------------------------------------------------------------------------------------
    def expand(self, node, kinds=None):
        """typed_steps.expand; a list read by a learned step is written out inside its operation, as in Phase A."""
        kinds = kinds or self.kinds
        slots: dict = {"grid": [], "cells": [], "small": []}
        made = self.made

        class Expand(ast.NodeTransformer):
            def visit_Name(self, n):
                if n.id not in kinds:
                    return n
                if n.id == "I" or kinds[n.id] in TYPE:
                    k = kinds[n.id]
                    if n.id not in slots[k]:
                        slots[k].append(n.id)
                    return ast.Name(id=f"<{k}{slots[k].index(n.id)}>", ctx=ast.Load())
                return self.visit(copy.deepcopy(made[n.id]))

        return ast.unparse(Expand().visit(copy.deepcopy(node))), slots

    def operation(self, entry):
        """(type, text, slots) of the learned step of a node; per-object steps read the object as the selection named __obj__."""
        if entry["op"] == "A":
            text, slots = self.expand(self.made[entry["var"]])
            typ = TYPE[self.kinds[entry["var"]]]
        elif entry["op"] == "split":
            text, slots = self.expand(self.made[entry["var"]])
            typ = SPLIT
        elif entry["op"] in FN_ARG:
            kinds = dict(self.kinds); kinds[OBJ] = "cells"
            text, slots = self.expand(ast.Call(func=entry["fn"], args=[ast.Name(id=OBJ, ctx=ast.Load())], keywords=[]), kinds)
            first = entry["vals"][0] if entry["vals"] else None
            typ = 0 if entry["op"] == "apply" else 1
            if first is not None and typ == 1 and kind(first) != "small":
                raise Unsupported("per-object value")
        else:
            return None
        if len(slots["grid"]) > 2 or len(slots["cells"]) > 2 or len(slots["small"]) > 2:
            # too many registers: write the values made inside this statement's set steps out again, as Phase A did
            kinds = dict(self.kinds)
            if entry["op"] in FN_ARG:
                kinds[OBJ] = "cells"
            for v in kinds:
                if (v.startswith("_t") or v.startswith("_c_")) and kinds[v] in TYPE:
                    kinds[v] = "inline"
            node = self.made[entry["var"]] if entry["op"] in ("A", "split") else ast.Call(func=entry["fn"], args=[ast.Name(id=OBJ, ctx=ast.Load())], keywords=[])
            text, slots = self.expand(node, kinds)
            if len(slots["grid"]) > 2 or len(slots["cells"]) > 2 or len(slots["small"]) > 2:
                raise Unsupported("registers")
        return typ, text, slots

    def reads(self, entry) -> list:
        if entry["op"] in ("merge", "size", "remove", "insert", "difference", "combine"):
            return [entry[k] for k in ("src", "src2", "item") if k in entry]
        _, _, slots = self.operation(entry)
        out = [u for k in ("grid", "cells", "small") for u in slots[k] if u != OBJ]
        return out + ([entry["src"]] if "src" in entry else [])

    def cone(self) -> list:
        """The nodes the returned value depends on, in program order."""
        by_var = {e["var"]: e for e in self.nodes}
        need, todo = set(), [self.ret]
        while todo:
            v = todo.pop()
            if v in need or v == "I" or v not in by_var:
                continue
            need.add(v)
            todo.extend(self.reads(by_var[v]))
        return [e for e in self.nodes if e["var"] in need]


def encode_value(v, k: str):
    if k == "grid":
        return grid_array(v)
    if k == "cells":
        return mask_array(v)
    return small_tokens(v)


def inputs(slots: dict, value_of) -> tuple | None:
    """Arrays of the registers a step reads; value_of(name) gives an array or None."""
    grids = np.full((2, S, S), PAD, dtype=np.uint8); masks = np.zeros((2, S, S), dtype=np.uint8); smalls = np.full((2, 2), EMPTY, dtype=np.uint8)
    for k, arr in (("grid", grids), ("cells", masks), ("small", smalls)):
        for i, u in enumerate(slots[k]):
            a = value_of(u, k)
            if a is None:
                return None
            arr[i] = a
    return grids, masks, smalls
