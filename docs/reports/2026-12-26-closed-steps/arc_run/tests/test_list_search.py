"""test_list_search.py      processor, seconds: the logic of tree/src/list_search.py with steps made by hand in place of the network, on the real ARC training task b2862040 (things with a hole become 8).
A first code is a rule that chooses things, a second code a rule that changes them; every other code marks or paints at random. Checked: the right list is found, holds and gives the right answer, also through turned and recoloured views;
a wrong code is refused; a list that is best for the others but misses the one left out is refused; the submission changes in the second attempt only."""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import env  # noqa: F401
import list_search as S
from changed import changed, things
T = json.load(open("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training/b2862040.json")); g = lambda v: np.array(v, np.int8)  # noqa: E731
TASK = {"b2862040": dict(train=[(g(p["input"]), g(p["output"])) for p in T["train"]], test=[g(p["input"]) for p in T["test"]])}; TRUTH = [p["output"] for p in T["test"]]

def hole(x):
    """cells of the things that close in some ground"""
    b = np.bincount(x.ravel(), minlength=10).argmax(); lab, n = things(x, b); out = np.zeros(x.shape, bool)
    for i in range(1, n + 1):
        wall = np.pad(lab == i, 1); free = np.zeros(wall.shape, bool); free[0, 0] = True
        while True:
            q = free.copy(); q[1:] |= free[:-1]; q[:-1] |= free[1:]; q[:, 1:] |= free[:, :-1]; q[:, :-1] |= free[:, 1:]; q &= ~wall
            if (q == free).all(): break
            free = q
        if (~free & ~wall).any(): out |= lab == i
    return out
class Hand:
    """the functions of list_steps.Lists that the search uses. choose: {first code: x -> marks}, change: {second code: (x, marks) -> y}, each with a certainty (log odds)"""
    half = 1
    def __init__(s, choose, change): s.choose, s.change, s.r, s.asks = choose, change, torch.Generator().manual_seed(0), 0
    def asked(s, pictures, shown=None):
        many = torch.tensor([x.size for x in pictures]); return dict(x=torch.from_numpy(np.concatenate([x.ravel() for x in pictures])).long(), many=many, seq=torch.repeat_interleave(torch.arange(len(many)), many), pictures=pictures)
    def flat(s, b, grids): return torch.from_numpy(np.concatenate([np.asarray(v).ravel() for v in grids]))
    def grids(s, b, flat): return [v.reshape(x.shape).numpy() for v, x in zip(flat.split(b["many"].tolist()), b["pictures"])]
    def step1(s, w, b):
        s.asks += len(b["x"]); w = torch.as_tensor(w).expand(len(b["many"])).tolist()
        return torch.cat([torch.from_numpy(np.where(s.choose[c][0](x), 1.0, -1.0).ravel() * s.choose[c][1]) if c in s.choose else torch.randn(x.size, generator=s.r).double() for c, x in zip(w, b["pictures"])]).float()
    def step2(s, d, b, m):
        s.asks += len(b["x"]); d = torch.as_tensor(d).expand(len(b["many"])).tolist(); out = []
        for c, x, k in zip(d, b["pictures"], s.grids(b, m)):
            if c in s.change: out.append(5.0 * torch.nn.functional.one_hot(torch.from_numpy(s.change[c](x, k).astype(np.int64)).flatten(), 10))
            else: out.append(torch.randn(x.size, 10, generator=s.r))
        return torch.cat([o.float() for o in out])
paint = lambda c: lambda x, m: np.where(m, c, x); largest = lambda x: (lambda lab, n: lab == np.bincount(lab[lab > 0]).argmax())(*things(x, np.bincount(x.ravel(), minlength=10).argmax())); every = lambda x: x != np.bincount(x.ravel(), minlength=10).argmax()  # noqa: E731
def run(choose, change, n=1): L = Hand(choose, change); f = S.search(L, TASK, n, 60, say=lambda *a, **k: None); return f["b2862040"], L.asks
marks = [np.array_equal(hole(x), changed(x, y)) for x, y in TASK["b2862040"]["train"]]; assert all(marks), marks; print("b2862040: the rule marks exactly the things with a hole on all", len(marks), "demonstrations")

v, asks = run({17: (hole, 4), 40: (largest, 4), 41: (every, 4)}, {99: paint(8), 7: paint(3), 0: lambda x, m: x}); q = v["views"][0]
assert v["answers"] == TRUTH and (q["lists"][0]["which"], q["lists"][0]["do"]) == (17, 99) and all(q["holds"]) and v["votes"] == [1] * len(TRUTH); print("found [17 has a hole] [99 paint 8], holds for every demonstration left out, right on the test;", asks, "cells asked for,", round(asks / sum(x.size for x, _ in TASK["b2862040"]["train"])), "times the demonstrations")
every8 = [c for c in range(256)]; v, _ = run({17: (hole, 4)}, {c: paint(c) for c in range(10)} | {8: paint(8)}, 8); assert v["answers"] == TRUTH and v["votes"][0] >= 4; print("through 8 turned and recoloured views (the colour to paint is another in each):", v["votes"][0], "votes, right")
for name, choose, change in (("no first code marks the things with a hole", {40: (largest, 4), 41: (every, 4)}, {99: paint(8)}), ("the second code paints 3", {17: (hole, 4)}, {7: paint(3)}), ("all things marked", {41: (every, 4)}, {99: paint(8)})):
    v, _ = run(choose, change); assert v["answers"] == [None] * len(TRUTH) and not v["views"][0]["lists"]; print("refused:", name)
sizes = [x.size for x, _ in TASK["b2862040"]["train"]]; odd = TASK["b2862040"]["train"][int(np.argmax(sizes))][0]      # a rival that is surer and right on all demonstrations but one
rival = lambda x: every(x) if x.shape == odd.shape else hole(x)  # noqa: E731
v, _ = run({17: (hole, 1.5), 60: (rival, 6)}, {99: paint(8)}); q = v["views"][0]; assert q["lists"] and not all(q["holds"]) and v["answers"] == [None] * len(TRUTH); print("refused: right on all, but the best list for the others misses the one left out", q["holds"])
v, _ = run({17: (hole, 4)}, {99: paint(8)}); today = {"b2862040": [{"attempt_1": [[1]], "attempt_2": [[2]]}], "other": [{"attempt_1": [[3]], "attempt_2": [[4]]}]}; new, moved = S.with_lists(today, {"b2862040": v})
assert new["other"] == today["other"] and new["b2862040"] == [{"attempt_1": [[1]], "attempt_2": TRUTH[0]}] and today["b2862040"][0]["attempt_2"] == [[2]] and len(moved) == 1
same, moved = S.with_lists({"b2862040": [{"attempt_1": TRUTH[0], "attempt_2": [[2]]}]}, {"b2862040": v}); assert same["b2862040"][0] == {"attempt_1": TRUTH[0], "attempt_2": [[2]]} and not moved; print("only the second attempt changes, and only where the list says something else than the first")
for x, view in [(TASK["b2862040"]["train"][1][0], w) for w in S.views(17)]: assert S.unseen(S.seen(x, view), view) == x.tolist()
print("every view is undone exactly")

# the time: a made-up clock and a search that takes 2 s and 1 s more for every 100,000 of its cost, on 60 tasks of very different sizes
class Clock:
    now = 0.0
    @staticmethod
    def time(): return Clock.now
class Slow:
    def __init__(self, lists, tasks, view): self.tasks = tasks
    def run(self): Clock.now += 2 + sum(256 * 2.5 * min(x.size for x, _ in v["train"]) + 50 * sum(x.size for x, _ in v["train"]) for v in self.tasks.values()) / 1e5; return {t: dict(marks_repeated=False, lists_that_repeat_all=0, holds=[False], lists=[]) for t in self.tasks}
r, made, said = np.random.default_rng(0), {}, []
for i in range(60): n = int(r.integers(4, 26)); x = np.zeros((n, n), np.int8); x[0, 0], x[2, 2] = 1, 2; y = x.copy(); y[0, 0] = 3; made[str(i)] = dict(train=[(x, y)] * 3, test=[x])
real, S.Search, S.time = (S.Search, S.time), Slow, Clock
for minutes in (100, 10, 5, 2):
    Clock.now = 0.0; said.clear(); f = S.search(None, made, 8, minutes, say=lambda line, **k: said.append(line)); many = sum(len(v["views"]) for v in f.values()); print(f"{minutes} minutes allowed: {Clock.now / 60:.1f} used, {many / len(made):.1f} of 8 views a task"); assert Clock.now <= 60 * minutes and (minutes < 100 or many == 8 * len(made))
S.Search, S.time = real
print("all passed")
