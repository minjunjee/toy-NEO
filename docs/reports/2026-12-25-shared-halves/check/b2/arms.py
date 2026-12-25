"""The questions of an arm, drawn as parts_practice.py draws them (its own code is used), but only with the halves of the arm: which choices, which acts, which joinings.
Arm(file, arm, training): `file` made/train.npz or made/exam.npz. A and B: only joinings of a choice and an act of the arm; C: all practised halves with each other."""
import random, sys
import numpy as np
sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_parts/src")
import parts_practice as PP


class Arm(PP.Parts):
    def __init__(self, file, arm, held=False):
        t = np.load(file); self.t = {k: t[k] for k in t.files}; t = self.t
        cells = t["picture_size"].astype(np.int64).prod(1); self.picture_at = np.concatenate(([0], np.cumsum(cells))); self.first = t["first"]
        owner = np.repeat(np.arange(len(cells)), np.diff(self.first)); self.mark_at = np.concatenate(([0], np.cumsum(cells[owner])))
        self.answer_at = np.concatenate(([0], np.cumsum(t["answer_size"].astype(np.int64).prod(1)))); k = t["answer_key"].astype(np.int64); self.keys = k[:, 0] * 100000 + k[:, 1]; assert (np.diff(self.keys) > 0).all()
        self.of, self.ids, self.task, self.cc, self.cb = t["marks_of"], t["answer"], t["picture_task"], t["choice_class"], t["act_class"]; C, B = t[f"{arm}_choice"], t[f"{arm}_act"]; self.C, self.B = C, B
        self.joined = t["joined"] & C[:, None] & B[None]; self.free = ~t["part_of_task"]
        self.choices = {}
        for c in np.flatnonzero(C):
            at = np.flatnonzero((self.of[:, c] >= 0) & self.free[c][self.task])
            if len(at): self.choices.setdefault(int(self.cc[c]), []).append((int(c), at))
        self.after = {}; e = t["entry"]; e = e[B[e[:, 2]]]
        for i in range(0, len(e), 50000):
            p, w, b = e[i: i + 50000].T; M = (self.of[p] == w[:, None]) & self.joined.T[b] & self.free.T[self.task[p]]; r, c = np.nonzero(M); at = np.searchsorted(r, np.arange(len(p) + 1))
            for n in np.flatnonzero(at[1:] > at[:-1]): self.after.setdefault(int(b[n]), []).append((int(p[n]), int(w[n]), c[at[n]: at[n + 1]].tolist()))
        self.acts = {}
        for b in sorted(self.after): self.acts.setdefault(int(self.cb[b]), []).append(b)
        self._cc, self._cb = sorted(self.choices), sorted(self.acts)

    def answer(self, p, w, b):
        k = int(p) * 100000 + int(self.ids[self.first[p] + w, b]); n = int(np.searchsorted(self.keys, k)); assert self.keys[n] == k; return self._grid(self.t["answers"], self.answer_at[n], self.t["answer_size"][n])

    def question(self, seed, mix=(2, 1, 1)):
        rng = random.Random(seed); form = rng.choices(("choice", "act", "between"), mix)[0]
        for _ in range(4000):
            q = getattr(self, form)(rng)
            if q is None: continue
            shown, asked = self.pairs(q)
            if sum(len(g) * len(g[0]) for p in (*shown, asked) for g in p.values()) <= PP.CELLS_A_SEQUENCE: return q, shown, asked
        raise RuntimeError("no question")
