"""Is a held out part in the training pairs, by name, by what the pairs show, or through a mirrored or recoloured copy?

    python code/check_split.py            reads data/<split>_s<seed>, made by make_data.py
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import numpy as np

import parts
from parts import world

S = world.S
INDEX = np.arange(100).reshape(S, S)
TURNS = [np.rot90(g, k).reshape(-1) for g in (INDEX, INDEX[:, ::-1]) for k in range(4)]
SPOT = {o.mask: i for i, o in enumerate(world.SPOTS)}


def objects_of(x: np.ndarray) -> list[tuple[int, int]]:
    """The objects of a grid: its 8-connected sets of cells that are not background (objects never touch)."""
    left, out = sum(1 << int(k) for k in np.flatnonzero(x)), []
    while left:
        grown = left & -left
        while True:
            more = world.grown(grown) & left
            if more == grown:
                break
            grown = more
        out.append((SPOT[grown], int(x[world.cells_of(grown)[0]])))
        left &= ~grown
    return out


def explained(job):
    """For the first n pairs of a rule, in the view (turn, colours): how many each WHAT part explains, given the changed objects."""
    where, x, y, turn, colours = job
    hits = np.zeros(len(world.WHAT), int)
    for a, b in zip(x, y):
        a, b = colours[a[turn]], colours[b[turn]]
        objects = objects_of(a)
        changed = sum(1 << int(k) for k in np.flatnonzero(a != b))
        picked = tuple(i for i, (s, _) in enumerate(objects) if world.SPOTS[s].grown & changed)
        goal = b.astype(np.uint8).tobytes()
        hits += [world.outcome(w, objects, picked) == goal for w in range(len(world.WHAT))]
    return hits


def main() -> None:
    n, same = 64, np.arange(10)
    everywhere = set()
    for kind in sys.argv[1:] or ("acts", "selections", "thin"):
        for seed in range(3):
            folder = parts.DATA / f"{kind}_s{seed}"
            saved = json.loads((folder / "tests.json").read_text())
            rules, held = [tuple(r) for r in saved["rules"]], parts.held(kind, seed)
            out_what, out_where = [world.WHAT.index(b) for b in held["what"]], [world.WHERE.index(a) for a in held["where"]]
            assert rules == parts.known(kind, seed) and held == saved["held"] and len(set(rules)) == 512
            assert not {b for _, b in rules} & set(out_what) and not {a for a, _ in rules} & set(out_where)
            assert not {tuple(t["rule"]) for t in saved["tests"]} & set(rules)
            x, y = np.load(folder / "train_x.npy", mmap_mode="r"), np.load(folder / "train_y.npy", mmap_mode="r")
            made = world.pairs(rules[:4] + rules[-4:], 512, f"train/{kind}/{seed}", workers=8)               # the generator again: the files are its output
            assert (made[0] == np.concatenate([x[:4, :512], x[-4:, :512]])).all() and (made[1] == np.concatenate([y[:4, :512], y[-4:, :512]])).all()
            with Pool(8) as pool:
                hits = np.stack(pool.map(explained, [(a, x[i, :n], y[i, :n], TURNS[0], same) for i, (a, b) in enumerate(rules)], chunksize=8))
                own = np.array([hits[i, b] for i, (_, b) in enumerate(rules)])
                assert (own == n).all()                                  # the reader of pairs is right: every rule's own part explains all of them
                share = hits[:, out_what] / n
                assert share.max() < 0.9
                worst = np.unravel_index(share.argmax(), share.shape)
                print(f"\n{kind} seed {seed}: names held out: {len(out_what)} what, {len(out_where)} where, none in the 512 rules")
                print(f"  rules all of whose {n} pairs a held out part explains: {int((share == 1).sum())}. Most for one rule: {100 * share.max():.0f}% "
                      f"({world.WHAT[rules[worst[0]][1]]} read as {held['what'][worst[1]]}). Of all pairs, those some held out part explains: {100 * float(share.sum(1).mean()):.1f}%")
                # what a mirrored or recoloured copy of the training rules would have brought in
                came = set()
                one_each = list({b: i for i, (_, b) in enumerate(rules)}.values())
                shift = np.array([0, 2, 3, 4, 5, 6, 7, 8, 9, 1])
                jobs, tag = [], []
                for i in one_each:
                    for t in range(1, 8):
                        jobs.append((0, x[i, :24], y[i, :24], TURNS[t], same)); tag.append("turned or flipped")
                    colours = same
                    for _ in range(8):
                        colours = shift[colours]
                        jobs.append((0, x[i, :24], y[i, :24], TURNS[0], colours.copy())); tag.append("recoloured")
                for h, what in zip(pool.map(explained, jobs, chunksize=8), tag):
                    came |= {(what, held["what"][k]) for k, b in enumerate(out_what) if h[b] == 24}
            for what in ("turned or flipped", "recoloured"):
                print(f"  IF copies were {what} (they are not): {sorted(b for w, b in came if w == what)}")
            everywhere |= {(kind, b) for b in held["what"]}
    print("\nheld out what parts over the seeds:", {k: len([1 for a, _ in everywhere if a == k]) for k in ("acts", "selections", "thin")})


if __name__ == "__main__":
    main()
