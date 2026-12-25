"""usage: without.py   Counts for doing it WITHOUT a change of the network. Demonstrations and questions (no answers) of the 400 ARC-AGI-1 training tasks; 2,000 of our own practice questions."""
import collections, json, os, statistics as st, sys; sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="", MDLARC_NEO_TWO_GRIDS="0"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE + "/a/src", HERE]
from pathlib import Path
import numpy as np, torch; torch.set_num_threads(4)
from common import compute_positions_3d, grid_to_tokens
from group_attention import role_positions
tasks = {f.stem: json.loads(f.read_text()) for f in sorted(Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training").glob("*.json"))}; n = len(tasks)
inputs = {t: [np.array(p["input"]) for p in x["train"] + x["test"]] for t, x in tasks.items()}; outputs = {t: [np.array(p["output"]) for p in x["train"]] for t, x in tasks.items()}
free = [10 - len({int(c) for g in inputs[t] + outputs[t] for c in np.unique(g)}) for t in tasks]
print("A tasks", n, "| colours that a task never shows:", dict(sorted(collections.Counter(free).items())), "| none free", sum(f == 0 for f in free), "| fewer than two", sum(f < 2 for f in free))
colours = [max(len(np.unique(g)) for g in inputs[t]) for t in tasks]
print("  colours in the fullest input of a task:", dict(sorted(collections.Counter(colours).items())), "| more free colours than colours to mark, all ways:", sum(f >= c for f, c in zip(free, colours)))
wide = {t: all(2 * g.shape[1] + 1 <= 30 for g in inputs[t]) for t in tasks}; tall = {t: all(2 * g.shape[0] + 1 <= 30 for g in inputs[t]) for t in tasks}
print("B two grids of the input's size in one grid of at most 30: side by side fits in all grids of", sum(wide.values()), "tasks, one above the other in", sum(tall.values()), ", one of the two in", sum(wide[t] or tall[t] for t in tasks), "of", n)
grids = [g for t in tasks for g in inputs[t]]; print("  single grids:", sum(2 * g.shape[1] + 1 <= 30 or 2 * g.shape[0] + 1 <= 30 for g in grids), "of", len(grids))
print("  different widths inside a task (the distance between the two copies of a cell then changes from pair to pair):", sum(len({g.shape[1] for g in inputs[t]}) > 1 for t in tasks), "of", n)
size = lambda g: g.shape[0] * (g.shape[1] + 1); a = [(size(np.array(p["input"])), size(np.array(p["output"]))) for x in tasks.values() for p in x["train"]]; assert len(grid_to_tokens([[1, 2], [3, 4]], 11)) == 6
print("C demonstration pairs", len(a), "| tokens a pair now: mean %.1f median %d | with a second grid as large as the input: mean %.1f median %d | %.1f%% more" % (st.mean(i + o for i, o in a), st.median(i + o for i, o in a), st.mean(2 * i + o for i, o in a), st.median(2 * i + o for i, o in a), 100 * sum(i for i, o in a) / sum(i + o for i, o in a)))
from two_grids import Steps, SECOND
from ops import View
s = Steps(); more = collections.Counter(); asked = collections.Counter(); roles = collections.defaultdict(collections.Counter); fits = 0; longest = []
for seed in range(2000):
    q = s.draw_numbers(seed); act = SECOND[q["second"]][0]; trio = [s.grids(at, q["second"]) for at in (*q["shown"], q["asked"])]
    asked[act] += 1; own, written, _ = trio[-1]; taken = written != np.bincount(own.ravel(), minlength=10).argmax(); more[act] += len(np.unique(own[taken])) > 1
    fits += all(2 * o.shape[1] + 1 <= 30 for o, _, _ in trio) or all(2 * o.shape[0] + 1 <= 30 for o, _, _ in trio)
    many = len(q["shown"]); tokens = [10] + [c for i, (o, w, r) in enumerate(trio) for c in grid_to_tokens(o.tolist(), 12) + grid_to_tokens(w.tolist(), 12) + grid_to_tokens(r.tolist(), 13)]
    ids = torch.tensor(tokens); pos = compute_positions_3d(ids[None]); ends = [i for i, c in enumerate(tokens) if c in (12, 13)]; sep = ends[-2]; r = role_positions(pos, pos[:, sep:sep + 1, 2])[0, :, 2]
    for k in range(many + 1): roles[("question after %d pairs" % many) if k == many else "pair %d" % (k + 1)][tuple(int(r[ends[3 * k + j]]) for j in range(3))] += 1
print("D practice questions 2000 (ours):", dict(asked), "| the choice covers more than one colour:", dict(more), "| fits in one grid:", fits)
print("E roles (original input, written grid, answer) that the UNCHANGED tree gives to  x SEP w SEP y  :"); [print("  ", k, dict(v)) for k, v in sorted(roles.items())]
