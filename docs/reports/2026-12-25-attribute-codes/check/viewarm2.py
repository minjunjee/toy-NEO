"""Arm V2: as viewarm.py, but one symbol is DRAWN while learning, poses cost 0.03, and the act codes stay free vectors, one a rule (no book). python viewarm.py <seed> <out>. Executor, optimizer, schedule, noise and books as in the designer's train.py; data of split acts."""
import sys, json, time, math
from pathlib import Path
import numpy as np, torch
sys.path[:0] = ["../code", "../code/rules"]
from model import Rows, Net, Keys, HALF, nets
from pretrain import optimizer
import world, parts
from own import DIRS, parse
seed, out = int(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
torch.cuda.set_per_process_memory_fraction(0.045); dev = "cuda"; torch.manual_seed(seed); torch.set_float32_matmul_precision("high")
folder = Path(f"../data/acts_s{seed}"); rules = json.load(open(folder / "tests.json"))["rules"]; R = len(rules)
X, Y = (torch.from_numpy(np.load(folder / f"train_{k}.npy")).to(dev) for k in "xy")
MARK = torch.cat([world.observed(a.long(), b.long()) for a, b in zip(X.flatten(0, 1).split(16384), Y.flatten(0, 1).split(16384))]).view(X.shape)
I = np.arange(100).reshape(10, 10); T = [np.rot90(g, k) for g in (I, I[:, ::-1]) for k in range(4)]
CELL = torch.tensor(np.stack([t.ravel() for t in T]), device=dev)
# how a view moves directions: a cell p of the new grid shows old cell CELL[p]; the matrix is read off three cells near the middle
def moved(t):
    at = {int(v): (i // 10, i % 10) for i, v in enumerate(t.ravel())}; o = at[44]; a = at[54]; b = at[45]
    A = [(a[0] - o[0], a[1] - o[1]), (b[0] - o[0], b[1] - o[1])]; return lambda d: (d[0] * A[0][0] + d[1] * A[1][0], d[0] * A[0][1] + d[1] * A[1][1])
MOVE = [moved(t) for t in T]
SIDE, CORNER = ["up", "down", "left", "right"], ["ul", "ur", "dl", "dr"]; name_of = {v: k for k, v in DIRS.items()}
SYMBOLS = [("colour", c) for c in range(1, 10)] + [("side", s) for s in SIDE] + [("corner", c) for c in CORNER] + [("pose", g) for g in range(8)] + [("none", 0)]
K = len(SYMBOLS); at = {s: i for i, s in enumerate(SYMBOLS)}
def key(m): return (m((1, 0)), m((0, 1)))
compose = [[next(h for h in range(8) if key(MOVE[h]) == key(lambda d: MOVE[v](MOVE[g](d)))) for g in range(8)] for v in range(8)]
PERM = torch.tensor([[(at[k, name_of[MOVE[v](DIRS[s])]] if k in ("side", "corner") else at["pose", compose[v][s]] if k == "pose" else i) for i, (k, s) in enumerate(SYMBOLS)] for v in range(8)], device=dev)
POSE = torch.tensor([k == "pose" for k, _ in SYMBOLS], device=dev)
class V(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.act = Rows(R, HALF, 32); self.choice = torch.nn.Parameter(torch.randn(R, K) * 0.01); self.symbol = torch.nn.Parameter(torch.randn(K, HALF) * 0.1)
        self.executor, self.keys = Net(256, 8, 4, nets.COLOURS, "look", True), Keys()
    def code(self, act, rule, turn, colour, hard, noise=0.0):
        """act half of one use, attribute symbol of `rule` moved by the view (turn, colour permutation)"""
        z = self.choice[rule] * 10; p = z.softmax(1); self.p = p
        if not hard: p = (z - torch.log(-torch.log(torch.rand_like(z).clamp(1e-9, 1 - 1e-7)))).softmax(1)      # one symbol is drawn, so that a mixture of two cannot stand for a third
        p = p + (torch.nn.functional.one_hot(p.argmax(1), K) - p).detach()
        to = PERM[turn].clone(); to[:, :9] = colour[:, 1:] - 1
        q = torch.zeros_like(p).scatter_add(1, to, p)
        z = q @ self.symbol; return torch.cat([self.act(act, noise), z + noise * torch.randn_like(z)], 1), p
def view(n):
    turn = torch.randint(8, (n,), device=dev); colour = torch.cat([torch.zeros(n, 1, dtype=torch.long, device=dev), 1 + torch.rand(n, 9, device=dev).argsort(1)], 1); return turn, colour
def loss_of(m, x, y, mark, turn, colour, code):
    x = torch.where(mark, x, 0); w = y
    see = lambda g: colour.gather(1, g.gather(1, CELL[turn]))
    z = m.executor(see(x), code, m.keys).float(); w = see(w)
    return torch.nn.functional.cross_entropy(z.transpose(1, 2), w, reduction="none").sum(1), (z.argmax(2) == w).all(1)
def take(rule, k):
    x, y, mark = X[rule, k].long(), Y[rule, k].long(), MARK[rule, k]; return x, torch.where((x != 0) & ~mark, 0, y), mark
if __name__ == "__main__":
    m = V().to(dev); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 20000; price = float(sys.argv[4]) if len(sys.argv) > 4 else 2e-3; opt, sched = optimizer(m, 5e-4, steps, 500); m.executor.compile(dynamic=False); t0 = time.time(); tot = ex = 0.0; hardfrom = int(0.4 * steps)
    for step in range(1, steps + 1):
        rule = torch.randint(R, (512,), device=dev); x, y, mark = take(rule, torch.randint(2048, (512,), device=dev)); turn, colour = view(512)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            code, p = m.code(rule, rule, turn, colour, step >= hardfrom, 0.1); l, g = loss_of(m, x, y, mark, turn, colour, code)
        loss = l.mean() / 100 + 1e-3 * code.square().mean() + 0.25 * m.act.pull() + price * (m.p * POSE).sum(1).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        if m.act.on: m.act.means()
        tot += loss.detach(); ex += g.float().mean()
        if step % 1000 == 0:
            sym = [SYMBOLS[i] for i in m.choice.argmax(1).tolist()]; col = [(s, parse(world.WHAT[b])) for s, (_, b) in zip(sym, rules)]
            c = [s == ("colour", v) for s, (a, v) in col if a in ("paint", "border")]; d = [s[1] == v for s, (a, v) in col if isinstance(v, str)]
            print(json.dumps({"step": step, "loss": round(float(tot) / 1000, 5), "exact %": round(float(ex) / 10, 1), "acts": len(m.act.entry.unique()) if m.act.on else None, "own colour %": round(100 * np.mean(c), 1), "own side %": round(100 * np.mean(d), 1), "opposite side %": round(100 * np.mean([s[0] in ("side", "corner") and DIRS[s[1]] == tuple(-q for q in DIRS[v]) for s, (a, v) in col if isinstance(v, str)]), 1), "pose %": round(100 * np.mean([s[0] == "pose" for s, (a, v) in col if isinstance(v, str)]), 1), "s": round(time.time() - t0)}), flush=True); tot = ex = 0.0
    torch.save({"model": m.state_dict(), "rules": rules, "seed": seed}, out / "model.pt")
