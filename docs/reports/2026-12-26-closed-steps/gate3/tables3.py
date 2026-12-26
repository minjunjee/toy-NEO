"""tables.py <colour | few | old> [tasks]   gate 2's tables.py on gate3.py's networks. After the last update: the tables of ../share.py for the 402 held tasks. Every first code is carried out on all four pictures of every task, with the colour the TASK names beside it, and every (code, colour) that some task read on every asked picture.
A choice by colour is ONE choice, "a colour", since the colour stands beside the code. -> tables_<arm>.json, tables_<arm>.npz"""
import sys, os, collections; A_, N_, ME_ = sys.argv[1], int((sys.argv + [402])[2]), os.environ.get("NAME", ""); H_ME = os.path.dirname(os.path.abspath(__file__)); sys.argv = ["gate3.py", A_, "1", "3000"]; __file__ = H_ME + "/gate3.py"; text_ = open(__file__).read()
exec(compile(text_[:text_.rindex('if __name__ == "__main__":')], __file__, "exec"))
if DEV == "cuda": torch.cuda.set_per_process_memory_fraction(10 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
if SMOKE: smaller(); N_ = 6; ME_ = "_smoke"
assert opened(), "no network of this arm"; m.eval(); s.eval(); t0 = time.time(); T_ = HELD[:N_]; n = len(T_); fit = G["fit"][:n]; n1 = s.books[0] if not SMOKE else 6
own, X, Y, r = [], [], [], random.Random(5); part = 20
with torch.no_grad(), amp():
    for i in range(0, n, 40): own += s.nearest(read(ready(cuda(batch([g[:4] for g in T_[i:i + 40]], r, False, False, guess=False))), False)[0])[:, 0].tolist()
    own = np.array(own); pairs_ = np.unique(own); both_ = lambda h: torch.cat((s.entry(0, h)[:, None], s.entry(0, h)[:, None]), 1)  # noqa: E731
    for i in range(0, n, part):
        g_ = [g[:4] for g in T_[i:i + part]]; mine = torch.tensor(own[i:i + part], device=DEV) // B_ * B_
        q = ready(cuda(batch([[*[p for k, p in enumerate(g) if k != j], g[j]] for g in g_ for j in range(4)], r, False, False, guess=False))); go = lambda b, h: summed((s.mark(step(b, both_(h), 0))[:, 0].float() > 0) != b["marks"], b) == 0  # noqa: E731
        X.append(torch.stack([go(q, mine.repeat_interleave(4) + z) for z in range(n1)], 1).view(-1, 4, n1).cpu()); q = ready(cuda(batch(g_, r, False, False, guess=False))); Y.append(torch.stack([go(q, torch.full_like(mine, int(z))) for z in pairs_], 1).cpu())
X, Y = torch.cat(X).numpy(), torch.cat(Y).numpy(); np.savez_compressed(f"{H_ME}/tables_{A_}{ME_}.npz", own=own, right=X, pairs=pairs_, right_with_colour=Y); say(n, "tasks", f"{time.time() - t0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")
o, c = own % B_, own // B_; at = np.searchsorted(pairs_, own); k = np.arange(n); asked, shown, all4 = X[:, 3], X[:, :3].all(1), X.all(1); kind = np.array([kind_of(f) for f in fit]); out = {"arm": A_, "tasks": n, "codes read": len(np.unique(o)), "codes with their colour": len(pairs_)}
col = [{w for w in f if "=" in w} for f in fit]; plain = [{WORD(w) for w in f if "=" not in w} for f in fit]; first = lambda i: asked[i, shown[i].argmax()] if shown[i].any() else False  # noqa: E731
out["own code, by what can name the choice"] = {q: {"tasks": int(z.sum()), "own code": pc(asked[k, o % n1][z]), "some code right on the three shown": pc(shown.any(1)[z]), "and the first such on the asked": pc([first(i) for i in k[z]])} for q in ("colour only", "colour and other", "other only", "all") if (z := (kind == q) | (q == "all")).any()}
def common(i, j): return "a word that is no colour" if plain[i] & plain[j] else "nothing" if not (col[i] and col[j]) else "only a colour, the same" if col[i] & col[j] else "only a colour, another"
R = collections.defaultdict(lambda: [[], [], []])
for i in range(n):
    for j in range(n):
        if i != j: a = R[common(i, j)]; a[0].append(o[i] == o[j]); [(a[1].append(asked[i, o[j] % n1]), a[2].append(Y[i, at[j]])) for _ in "x" if o[i] != o[j]]
R["only a colour, any"] = [R["only a colour, the same"][q] + R["only a colour, another"][q] for q in range(3)]
out["two tasks, by what their choices have in common"] = {a: {"couples": len(v[0]), "the same code": pc(v[0]), "another task's OTHER code, own colour": pc(v[1]), "another task's OTHER code with its colour": pc(v[2])} for a, v in sorted(R.items())}
def kinds_of(B):
    d = (B[:, :, None] == B[:, None, :]).mean(0); q = []
    for i in range(B.shape[1]):
        if all(d[i, j] < .95 for j in q): q.append(i)
    return len(q)
u = np.unique(o % X.shape[2]); out["behaviours that differ on 5% of the tasks or more"] = {"codes that are read": kinds_of(all4[:, u]), "all codes": kinds_of(all4)}; left = np.ones(n, bool); got = []
for _ in range(20): z = (all4 & left[:, None]).sum(0); b_ = z.argmax(); got.append([int(b_), int(z[b_])]); left &= ~all4[:, b_]
out["greedy cover, tasks right on all four pictures"] = {"20 codes": int(n - left.sum()), "any code": int(all4.any(1).sum()), "own code": int(all4[k, o % n1].sum()), "codes": got}; say(json.dumps(out, indent=1)); json.dump(out, open(f"{H_ME}/tables_{A_}{ME_}.json", "w"), indent=1)
