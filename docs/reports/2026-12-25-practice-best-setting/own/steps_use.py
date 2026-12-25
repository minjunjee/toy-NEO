"""Question 3 with the network: is a step of one task done by the program that another task, with another rule, wrote for itself? Every step gets its TRUE grids (data/steps.pkl), so this is also what a perfect search could reach in question 2.
run.sh <run> steps_use.py    after programs.py. Writes out/steps-<run>.json"""
from trained import *
import pickle
H = Path(__file__).resolve().parent; a = arguments(__doc__); t0 = time.time(); e = Run(a.run); S = pickle.load(open(H / "data/steps.pkl", "rb")); same = pickle.load(open(H / "data/rules.pkl", "rb"))["same"]; per = json.loads((H / f"out/programs-{e.tag}.json").read_text())["per"]
import kinds
say = lambda *w: print(*w, "|", round(time.time() - t0), "s", flush=True); owners = collections.defaultdict(list)
for t, v in per.items():
    if v["choose"] >= 4: owners[tuple(v["program"])].append(t)
lib = sorted(owners); cells = lambda p: sum(len(g) * len(g[0]) for g in p); jobs = {}                      # (which, task, list, step) -> (operation, pairs)
for which in ("tasks", "rules"):
    for t, ls in S[which].items():
        for n, l in enumerate(ls):
            for s, (o, ps) in enumerate(l): jobs[which, t, n, s] = (o, len(l), [p for p in sorted(ps, key=cells) if p[0] != p[1]])
pairs = {tuple(ps) for _, _, ps in jobs.values() if len(ps) >= 4}; hit = collections.defaultdict(collections.Counter); alive = [(ps, d) for ps in pairs for d in lib]
for part in (slice(0, 2), slice(2, 5), slice(5, None)):              # a program with nothing right so far is dropped
    ask = [(ps, d, x, y) for ps, d in alive for x, y in ps[part]]
    for (ps, d, _, _), ok in zip(ask, e.check([(x, y, d) for _, d, x, y in ask])[0]): hit[ps][d] += bool(ok)
    alive = [(ps, d) for ps, d in alive if hit[ps][d]]; say(len(ask), "checks,", len(alive), "left")
whole = collections.defaultdict(set)                                 # an operation -> the tasks whose whole rule it is
for (w, t, n, s), (o, k, _) in jobs.items():
    if w == "tasks" and k == 1: whole[o].add(t)
prog = {t: tuple(v["program"]) for t, v in per.items() if v["choose"] >= 4}; sharers = [(j, b) for j, (o, k, ps) in jobs.items() if j[0] == "tasks" and k > 1 and len(ps) >= 4 for b in sorted(whole[o]) if b not in same[j[1]] and b in prog]
ask = [(j, b, x, y) for j, b in sharers for x, y in jobs[j][2]]; n = collections.Counter()
for (j, b, *_), ok in zip(ask, e.check([(x, y, prog[b]) for _, b, x, y in ask])[0]): n[j, b] += bool(ok)
read = e.programs_of([{"input": x, "output": y} for j, _ in sharers for x, y in jobs[j][2][:4]]).reshape(len(sharers), -1, e.steps) if sharers else []
print("a step and a task whose whole rule is the very same operation:"); rows = {}
for (j, b), c in zip(sharers, read):
    key = (j[1], jobs[j][0], b); m = len(jobs[j][2]); v = (n[j, b] / m, m, float((c == np.array(prog[b])).mean() * 6))
    if key not in rows or v[0] > rows[key][0]: rows[key] = v
for (t, o, b), (s, m, k) in sorted(rows.items(), key=str): print(f"   step {o} of {t} by the program of {b}: right on {s:.0%} of {m} grids | the step shown alone writes {k:.1f} of 6 codes of it")
low = [np.mean([hit[tuple(jobs[j][2])][d] / len(jobs[j][2]) >= .5 for d in lib if not set(owners[d]) & (same[j[1]] | whole[jobs[j][0]])]) for j in {j for j, _ in sharers}]
say("steps done on half of their grids or more:", sum(v[0] >= .5 for v in rows.values()), "of", len(rows), "| by a program of any other task that does not have it:", round(100 * float(np.mean(low)), 2) if low else None, "%")
out = dict(run=e.tag, sharers=[[t, list(o), b, *v] for (t, o, b), v in rows.items()], reach={})
for which in ("tasks", "rules"):
    best = {}
    for t in S[which]:
        for i, l in enumerate(S[which][t]):
            if len(l) < 2: continue
            steps = []
            for s in range(len(l)):
                ps = jobs[which, t, i, s][2]; c = hit[tuple(ps)] if len(ps) >= 4 else {}
                k = max((d for d in lib if not set(owners[d]) & same[t]), key=lambda d: c[d], default=None) if c else None; steps.append((c[k] / len(ps) if k else 0.0, owners[k] if k else [], list(l[s][0]) if which == "tasks" else l[s][0]))
            if t not in best or min(x[0] for x in steps) > min(x[0] for x in best[t]): best[t] = steps
    done = [t for t, v in best.items() if min(x[0] for x in v) >= .5]; out["reach"][which] = best; say(which, "| lists of two or three:", len(best), "tasks | every step done by a program of a task with another rule:", len(done), sorted(done))
    for t, v in sorted(best.items()): print("  ", t, " then ".join(f"{o} {s:.0%} by {w[:3]}" for s, w, o in v))
(H / f"out/steps-{e.tag}.json").write_text(json.dumps(out, default=str)); say("GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
