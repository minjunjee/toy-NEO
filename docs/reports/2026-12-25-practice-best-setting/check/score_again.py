"""RULE.md again in my own words, on the lists found for the evaluation tasks; then trivial second answers and the ceiling."""
import collections, json, sys
from pathlib import Path
import numpy as np
S = Path("/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/lists_best/score/out")
W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"); A = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/evaluation")
RUN = "neo_on_arc_base_spliced_off_bank_all6_s42"
arc = {f.stem: json.loads(f.read_text()) for f in sorted(A.glob("*.json"))}; Y = {t: [p["output"] for p in v["test"]] for t, v in arc.items()}
def submission(run): f = sorted((W / run).glob("runs/*/evals/final/submission.json")); return json.loads(f[0].read_text()) if f else None
def points(ans): return {t: np.mean([y in a for y, a in zip(Y[t], ans[t])]) for t in Y}
def ci(d): d = np.array(d); b = np.random.default_rng(1).choice(d, (20000, len(d))).mean(1); return f"{100*d.mean():+.2f} [{100*np.percentile(b,2.5):+.2f}, {100*np.percentile(b,97.5):+.2f}]"
def compare(name, new, old):
    n, o = points(new), points(old); d = [n[t] - o[t] for t in Y]; print(f"{name}: {100*np.mean(list(o.values())):.2f} -> {100*np.mean(list(n.values())):.2f}  {ci(d)}  gained {sum(x>0 for x in d)} lost {sum(x<0 for x in d)}"); return n, o
vote = {t: [[a["attempt_1"], a["attempt_2"]] for a in v] for t, v in submission(RUN).items()}; assert set(vote) == set(Y)
fam = json.loads((S / "acts.json").read_text())["families"]; found = json.loads((S / "found-evaluation.json").read_text())
new, has, changed = {}, [], []
for t in Y:
    seen = {c for p in arc[t]["train"] for r in p["input"] for c in r}; ls = []
    for l in found[t]["lists"]:
        good = [w for w, s in enumerate(l["shown"]) if all(s)]
        if len(good) >= 5: a = l["acts"][0]; ls.append((l, good, a[0] != "alone" and fam[a[0]]["either"] and len(a[1]) == 2 and not set(a[1]) <= seen))
    if any(not u for *_, u in ls): ls = [x for x in ls if not x[2]]
    new[t] = [list(a) for a in vote[t]]
    if not ls: continue
    has.append(t); n = min(len(l["acts"]) for l, *_ in ls)
    for g in range(len(Y[t])):
        c = collections.Counter(json.dumps(l["answers"][w][g]) for l, good, _ in ls if len(l["acts"]) == n for w in good if l["answers"][w][g])
        if c and (z := json.loads(c.most_common(1)[0][0])) not in vote[t][g][:1]:
            if z != vote[t][g][1]: changed.append((t, g))
            new[t][g][1] = z
print(len(has), "tasks with a list that counts", has, "\nchanged", changed); compare("lists in the second place", new, vote)
his = json.loads((S / "answers.json").read_text()); print("the same answers as handed in:", all([[json.loads(x) if x else None for x in a] for a in his[t]["two"]] == new[t] or points({**new, t: [[json.loads(x) if x else None for x in a] for a in his[t]["two"]]})[t] == points(new)[t] for t in Y))
full = points(vote); print("tasks not fully solved by the vote", sum(v < 1 for v in full.values()), "| vote's first alone", round(100 * np.mean(list(points({t: [a[:1] for a in v] for t, v in vote.items()}).values())), 2))
print("\nsecond place taken by the FIRST answer of another run")
for run in sorted(p.name for p in W.glob("neo_on_arc_*") if submission(p.name)):
    if run == RUN: continue
    s = submission(run); two = {t: [[a[0], b["attempt_1"] if b["attempt_1"] != a[0] else a[1]] for a, b in zip(vote[t], s[t])] for t in Y}; compare("  " + run.replace("neo_on_arc_", ""), two, vote)
