"""verdict.py <run> [--epoch 50|100|150|200] [--few <run of FEW>]      CPU, seconds. Reads out/marks-<run>[-epochNNN].pkl (written by look.sh), the logs, and finished/ (the two finished runs without further tasks).
The limits stand here and nowhere else. They were fixed on 26 December 2026, 02:58 KST, before MANY or FEW existed (DESIGN.md, section 5).

  MOVED PARTS         (A in the code) a part taken from another task's program and put into this one: is the wanted answer written? Mean of two parts of a rule: which things it takes, what it does with them. In % of the squares.
  WRONG PART          (A0) the same with a part of a wrong value put in: the level of chance. Moved parts count only above it. marks.py tells values apart by their label, and in 40 of 120 "which things" squares the other label means the same things on that grid
                      ("the smallest", counted with and without corners); those are left out here (checks/chance.py).
  SAME THINGS         (B) codes in common of two tasks that take the same things and do something else with them, in % of what two demonstrations of one task have in common.
  NEW TASKS RIGHT     (N) never-trained BARC tasks answered rightly. Shows that the further questions are learned. Says nothing about sharing: MANY holds the rule of most of these tasks.
  SCORE               400 evaluation tasks, two attempts.
Printed beside them and deciding nothing: the exchange with the colour and the place in it, and PART SHARE (both rise when only the colour comes apart, or with longer training), and the old share of 4%.
Squares and tasks of which MANY or FEW holds a pair (up to turns and colours) are left out in all runs: met_by_the_pools.json."""
import argparse, collections, json, pickle, random, re
from pathlib import Path
import numpy as np

SHARED_AT, OVER_CHANCE = dict(A=10, B=10), 5                                     # at the end all three: A and B 10 or more, A 5 or more over A0
FAIL = 5                                                                         # at the end: B 5 or less, and A 5 or less or not 5 over A0
OVER_FEW = 5                                                                     # A and B of MANY over FEW, both, A on common squares with its interval above 0
NEW_TASKS = {50: 11, 100: 15}                                                    # N under this: the further questions are not learned, stop and look for the fault. The finished runs had 8.7 and 11.2 without them
SHARE_LOOK = {150: 3, 200: 5}                                                    # A and B both under this: no sharing. Colour, the one part that ever came apart, had 42 and 66% of its last value at 150, 56 and 73% at 200
SCORE_BEFORE, SCORE_UP = 56.5, 4.0                                               # mean of the finished runs' 56.12 and 56.88; the luck of one seed is 1.7
FINISHED = ("neo_on_arc_base_spliced_off_bank_all6_s42", "neo_on_arc_base_spliced_off_bank_all6_s43"); EXAMPLE = {"barc04261": "keep only the largest thing", "barc04506": "paint the largest thing yellow"}

H = Path(__file__).resolve().parent; RUNS = Path("/data/minjun_dev/toy-NEO/runs_mdlarc"); FOUR = ("colour", "which and where", "which", "deed"); rng = np.random.default_rng(0)
MET = json.load(open(H / "met_by_the_pools.json")); S, T = set(MET["squares"]), set(MET["never_trained"]); SQ = json.load(open(H / "squares.json"))
SIX = (("host", "11"), ("host", "12"), ("host", "21"), ("donor", "12"), ("donor", "21"), ("donor", "22"))


def wrong_value(d, x):
    """{part: {square: right}} with a wrong value put in: repeats the draw of marks.py and keeps a square only if the drawn value does not give the wanted answer by itself, by our own operations"""
    from hand import NUMBER, OPS, after
    got, res, jobs, by, out = d["got"], d["res"]["another value of the part exchanged in"], {}, collections.defaultdict(list), {p: {} for p in FOUR}
    for n, q in enumerate(SQ):
        at = lambda f, c: got["hand", q[f], q["ops"][c]][0]  # noqa: B023, E731
        for part, a, w, val in ((("colour", "deed")[q["part"] == "deed"], "21", "12", (q["C1"], q["C2"])), (("which and where", "which")[q["part"] == "deed"], "12", "21", (q["R1"], q["R2"]))):
            if at("host", "11") and at("host", w) and at("donor", a) and at("donor", "22"): jobs[part, n] = json.dumps(val[1]), w; by[part].append((part, n))
    for part in FOUR[2:]:
        for n in x[part]:
            k = part, n; others = [m for m in by[part] if jobs[m][0] != jobs[k][0]]
            if not others or k not in res: continue
            o = random.Random(f"other {k}").choice(others); q = SQ[n]; mine, theirs = OPS[q["ops"][jobs[k][1]]], OPS[SQ[o[1]]["ops"][jobs[o][1]]]
            rule = (mine[0], theirs[1], *mine[2:]) if part == "which" else (theirs[0], mine[1], *theirs[2:])
            if rule in NUMBER and after(q["host"], 4, NUMBER[rule]) == after(q["host"], 4, q["ops"][jobs[k][1]]): continue
            out[part][n] = float(res[k])
    return out


def load(f):
    d = pickle.load(open(f, "rb")); g, L = d["got"], {}
    for p in ("colour", "deed"):
        idx = [n for n, x in enumerate(SQ) if x["part"] == p and all(g["hand", x[a], x["ops"][b]][1].min() >= 0 for a, b in SIX)]
        if len(idx) != len(d["likeness"][p]): raise SystemExit(f"{f}: the squares are not those of squares.json")
        L[p] = {n: r for n, r in zip(idx, d["likeness"][p]) if n not in S}
    x = {p: {k[1]: float(d["res"]["exchanged"][k]) for k in d["counts"] if k[0] == p and k[1] not in S} for p in FOUR}
    return dict(name=Path(f).stem[6:], x=x, chance=dict(x=wrong_value(d, x)), L=L, real={k[1]: bool(v[2]) for k, v in g.items() if k[0] == "real" and k[1] not in T}, codes={k[1]: v[1] for k, v in g.items() if k[0] == "real"}, hand=float(np.mean([v[0] for k, v in g.items() if k[0] == "hand"])))


def draw(v, on): return v[rng.integers(0, len(v), len(v))] if on else v
def interval(f, n=1000): b = [f(True) for _ in range(n)]; return [round(float(q), 1) for q in np.nanpercentile(b, (2.5, 97.5))]
def exchange(r, parts, on=False): return 100 * float(np.mean([draw(np.array(list(r["x"][p].values())), on).mean() if r["x"][p] else np.nan for p in parts]))
def same_things(r, on=False): M = draw(np.array(list(r["L"]["deed"].values())), on).mean(0); return 100 * float(M[2] - M[4]) / float(M[0] - M[4])
def part_share(r):
    out = []
    for p in ("colour", "deed"): one, rule, a, b, no, _ = np.array(list(r["L"][p].values())).mean(0); out.append(100 * (a + b - 2 * no) / (one - no))
    return float(np.mean(out))
def old_share(r):
    """the number of NEXT.md, for the eye only: codes in common of 6, (two tasks with a concept word in common - any two) / (two demonstrations of one task - any two)"""
    tasks = pickle.load(open(H / "tasks.pkl", "rb")); c = np.stack([r["codes"][i] for i in range(len(tasks))]); by = collections.defaultdict(list)
    for i, t in enumerate(tasks):
        lines = [l.strip().lstrip("#").strip() for l in t["source"].split("\n") if l.strip().startswith("#")]; a = next((n for n, l in enumerate(lines) if l.lower().startswith("concepts")), None); b = next((n for n, l in enumerate(lines) if l.lower().startswith("description")), None)
        if a is not None and b is not None: [by[w.strip().lower()].append(i) for w in ",".join([lines[a].split(":", 1)[-1], *lines[a + 1:b]]).split(",") if w.strip()]
    same = np.zeros((len(c), len(c)), np.float32)
    for p in range(6): same += c[:, 0, p][:, None] == c[:, 0, p][None]
    any_ = same[np.triu_indices(len(c), 1)].mean(); one = (c[:, 0] == c[:, 1]).sum(1).mean(); word = np.mean([same[np.ix_(v, v)][np.triu_indices(len(v), 1)].mean() for v in map(sorted, map(set, by.values())) if 10 <= len(v) <= 300]); return 100 * float((word - any_) / (one - any_))


def new_right(r, on=False): return 100 * float(draw(np.array(list(r["real"].values()), float), on).mean())
def apart(a, b, parts, on=False):                                                # b less a, on the squares both count
    out = []
    for p in parts: k = sorted(a["x"][p].keys() & b["x"][p].keys()); out.append(draw(np.array([b["x"][p][i] - a["x"][p][i] for i in k]), on).mean() if k else np.nan)
    return 100 * float(np.mean(out))
def numbers(r): return dict(A=round(exchange(r, FOUR[2:]), 1), A0=round(exchange(r["chance"], FOUR[2:]), 1), B=round(same_things(r), 1), N=round(new_right(r), 1), exchange=round(exchange(r, FOUR), 1), parts=[round(exchange(r, (p,)), 1) for p in FOUR], squares=[len(r["x"][p]) for p in FOUR], part_share=round(part_share(r), 1), old_share=round(old_share(r), 1), hand=round(100 * r["hand"], 1))


def log(run, runs=RUNS):
    """what the training's own log says: questions right by epoch (its ordinary questions are the same in all these runs), seconds and memory, the score"""
    f = runs / f"{run}.log"; t = f.read_text(errors="replace") if f.exists() else ""; out = dict(right={int(a): float(b) for a, b in re.findall(r"^epoch=(\d+) lr=.*exact_output_accuracy=([\d.]+)%", t, re.M)}, more={int(a): float(b) for a, b in re.findall(r"^more epoch=(\d+) asked=\d+ right=([\d.]+)%", t, re.M)})
    out["seconds"] = {int(a): float(b) for a, b in re.findall(r"^epoch_stats epoch=(\d+) seconds=([\d.]+)", t, re.M)}; m = re.findall(r"^epoch_stats .*peak_reserved_gib=([\d.]+)", t, re.M); out["GiB"] = float(m[-1]) if m else None
    s = re.findall(r"^Official ARC style scoring: ([\d.]+)/400", t, re.M); out["score"] = 100 * float(s[-1]) / 400 if s else None; out["pool"] = (re.findall(r"weight \S+, pool (\w+)", t) or [None])[-1]
    part = t.rsplit("Fully correct tasks (", 1); out["solved"] = set(re.findall(r"^([0-9a-f]{8})$", part[1], re.M)) if len(part) == 2 else set(); return out


def at(curve, epoch): v = [curve[e] for e in range(epoch - 4, epoch + 1) if e in curve]; return round(float(np.mean(v)), 1) if v else None
def file(run, epoch): return H / f"out/marks-{run}{'' if epoch == 330 else f'-epoch{epoch:03d}'}.pkl"


def look(epoch, n, own):
    """the rule of a look in the middle -> (word, what follows)"""
    if epoch in NEW_TASKS:
        if n["N"] < NEW_TASKS[epoch]: return "STOP", f"new tasks right {n['N']} under {NEW_TASKS[epoch]}: the further questions are not learned, so the idea is not tested. Look for the fault"
        return "GO ON", f"new tasks right {n['N']}, {NEW_TASKS[epoch]} or more was asked. The two sharing marks decide nothing at this epoch"
    least = SHARE_LOOK[epoch]
    if (n["A"] >= least and n["A"] > n["A0"]) or n["B"] >= least: return "GO ON", f"moved parts {n['A']} (wrong part {n['A0']}), same things {n['B']}: not both under {least}"
    if epoch == 150: return "STOP IF ANOTHER TRAINING WAITS FOR THIS CARD", f"moved parts {n['A']} (wrong part {n['A0']}), same things {n['B']}: both under {least} or no better than a wrong part: the parts do not come apart. Go on only for the score, and only on a card nobody waits for. FEW is not started"
    return "SHARING HAS FAILED", f"moved parts {n['A']} (wrong part {n['A0']}), same things {n['B']}: both under {least} or no better than a wrong part. FEW is not started. 60% of the hours are spent: let it end for its score"


def last(many, few=None):
    """the verdict on sharing after epoch 330"""
    n = numbers(many); over = n["A"] - n["A0"] >= OVER_CHANCE; up = n["A"] >= SHARED_AT["A"] and over and n["B"] >= SHARED_AT["B"]
    if not up: return ("NOT SHARED", "neither which things nor what is done with them is shared" + ("; colour and place moved, the places became cleaner" if n["exchange"] >= 25 else "") + ". No FEW, no second seed") if (n["A"] <= FAIL or not over) and n["B"] <= FAIL else ("OPEN", "between the limits. Second seed of MANY, no FEW yet")
    if few is None: return "SHARED, CAUSE OPEN", "now FEW: did the number of tasks do it, or 4,000 further questions?"
    d, i, b = apart(few, many, FOUR[2:]), interval(lambda o: apart(few, many, FOUR[2:], o)), n["B"] - numbers(few)["B"]
    if d >= OVER_FEW and i[0] > 0 and b >= OVER_FEW: return "PASSES", f"moved parts {d:+.1f} {i} and same things {b:+.1f} over FEW: more different tasks did it, in one seed. Second seeds of both"
    if d < OVER_FEW and b < OVER_FEW: return "SHARED, NOT BY THE NUMBER", f"moved parts {d:+.1f} {i} and same things {b:+.1f} over FEW: 1,000 tasks do it as well"
    return "SHARED, CAUSE OPEN", f"moved parts {d:+.1f} {i} and same things {b:+.1f} over FEW: second seeds of both"


def score_word(s): return None if s is None else "UP" if s >= SCORE_BEFORE + SCORE_UP else "DOWN" if s <= SCORE_BEFORE - SCORE_UP else "LEVEL"


NEXT = {("SHARED", "UP"): "FEW, then the second seeds, then the same in the best setting", ("SHARED", "LEVEL"): "FEW, then the second seeds. The first wish is met without the second: test new combinations of shared parts before any run for the score", ("SHARED", "DOWN"): "FEW. Report the loss beside the sharing",
        ("NOT", "UP"): "no more tasks for the sake of sharing. One run with these tasks in the best setting for the score, reported as outside data. Sharing: codes carried out one after another", ("NOT", "LEVEL"): "drop this way. Codes carried out one after another", ("NOT", "DOWN"): "drop this way. Codes carried out one after another"}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("run"); p.add_argument("--epoch", type=int, default=330, choices=(50, 100, 150, 200, 250, 330)); p.add_argument("--few"); p.add_argument("--runs", type=Path, default=RUNS); a = p.parse_args()
    r = load(file(a.run, a.epoch)); n, g, before = numbers(r), log(a.run, a.runs), json.load(open(H / "finished/numbers.json"))[str(a.epoch)]
    show = lambda name, n, g, e: print(f"{name:58s} MOVED PARTS {n['A']:5.1f} (wrong part {n['A0']:3.1f})  SAME THINGS {n['B']:5.1f}  NEW TASKS RIGHT {n['N']:5.1f} | exchange {n['exchange']:5.1f} {n['parts']} on {n['squares']} squares, part share {n['part_share']:5.1f}, old share {n['old_share']:.1f}, hand-made tasks right {n['hand']:.1f} | training questions right {at(g['right'], e)}, further ones {at(g['more'], e)}, {at(g['seconds'], e)} s an epoch, {g['GiB']} GiB")  # noqa: E731
    print(f"epoch {a.epoch}, in %"); [show(k, v, log(k), a.epoch) for k, v in before.items()]; show(a.run, n, g, a.epoch)
    print(f"   intervals over squares and tasks, not over seeds: moved parts {interval(lambda o: exchange(r, FOUR[2:], o))}  same things {interval(lambda o: same_things(r, o))}  new tasks right {interval(lambda o: new_right(r, o))}    pool {g['pool']}")
    names = {t["name"]: i for i, t in enumerate(pickle.load(open(H / "tasks.pkl", "rb")))}
    for t, w in EXAMPLE.items(): print(f"   {t}, {w}: {' '.join(map(str, r['codes'][names[t]][0]))}   {'right' if r['real'].get(names[t]) else 'wrong'}")
    if a.epoch in NEW_TASKS or a.epoch in SHARE_LOOK: w, why = look(a.epoch, n, g); print(f"\n{w}: {why}"); q, b = at(g["right"], a.epoch), np.mean([at(log(k)["right"], a.epoch) for k in FINISHED]); print(f"   warning: training questions right {q} against {b:.1f}, the ordinary tasks suffer" if q is not None and q < b - 5 else "", end="\n" if q is not None and q < b - 5 else "")
    elif a.epoch == 330:
        few = load(file(a.few, 330)) if a.few else None
        if few: show(a.few, numbers(few), log(a.few, a.runs), 330)
        w, why = last(r, few); s = score_word(g["score"]); print(f"\n{w}: {why}")
        if s:
            old = [log(k)["solved"] for k in FINISHED]; every = np.array([(t in g["solved"]) - np.mean([t in o for o in old]) for t in set.union(g["solved"], *old)] + [0.] * (400 - len(set.union(g["solved"], *old)))); print(f"SCORE {s}: {g['score']:.2f} against {SCORE_BEFORE} ({SCORE_BEFORE + SCORE_UP} or more is up, {SCORE_BEFORE - SCORE_UP} or less down). Tasks wholly solved {100 * every.mean():+.1f} points, over tasks {interval(lambda o: 100 * draw(every, o).mean())}")
            if w != "OPEN": print("NEXT:", NEXT["NOT" if w == "NOT SHARED" else "SHARED", s] if few is None else {"PASSES": "second seeds of both, then the best setting", "SHARED, NOT BY THE NUMBER": "keep these tasks, any 1,000 of them; say nothing about their number", "SHARED, CAUSE OPEN": "second seeds of both"}.get(w, NEXT["NOT", s]))
        else: print("no score in the log yet")
