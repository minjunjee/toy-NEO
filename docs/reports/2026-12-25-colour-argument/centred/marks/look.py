"""The look during training: does the colour place live, is it right, is it used, and do the codes let go of the colour? About two minutes, under 6 GiB. Training tasks and new grids of them only.

    CHECKPOINT=tiny.rolling.pt ./run.sh <run> look.py          -> out/look-<run>-epoch<N>.json, then one line for every look of this run so far, with the limits

 named, unseen     pairs of rules that name one colour, the pair's own input not showing it: names it. Every pair in two random recolourings, so a fixed colour is right one time in ten. This is where the place works
 named, seen       the same where the pair's input shows the colour. Little is named here, and the question itself mostly shows the colour. Told apart because one mean over both hides it
 both              rules that paint two new colours: names both                 noise   rules that name no colour: names one all the same
 other colouring   rules that paint one new colour: demonstrations read in one recolouring, new grids asked in another, right     (one: one recolouring for both; silent: the other one with every place set to none)
 leans             the ordinary colouring with every place set to none, of the questions right before. Falling: the colour leaves the codes. Rising again: it goes back into them
 stay              codes that stay when only the painted colour of a pair changes, copies counted as one                 codes   that can be told apart
"""
import random, re, time
from net import *
t0, result, rng = time.time(), dict(run=NAME, epoch=SAVED["epoch"]), random.Random("look")
NEVER = {t: set.intersection(*(of(p["output"]) for p in OWN[t] + NEW[t])) - set().union(*(of(p["input"]) for p in OWN[t] + NEW[t])) for t in TASKS}       # painted in every answer, shown by no input
ONE = [t for t in TASKS if len(NEVER[t]) == 1]


def say(name, value): result[name] = value; print(f"{round(time.time() - t0):5} s  {name}: {value}", flush=True)


if COLOUR:
    flat = [(t, i, turn) for t in TASKS for i in range(len(OWN[t]) + 4) for turn in range(2)]; pair = lambda k: (OWN[k[0]] + NEW[k[0]][:4])[k[1]]  # noqa: E731
    names = {k: rng.sample(range(10), 10) for k in flat}; got = dict(zip(flat, (set(p["picks"].tolist()) - {NONE} for p in read([both(pair(k), names[k]) for k in flat])))); want = lambda k, colours: {names[k][c] for c in colours}  # noqa: E731
    single = [k for k in flat if len(NAMED[k[0]]) == 1]; c = lambda k: NAMED[k[0]][0]  # noqa: E731
    for name, ks in (("named, unseen", [k for k in single if c(k) not in of(pair(k)["input"]) and c(k) in of(pair(k)["output"])]), ("named, seen", [k for k in single if c(k) in of(pair(k)["input"])])):
        say(name, over_tasks({k: want(k, [c(k)]) <= got[k] for k in ks})); say(f"{name}: by chance", over_tasks({k: want(k, [c(k)]) <= got[rng.choice([j for j in rng.sample(ks, 30) if j[0] != k[0]])] for k in ks}))
        say(f"{name}: a wrong one besides", over_tasks({k: bool(got[k] - want(k, [c(k)])) for k in ks})); say(f"{name}: names nothing", over_tasks({k: not got[k] for k in ks}))
    say("both", over_tasks({k: want(k, NEVER[k[0]]) <= got[k] for k in flat if len(NEVER[k[0]]) > 1})); say("noise", over_tasks({k: bool(got[k]) for k in flat if not NAMED[k[0]]}))
own = [(t, i) for t in TASKS for i in range(len(OWN[t]))]; programs = dict(zip(own, read([OWN[t][i] for t, i in own]))); by_task = {t: [programs[t, i] for i in range(len(OWN[t]))] for t in TASKS}
keys, one, two, silent = [(t, n) for t in ONE for n in range(6)], [], [], []
first, second = {q: rng.sample(range(10), 10) for q in keys}, {q: rng.sample(range(10), 10) for q in keys}
a, b, at = read([both(p, first[q]) for q in keys for p in OWN[q[0]]]), read([both(p, second[q]) for q in keys for p in OWN[q[0]]]), 0
none = lambda some: with_picks(some, lambda picks: torch.full_like(picks, NONE))  # noqa: E731
for q in keys:
    n = len(OWN[q[0]]); same, other = a[at: at + n], b[at: at + n]; at += n; ask = both(NEW[q[0]][q[1]], first[q])
    if COLOUR:                                              # what the pair calls second[c] the question calls first[c]
        back = torch.tensor([first[q][second[q].index(c)] for c in range(10)] + [NONE]); silent.append((none(other), ask["input"], ask["output"])); other = with_picks(other, lambda picks: back[picks])
    one.append((same, ask["input"], ask["output"])); two.append((other, ask["input"], ask["output"]))
say("one colouring", over_tasks(dict(zip(keys, right(one))))); say("other colouring", over_tasks(dict(zip(keys, right(two)))))
if COLOUR:
    say("other colouring, places silent", over_tasks(dict(zip(keys, right(silent)))))
    ok = dict(zip(keys, right([(by_task[t], NEW[t][n]["input"], NEW[t][n]["output"]) for t, n in keys]))); before = [q for q in keys if ok[q]]; quiet = {t: none(by_task[t]) for t in {t for t, _ in before}}
    say("leans", over_tasks(dict(zip(before, right([(quiet[t], NEW[t][n]["input"], NEW[t][n]["output"]) for t, n in before])))))
if BOOK:
    shown = {t: set().union(*(of(p[k]) for p in OWN[t] for k in p)) for t in ONE}; ks = [k for k in own if k[0] in set(ONE) and len(shown[k[0]]) < 10]
    table = {t: (min(NEVER[t]), min(set(range(10)) - shown[t], default=None)) for t in ONE}; turned = read([both(OWN[t][i], [table[t][1] if k == table[t][0] else k for k in range(10)]) for t, i in ks])
    kept = [near[programs[k]["codes"], p["codes"]].float() for k, p in zip(ks, turned)]; say("stay", over_tasks({k: float(v.mean()) for k, v in zip(ks, kept)})); say("stay, by place", [round(v, 2) for v in torch.stack(kept).mean(0).tolist()])
    say("codes", codes_told_apart({c for p in programs.values() for c in p["codes"].tolist()}))
result.update(seconds=round(time.time() - t0), GiB=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1)); (OUT / f"look-{NAME}.json").write_text(json.dumps(result, indent=1)); print(result["seconds"], "s,", result["GiB"], "GiB")
import looks; looks.table(RUN, OUT)
