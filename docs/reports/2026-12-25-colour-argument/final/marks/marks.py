"""Marks 1 to 6 on one fixed list: 16 new grids of each of the 400 training tasks, the task's own pairs as demonstrations. No evaluation task is read. About 10 minutes.

    ./run.sh <run> marks.py          -> out/marks-<run>.json

 1. rules that name two or more colours (62 tasks), right             2. rules that name none (232), right             one colour (106) and everything, beside them
 3. demonstrations read in one recolouring, the question asked in another, what the pairs named carried over through the known renaming: as a share of the value with one recolouring for both.
    Rules that name one colour. A code that says the colour itself fails here. Without a colour beside the codes there is nothing to carry over
 4. two colours a rule paints and no input shows, exchanged by hand beside the codes: the answer with both exchanged, of the questions right before
 5. rules that name no colour: every place set to none; the colours of another task's rule beside the codes; of the questions right before
 6. codes that stay when only the painted colour of the demonstrations changes. Codes with cosine 0.9 or more count as one. Beside it the same between two different tasks: what chance gives
"""
import random, time
from net import *
t0, result = time.time(), dict(run=NAME, format=common.GROUP_SEQUENCE_FORMAT, tasks=len(TASKS), by_hand_against_the_ordinary_pass=check(TASKS[::7]))
flat = [(t, i) for t in TASKS for i in range(len(OWN[t]))]; by_task = collections.defaultdict(list)
for (t, _), p in zip(flat, read([OWN[t][i] for t, i in flat])): by_task[t].append(p)
SHOWN = {t: set().union(*(of(p[k]) for p in OWN[t] for k in p)) for t in TASKS}
kinds = {k: [t for t in TASKS if f(len(NAMED[t]))] for k, f in {"names none": lambda n: n == 0, "names one": lambda n: n == 1, "names two or more": lambda n: n > 1}.items()}


def say(name, value): result[name] = value; print(f"{round(time.time() - t0):5} s  {name}: {value}", flush=True)


# 1, 2
asked = [(t, n) for t in TASKS for n in range(len(NEW[t]))]
ok = dict(zip(asked, right([(by_task[t], NEW[t][n]["input"], NEW[t][n]["output"]) for t, n in asked])))
result["answers"] = {t: "".join(str(int(ok[t, n])) for n in range(len(NEW[t]))) for t in TASKS}          # so that two runs can be compared grid by grid
for k, ts in {**kinds, "all": TASKS}.items(): say(f"right, {k}", over_tasks({q: ok[q] for q in asked if q[0] in set(ts)}))
if BOOK:
    use = torch.stack([p["codes"] for t in TASKS for p in by_task[t]]); codes = sorted(set(use.flatten().tolist())); left, groups = set(codes), 0
    while left:                                             # code numbers joined whenever one is a copy of the other
        groups, some = groups + 1, [left.pop()]
        while some: c = some.pop(); more = {d for d in left if near[c, d]}; left -= more; some += more
    say("codes in use", dict(numbers=len(codes), told_apart=groups))
if COLOUR:
    picks = torch.stack([p["picks"] for t in TASKS for p in by_task[t]]); say("places that name none, by place", [round(v, 2) for v in (picks == NONE).float().mean(0).tolist()])

# 3
rng = random.Random(3)
for k in ("names one", "names two or more", "names none"):
    keys, one, two = [(t, n) for t in kinds[k] for n in range(4)], [], []
    first, second = {q: rng.sample(range(10), 10) for q in keys}, {q: rng.sample(range(10), 10) for q in keys}
    pairs = lambda names: read([both(p, names[q]) for q in keys for p in OWN[q[0]]])  # noqa: E731
    same, other, at = pairs(first), pairs(second), 0
    for q in keys:
        n = len(OWN[q[0]]); a, b = same[at: at + n], other[at: at + n]; at += n
        if COLOUR:                                          # what the pair calls second[c] the question calls first[c]
            back = torch.tensor([first[q][second[q].index(c)] for c in range(10)] + [NONE]); b = with_picks(b, lambda picks: back[picks])
        ask = both(NEW[q[0]][q[1]], first[q]); one.append((a, ask["input"], ask["output"])); two.append((b, ask["input"], ask["output"]))
    a, b = dict(zip(keys, right(one))), dict(zip(keys, right(two)))
    say(f"one recolouring, {k}", over_tasks(a)); say(f"read in one and asked in another, {k}", over_tasks(b)); say(f"the second as a share of the first, {k}", over_tasks(b, a))

NEVER = {t: set.intersection(*(of(p["output"]) for p in OWN[t] + NEW[t])) - set().union(*(of(p["input"]) for p in OWN[t] + NEW[t])) for t in TASKS}       # painted in every answer, shown by no input
if COLOUR:
    # 4
    def by_hand(tasks, table_of, name):
        keys, before, after = [], [], []
        for t in tasks:
            table = table_of(t); turned = with_picks(by_task[t], lambda picks: torch.tensor(table + [NONE])[picks])
            for n, q in enumerate(NEW[t]):
                if ok[t, n]: keys.append((t, n)); before.append((by_task[t], q["input"], paint(q["output"], table))); after.append((turned, q["input"], paint(q["output"], table)))
        say(name, over_tasks(dict(zip(keys, right(after))))); say(name + ", nothing changed by hand", over_tasks(dict(zip(keys, right(before)))))

    def exchanged(t): c, d = sorted(NEVER[t])[:2]; return [d if k == c else c if k == d else k for k in range(10)]
    def another(t): c, d = min(NEVER[t]), min(set(range(10)) - SHOWN[t] - set().union(*(of(q[k]) for q in NEW[t] for k in q)), default=None); return [d if k == c else k for k in range(10)]
    two = [t for t in TASKS if len(NEVER[t]) > 1]; one = [t for t in TASKS if len(NEVER[t]) == 1 and None not in another(t)]
    by_hand(two, exchanged, "two painted colours exchanged by hand"); by_hand(one, another, "one painted colour changed by hand")
    # 5
    rng, painting = random.Random(5), [t for t in TASKS if NAMED[t]]; keys, silent, foreign = [], [], []
    for t in kinds["names none"]:
        other = by_task[rng.choice(painting)]; none = with_picks(by_task[t], lambda picks: torch.full_like(picks, NONE)); theirs = with_picks(by_task[t], lambda picks: torch.stack([other[i % len(other)]["picks"] for i in range(len(picks))]))
        for n, q in enumerate(NEW[t]):
            if ok[t, n]: keys.append((t, n)); silent.append((none, q["input"], q["output"])); foreign.append((theirs, q["input"], q["output"]))
    say("names none, every place set to none", over_tasks(dict(zip(keys, right(silent))))); say("names none, another rule's colours", over_tasks(dict(zip(keys, right(foreign)))))
if BOOK:
    # 6
    keys, changed, codes = [], [], []
    for t in TASKS:
        if len(NEVER[t]) != 1 or not set(range(10)) - SHOWN[t]: continue
        c, d = min(NEVER[t]), min(set(range(10)) - SHOWN[t])
        for i, p in enumerate(OWN[t]): keys.append((t, i)); changed.append(both(p, [d if k == c else k for k in range(10)])); codes.append(by_task[t][i]["codes"])
    if keys:
        a, b = torch.stack(codes), torch.stack([p["codes"] for p in read(changed)]); far = [random.Random(i).choice([j for j, k in enumerate(keys) if k[0] != keys[i][0]] or [i]) for i in range(len(keys))]
        say("codes that stay when only the painted colour changes, by number", over_tasks(dict(zip(keys, (a == b).float().mean(1).tolist())))); say("the same, copies count as one", over_tasks(dict(zip(keys, near[a, b].float().mean(1).tolist()))))
        say("the same between two different tasks", over_tasks(dict(zip(keys, near[a, b[far]].float().mean(1).tolist())))); say("by place", [round(v, 2) for v in near[a, b].float().mean(0).tolist()])
result.update(seconds=round(time.time() - t0), GiB=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1)); (OUT / f"marks-{NAME}.json").write_text(json.dumps(result, indent=1)); print(result["seconds"], "s,", result["GiB"], "GiB")
