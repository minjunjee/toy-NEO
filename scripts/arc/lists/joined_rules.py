#!/usr/bin/env python3
"""Rules that no training task has, though every part of them stands in one: the front of one training task's solution says WHICH cells or objects, the back of another's says what is done with them.
They are questions whose answer is known beforehand: both parts were learned, and only the two together solve the task. new_tasks.py asks them of a run (set joined). Nothing is trained on them.

    python scripts/arc/lists/joined_rules.py --parts <folder of joined_tasks.py parts> --re-arc <folder with dsl.py and verifiers.py> [--many 400] [--shared 250] [--procs 4]     on the CPU, writes joined_rules.json.gz
                                                                                                                                                                                       beside this file

  parts      of joined_tasks.py: solutions of the 400 training tasks (RE-ARC's verifiers.py) cut at a value they compute on the way, both parts at most eight lines. Only cuts at cells, an object or objects
  both       neither parent's solution gives more than a fifth of the outputs, and no other solution of the 400 training tasks that gives one of the three smallest does either
  one rule   a pair of classes of parts is taken once (parts that differ in a colour or a direction alone are one class), a class of fronts at most three times and a class of backs at most nine times
  shared     the first 250 rules are made of two parts that each stand in two or more training tasks, the others are not: a run that practised halves of rules learned those that several tasks use, and hardly any
             that only one task uses (design report, section 21, 25 December). Only 14 classes of backs are used by two tasks, so here a pair of classes may be taken three times, from other tasks each time,
             a class of fronts may stand in nine rules and a class of backs in thirty
  pairs      twelve with different inputs, made on inputs that RE-ARC made for one of the two parents. Every output is settled and tells the two parts from eight others each (joined_tasks.py says what this means).
             The four smallest are shown, the eight others asked, and all of a question has to fit into 3,600 tokens"""
import argparse
import collections
import gzip
import json
import multiprocessing
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import joined_tasks as J  # noqa: E402

SHOWN, ASKED, LONGEST, KINDS = 4, 8, 3600, ("cells", "object", "objects")
TOGETHER = 64                                                                                    # jobs tried at once
ONCE, SHARED = (1, 3, 9), (3, 9, 30)                                                             # rules that a pair of classes, a class of fronts and a class of backs may stand in; the second for shared parts
size = lambda p: sum((len(g[0]) + 1) * len(g) + 1 for g in p)  # noqa: E731                       # tokens of a pair: a line end for every row, a separator for every grid
MAKER = None


def start(parts, re_arc):
    global MAKER
    J.signal.signal(J.signal.SIGPROF, J.ring); J.PAIRS = SHOWN + ASKED; MAKER = J.Maker(parts, re_arc, None)


def made(job):
    """(front, back) -> the rule, or why it is none"""
    b, a, seed = job; rng = random.Random(seed); task = MAKER.new_task(b, a, rng)
    if not task: return None, "no usable pairs"
    pairs = sorted(task["pairs"], key=size)
    if sum(map(size, pairs[:SHOWN])) + max(map(size, pairs[SHOWN:])) > LONGEST: return None, "too long"
    for name in MAKER.split:
        gives = lambda ps: [J.run(MAKER.whole(name), x, seconds=J.SLOW) == y for x, y in ps]  # noqa: B023, E731
        if any(gives(pairs[:3])) and sum(gives(pairs)) > len(pairs) // 5: return None, "a training task's own rule"
    text = lambda g: ["".join(map(str, row)) for row in g]  # noqa: E731
    return {"front of": b["task"], "front ends at": b["value"], "back of": a["task"], "back starts from": a["value"], "kind": b["kind"], "inputs of": task["inputs of"],
            "shown": [[text(x), text(y)] for x, y in pairs[:SHOWN]], "asked": [[text(x), text(y)] for x, y in pairs[SHOWN:]]}, ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parts", type=Path, required=True); p.add_argument("--re-arc", type=Path, required=True); p.add_argument("--many", type=int, default=400); p.add_argument("--shared", type=int, default=250); p.add_argument("--procs", type=int, default=4)
    p.add_argument("--out", type=Path, default=HERE / "joined_rules.json.gz"); a = p.parse_args()
    table = json.loads((a.parts / "parts.json").read_text()); cuts = table["cuts"]; rng = random.Random(0)
    side = {s: [cuts[i] for i in table["library"][s] if cuts[i]["kind"] in KINDS] for s in ("front", "back")}; by = collections.defaultdict(list)
    for c in side["back"]: by[c["kind"]].append(c)
    users = {s: collections.defaultdict(set) for s in side}
    for c in cuts:
        for s in users: users[s][c[f"{s} class"]].add(c["task"])
    count = lambda b, c: (len(users["front"][b["front class"]]), len(users["back"][c["back class"]]))  # noqa: E731       # training tasks with this front, and with this back
    # every job is a drawn pairing of two parts; they are tried in this order, so that the number of processes changes nothing
    met, jobs = set(), []
    for n in range(60000):
        b = rng.choice(side["front"]); c = rng.choice(by[b["kind"]]); key = b["front class"], c["back class"], b["task"], c["task"]
        if b["task"] == c["task"] or key in met: continue
        met.add(key); jobs.append((b, c, n))
    out, why = [], collections.Counter()
    with multiprocessing.Pool(a.procs, start, (a.parts, a.re_arc)) as pool:
        for shared, many, most in ((True, a.shared, SHARED), (False, a.many, ONCE)):
            used, tried, rest = collections.Counter(), collections.Counter(), [j for j in jobs if (min(count(*j[:2])) > 1) == shared]; of = lambda job: ((job[0]["front class"], job[1]["back class"]), ("front", job[0]["front class"]), ("back", job[1]["back class"]))  # noqa: E731
            free = lambda job: all(used[k] < m for k, m in zip(of(job), most))  # noqa: B023, E731
            while rest and len(out) < many:
                now, later, asked = [], [], set()
                for j in sorted(filter(free, rest), key=lambda j: tried[of(j)[0]]):               # the pairs of classes that were tried least first, and one job a pair at a time
                    if len(now) < TOGETHER and of(j)[0] not in asked: asked.add(of(j)[0]); now.append(j)
                    else: later.append(j)
                rest = later; tried.update(asked)
                for job, (rule, no) in zip(now, pool.imap(made, now, chunksize=1)):
                    if rule and not free(job): no = "its parts stand in enough rules"
                    why[no or "taken"] += 1
                    if not no and len(out) < many:
                        used.update(of(job)); out.append({"task": f"joined{len(out):03d}", "tasks with the front": count(*job[:2])[0], "tasks with the back": count(*job[:2])[1], **rule})
                print(len(out), dict(why), flush=True)
    with gzip.GzipFile(a.out, "wb", mtime=0) as f: f.write(json.dumps(out, separators=(",", ":")).encode())
    both = [r for r in out if min(r["tasks with the front"], r["tasks with the back"]) > 1]
    print(len(out), "rules,", len({r["front of"] for r in out} | {r["back of"] for r in out}), "parent tasks;", len(both), "of two parts that two or more tasks have;", a.out.stat().st_size // 1024, "KiB")


if __name__ == "__main__":
    main()
