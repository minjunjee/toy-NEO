"""Does a run write evaluation tasks that it never met as lists of the programs it has for what it practised? Nothing is trained and no code is changed. Only for a run without evaluation tasks in training
(mdlarc_neo_known_run.sh with PRACTISED=1): on demonstrations that a run was trained on, programs that mean something else fit as well (5.3 of 390 a task against 0.2, docs/reports/2026-12-23-neo-on-arc-design.md), so nothing
could be told. run.sh <run> <GPU> library_bank.py, then run.sh <run> <GPU> known_lists.py [other tasks] [--out folder]          8 GiB, about half a minute a task. Reads library_bank-<run>.json of that folder, writes known_lists-<run>.json
The search is the one of write_lists.py on the three smallest demonstrations: up to three programs of the library, every grid in between really written, and nobody says which operation a program is. Of the lists that give
every demonstration the shortest is chosen, of these the likeliest. The task counts as written when that one gives every test grid too.
NAMED are the evaluation tasks that perfect operations of the practised kinds write, and how many operations it takes: found by scripts/arc/lists_ceiling.py on the demonstrations alone, before this run was trained.
KNOWN_RULE are evaluation tasks whose very rule a task has that such a run learns (its name beside it; 40853293 is the same task). Only a named task that is not among them says something about a rule the run never met.
Beside them the count among the 210 evaluation tasks whose grids are all within 16 cells a side: the NEO of 14 December, which only saw these, wrote 15 of them with programs of codes it had (docs/research-log.md)."""
from trained import *
import write_lists as W
from new_tasks import evaluation, known_programs, known_tasks, looks

NAMED = {"60c09cac": 1, "68b67ca3": 1, "aa18de87": 1, "ce8d95cc": 1, "e1baa8a4": 1, "19bb5feb": 2, "32e9702f": 2, "7039b2d7": 2, "73182012": 3, "aa4ec2a5": 3, "be03b35f": 3}
KNOWN_RULE = {"60c09cac": "c59eb873", "ce8d95cc": "746b3537", "e1baa8a4": "eb5a1d5d", "7039b2d7": "1190e5a7", "73182012": "2013d3e2", "aa18de87": "ConceptARC FilledNotFilled9", "070dd51e": "40853293", "50a16a69": "caa06a1f",
              "55783887": "ARC-AGI-2 db695cfb"}


def small(q): return max(max(len(g), len(g[0])) for pair in q["shown"] + q["asked"] for g in pair) <= 16


def choose(d, q):
    """The lists the search found for a task -> how many give every demonstration, the one to answer with, and whether it is right"""
    lists = [c["steps"] for c in q["cands"]]; gives = lambda pairs, ls: (got := iter(d.ask([(x, y, s) for s in ls for x, y in pairs]))) and [[next(got) for _ in pairs] for _ in ls]  # noqa: E731
    fit = sorted((len(s), -sum(lp for _, lp in got), k) for k, (s, got) in enumerate(zip(lists, gives(q["shown"], lists))) if all(ok for ok, _ in got)); fit = [lists[k] for *_, k in fit]
    right = [all(ok for ok, _ in got) for got in gives(q["asked"], fit)]
    return {"fit": len(fit), "of them right": sum(right), "written": bool(right and right[0]), "chosen": [list(map(int, s[0][0])) for s in fit[0]] if fit else []}


def written(d, Q):
    """{task: what choose() says}, in the order of Q"""
    out = {}
    for k in range(0, len(Q), W.TOGETHER):
        part = Q[k: k + W.TOGETHER]
        for q in part: q["pairs"] = list(q["shown"])
        W.search(d, part); out.update({q["task"]: choose(d, q) for q in part}); d.wrote, d.asked, d.codes = {}, {}, {}
    return out


def main():
    a = arguments(__doc__, others=(389, "evaluation tasks beside the named ones")); t0 = time.time(); assets = WORK / a.run / "assets"; e = Run(a.run); lib = library(e.tag, a.out, "library_bank"); C = known_tasks(e, assets)
    Q = evaluation(400, assets, {looks((p["input"], p["output"])): t for t, ps in C.items() for p in ps}); named, others = [q for q in Q if q["task"] in NAMED], [q for q in Q if q["task"] not in NAMED][: a.others]; users = known_programs(e, C)
    d, r = W.Desk(e, lib), random.Random(2); W.undoers(d, [r.choice(ps) for t in r.sample(sorted(e.own), 200) if (ps := [x for x, _ in W.as_pairs(e.own[t]) if len(x) * len(x[0]) <= 60])][:30]); out = {}
    for what, part in (("named", named), ("others", others)): out[what] = written(d, part); print(f"{time.time() - t0:6.0f} s  {what}: {sum(v['written'] for v in out[what].values())} of {len(part)} written", flush=True)
    twin = {q["task"]: q["twin"] for q in Q if q["twin"]}; every = {**out["named"], **out["others"]}
    for t, v in every.items(): v |= {**({"operations": NAMED[t]} if t in NAMED else {}), **({"shares a pair with": twin[t]} if t in twin else {}), **({"known tasks that write such a program themselves": [sorted(users.get(tuple(p), ()))[:8] for p in v["chosen"]]} if v["fit"] else {})}
    has = lambda ts, k: [t for t in ts if every[t][k]]; long = [t for t in out["named"] if NAMED[t] > 1]; new = [t for t in long if t not in KNOWN_RULE]  # noqa: E731
    res = {"run": e.tag, "programs in the library": len(lib), "named tasks": len(named), "NAMED TASKS WRITTEN": len(has(out["named"], "written")), "which": has(out["named"], "written"), "of those that take two or three operations": f"{len(has(long, 'written'))} of {len(long)}",
           "of these with a rule that no known task has": f"{len(has(new, 'written'))} of {len(new)}", "all written without the tasks whose rule a known task has": "{} of {}".format(*(sum(f(t) for t in every if t not in KNOWN_RULE) for f in (lambda t: every[t]["written"], lambda t: True))),
           "written within 16 cells a side": "{} of {}".format(sum(every[q["task"]]["written"] for q in named + others if small(q)), sum(map(small, named + others))),
           "named tasks with a list that gives every demonstration": len(has(out["named"], "fit")), "other tasks": len(others), "other tasks with such a list": len(has(out["others"], "fit")), "and it is right": len(has(out["others"], "written")), "seconds": round(time.time() - t0)}
    (a.out / f"known_lists-{e.tag}.json").write_text(json.dumps({**res, "tasks": {t: v for t, v in every.items() if t in NAMED or v["fit"]}}, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__": main()
