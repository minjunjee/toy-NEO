"""Apply MARKS.md to the probe files. Written before any run was asked for a held out pair.

    python code/verdict.py --runs runs            reads <arm>_<split>_s<seed>[_<tail>]/{probe.json,train.jsonl}
    python code/verdict.py --test                 made-up numbers with a known answer
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import parts
from parts import WHAT_PARTS, world

FIND, RIGHT, WRONG, ACT, BLANK = "find, whole", *(f"put together, {k}, whole" for k in ("right", "wrong attribute", "wrong act", "attribute left out"))
FITTED, SUM, VIEWS = "fitted, whole", "arithmetic, whole", "in views, whole"
SWAP = "put together, right, what"                                       # on known pairs, the changed objects given
WAYS = {"acts": ("acts only", "acts and selection"), "selections": ("selection only",), "thin": ("acts only", "acts and selection")}
KINDS = ("directions", "colours", "turn")                                # turn is shown and never judged
EXPECTED = {"acts": ("A", "A_told", "B", "C", "C_plain", "D", "C_valueonly", "B_plain"), "selections": ("A", "E", "E0", "E_alone"), "thin": ("C",)}
NAMES = {"A": "A: one whole code", "A_told": "A_told: one whole code, told as C", "B": "B: act + attribute, nothing pressed", "C": "C: act + attribute, told", "C_plain": "C_plain: C without the reader",
         "D": "D: act + attribute, partners searched", "C_valueonly": "C_valueonly: told the values only", "B_plain": "B_plain: B without the reader", "E": "E: attributes shared with the selection, told",
         "E0": "E0: E, each network its own keys", "E_alone": "E_alone: E, nothing pressed"}
PRESSED = ("C", "C_plain", "C_valueonly", "D", "E", "E0")


def kind_of(what: str) -> str:
    act, value = WHAT_PARTS[world.WHAT.index(what)]
    return "turn" if act == "turn" else "colours" if value.startswith("colour") else "directions"


def judged(run: dict):
    """The held out pairs a claim is about. In the thin table only left and down, the two sides that one act knows."""
    return lambda t: t["status"] in WAYS[run["split"]] and (run["split"] != "thin" or kind_of(t["what"]) != "directions" or WHAT_PARTS[world.WHAT.index(t["what"])][1] in ("left", "down"))


def pairs(run: dict, key: str, group: str = "held", keep=lambda t: True) -> dict[str, float]:
    """{WHAT part: mean over its test rules}. A code the arm does not have counts as 0; a number the arm has no use for gives {}."""
    out = {}
    for t in run["tests"]:
        if t["group"] == group and keep(t) and key in t:
            out.setdefault(t["what"], []).append(t[key] or 0.0)
    return {k: float(np.mean(v)) for k, v in out.items()}


def mean(d) -> float:
    d = list(d.values()) if isinstance(d, dict) else list(d)
    return float(np.mean(d)) if d else float("nan")


def seed_row(run: dict, seed: int, exact: float) -> dict:
    row = {"seed": seed, "known rules": exact, "void": exact < 90, "run": run}
    for kind in KINDS:
        asked = lambda t: judged(run)(t) and kind_of(t["what"]) == kind  # noqa: E731, B023
        find, put = pairs(run, FIND, keep=asked), pairs(run, RIGHT, keep=asked)
        own = [c["own attribute"] for t in run["tests"] if t["group"] == "held" and asked(t) for c in t.get("chosen", []) if c["what right %"] >= 50]
        row[kind] = {"pairs": len(find), "find": mean(find), "find at 50": mean([v >= 50 for v in find.values()]), "put": mean(put), "put at 50": mean([v >= 50 for v in put.values()]),
                     "swap": mean(pairs(run, SWAP, "known", lambda t: t.get(SWAP) is not None and kind_of(t["what"]) == kind)), "own": 100 * mean(own) if own else float("nan")}  # noqa: B023
        row[kind] |= {n: mean(pairs(run, k, keep=asked)) for n, k in (("wrong attribute", WRONG), ("wrong act", ACT), ("left out", BLANK), ("fitted", FITTED), ("arithmetic", SUM), ("views", VIEWS))}
    return row


def finds(row: dict, kind: str) -> bool:
    return row[kind]["find"] >= 70 and row[kind]["find at 50"] >= 0.75


def passes(row: dict, kind: str) -> bool:
    return finds(row, kind) and row[kind]["put"] >= 50 and row[kind]["own"] >= 80


def gap(rows: list[dict], key: str, others: list[dict] | None, other_key: str, kind: str) -> float | None:
    """Mean over the seeds that count for both: rows' number less the other arm's. None when there is nothing to compare."""
    by = {o["seed"]: o for o in others or [] if not o["void"]}
    both = [r[kind][key] - by[r["seed"]][kind][other_key] for r in rows if r["seed"] in by and not r["void"]]
    return float(np.mean(both)) if both and np.isfinite(both).all() else None


def judge(name: str, kind: str, table: dict[str, list[dict]]) -> str:
    """The words of MARKS.md for one arm and one kind of pair, tested in the order written there."""
    rows, pressed = table[name], name in PRESSED
    if len(rows) < 3:
        return f"no verdict: only {len(rows)} of 3 seeds"
    void, failed = [r["seed"] for r in rows if r["void"]], [r["seed"] for r in rows if not r["void"] and pressed and not r[kind]["swap"] >= 80]
    good = [r for r in rows if r["seed"] not in void + failed]
    out = "; ".join(f"{w} in seeds {', '.join(map(str, s))}" for w, s in (("known rules under 90%", void), ("pressure failed", failed)) if s)
    if len(good) < 2:
        return "no verdict: " + out
    tail = f" ({out})" if out else ""
    if all(passes(r, kind) for r in good):
        if len(good) < 3:
            return "not shown: passes in the two seeds that count" + tail
        return with_notes(name, kind, table)
    if sum(r[kind]["put"] < 20 for r in good) >= 2:
        return "REFUTED: the right two codes, put together by name, are under 20% in two or more seeds" + tail
    if all(finds(r, kind) for r in good):
        return "PARTIAL: found, but " + ("by other codes than the value's own" if all(r[kind]["put"] >= 50 for r in good) else "the right two codes, put together by name, do not do it") + tail
    if all(r[kind]["put"] >= 70 and r[kind]["put at 50"] >= 0.75 for r in good):
        return "PARTIAL: put together by name it works, finding it from 3 pairs does not" + tail
    above = gap(good, "find", table.get("A"), "find", kind)
    if all(r[kind]["find"] >= 20 for r in good) and above is not None and above >= 20:
        return "PARTIAL: some of it" + tail
    return "not shown" + tail


def with_notes(name: str, kind: str, table: dict[str, list[dict]]) -> str:
    rows, notes, missing = table[name], [], []
    def against(arm, other_key, limit, words):
        g = gap(rows, "find", table.get(arm), other_key, kind)
        if g is None:
            missing.append(arm if other_key == "find" else f"{arm} {other_key}")
        elif g < limit:
            notes.append(f"{words} ({g:+.1f} points)")
    against("A", "views", -5, "one whole code with views does it better")
    against("A", "fitted", 20, "one whole code with a fitted vector is within 20 points")
    against("A", "arithmetic", 20, "arithmetic on whole codes by name is within 20 points")
    if name.startswith("C"):
        against("A_told", "find", 20, "one whole code told the same is within 20 points")
    if name[0] in "CD":
        against("B_plain" if name == "C_plain" else "B", "find", 20, "without any pressure it is within 20 points")
        if kind == "colours" and name == "C":
            plain = table.get("C_plain", [])
            if len(plain) < 3:
                missing.append("C_plain")
            elif not all(finds(r, kind) for r in plain if not r["void"]) or sum(not r["void"] for r in plain) < 2:
                notes.append("only with the wire that writes a colour: C_plain does not find it")
    if name == "E":
        against("E_alone", "find", 20, "without any pressure it is within 20 points")
        plain = table.get("E0", [])
        if len(plain) < 3:
            missing.append("E0")
        elif not all(finds(r, kind) for r in plain if not r["void"]) or sum(not r["void"] for r in plain) < 2:
            notes.append("shared codes are not enough, the shared keys are needed: E0 does not find it")
    words = "WORKS, BUT " + "; ".join(notes) if notes else "PASS"
    return words + (f" [NOT COMPARED with {', '.join(missing)}: missing]" if missing else "")


def load(folder: Path) -> tuple[dict, float]:
    lines = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
    exact = [r["fresh pairs of known rules exact %"] for r in lines if "fresh pairs of known rules exact %" in r][-1]
    return json.loads((folder / "probe.json").read_text()), exact


def three(rows, get, form="{:.1f}") -> str:
    v = [get(r) for r in rows]
    if all(x != x for x in v):
        return "-"
    return f"**{form.format(np.mean([x for x in v if x == x]))}** ({', '.join('-' if x != x else form.format(x) for x in v)})"


def report(split: str, table: dict[str, list[dict]]) -> None:
    print(f"\n## Split {split}\n\nMean (seeds {', '.join(str(r['seed']) for r in next(iter(table.values())))}). Whole output right, %, but \"swap\" (known pairs, both codes from other rules, changed objects given).\n")
    for kind in KINDS:
        n = max(r[kind]["pairs"] for rows in table.values() for r in rows)
        if not n:
            continue
        print(f"\n### {kind}, {n} pairs a seed{' (shown, not judged)' if kind == 'turn' else ''}\n")
        columns = [("FIND", "find"), ("pairs at 50% or more", "find at 50"), ("PUT TOGETHER", "put"), ("own attribute chosen", "own"), ("wrong attribute", "wrong attribute"), ("wrong act", "wrong act"), ("left out", "left out"),
                   ("FIND in views", "views"), ("fitted vector", "fitted"), ("arithmetic", "arithmetic"), ("swap, known", "swap")]
        print("| arm | known rules | " + " | ".join(c for c, _ in columns) + " |\n|" + "---|" * (len(columns) + 2))
        for name, rows in table.items():
            print(f"| {NAMES[name]} | {three(rows, lambda r: r['known rules'])} | " + " | ".join(three(rows, lambda r, k=k: 100 * r[kind][k] if "at 50" in k else r[kind][k]) for _, k in columns) + " |")  # noqa: B023
    if split != "thin":
        print()
        for name in table:
            if name != "A" and name != "A_told":
                for kind in KINDS[:2]:
                    print(f"- {NAMES[name]}, {kind}: {judge(name, kind, table)}")
    print("\nFIND by how many other acts know the value (directions; pairs of all seeds):")
    for name, rows in table.items():
        by = {}
        for r in rows:
            known = [WHAT_PARTS[b] for _, b in parts.known(split, r["seed"])]
            for w, v in pairs(r["run"], FIND, keep=judged(r["run"])).items():
                if kind_of(w) == "directions":
                    act, value = WHAT_PARTS[world.WHAT.index(w)]
                    by.setdefault(len({a for a, u in known if u == value and a != act}), []).append(v)
        print(f"- {name}: " + ", ".join(f"{n} acts {np.mean(v):.0f} ({len(v)})" for n, v in sorted(by.items())))
    print("\nBy pair, FIND / PUT TOGETHER, mean of the seeds that hold it out:")
    for name, rows in table.items():
        each = {}
        for r in rows:
            put = pairs(r["run"], RIGHT)
            for w, v in pairs(r["run"], FIND).items():
                each.setdefault(w, []).append((v, put.get(w, float("nan"))))
        print(f"- {name}: " + ", ".join(f"{w} {np.mean([a for a, _ in v]):.0f}/{np.mean([b for _, b in v]):.0f}".replace("/nan", "") for w, v in sorted(each.items())))
    print("\nCodes: one what code / tried from 3 pairs, and what an attribute is:")
    for name, rows in table.items():
        r = rows[0]["run"]
        one = r["one code"]
        print(f"- {name}: tried {[x['run']['codes tried']['what'] for x in rows]}, " + (f"entries {[x['run']['one code']['what']['entries in use'] for x in rows]}" if "what" in one else
              f"acts {[x['run']['one code']['act']['entries in use'] for x in rows]} + attributes {[x['run']['one code']['attribute']['entries in use'] for x in rows]}, same value in another act has the same entry {[x['run']['one code']['attribute']['same name, other partner: same entry %'] for x in rows]}"))
    if split == "selections":
        print("\nIn this split 7 old pairs have a value that other acts know, FIND: " + ", ".join(f"{n} {three(rows, lambda r: mean(pairs(r['run'], FIND, keep=lambda t: t['status'] in WAYS['acts'])))}" for n, rows in table.items()))
    print("\nSelections held out (the marked objects right; a mark drawn blind is right in 20 to 30%): " + ", ".join(f"{n} {three(rows, lambda r: mean(selections(r['run'])))}" for n, rows in table.items()))
    if split != "thin":
        print("\nThe old report's rules with its 11 new parts, its pairs, 3 shown, WHERE known here (old model, new vector allowed: 40.8):")
        for name, rows in table.items():
            old = lambda k: three(rows, lambda r: mean([t[k] for t in r["run"]["old tests"] if t["kind"] == "new what" and t["where known here"]]))  # noqa: E731, B023
            print(f"- {name}: find {old(FIND)}, fitted {old(FITTED)}")


def selections(run: dict) -> dict:
    out = {}
    for t in run["tests"]:
        if t["group"] == "select":
            out.setdefault(t["where"], []).append(t["where right"])
    return {k: float(np.mean(v)) for k, v in out.items()}


def test() -> None:
    """Made-up numbers on the real pair lists of the seeds, with the words MARKS.md gives them."""
    def held(split, seed):
        rules = parts.known(split, seed)
        return [(n, parts.status(*parts.what_parts(n), rules), n in parts.OLD_WHAT) for n in parts.held(split, seed)["what"] if parts.what_parts(n)[1]]
    def arm(split="acts", find=5.0, put=0.0, swap=95.0, own=True, exact=98.0, views=5.0, fitted=30.0, sums=5.0, seeds=(0, 1, 2), half=None):
        """A number, or {kind: number}, or a list with one of these a seed. `half`: this many directions at 100, the others at 0."""
        rows = []
        for seed in seeds:
            now = lambda v: v[seed] if isinstance(v, list) else v  # noqa: E731, B023
            of = lambda v, k: (now(v)[k] if isinstance(now(v), dict) else now(v))  # noqa: E731
            tests, at = [], 0
            for what, status, old in held(split, seed):
                k = kind_of(what)
                f = of(find, "directions" if k == "turn" else k)
                if half is not None and k == "directions":
                    f, at = (100.0 if at < half else 0.0), at + 1
                p = of(put, "directions" if k == "turn" else k)
                tests.append({"group": "held", "what": what, "status": status, "old": old, FIND: f, RIGHT: p, WRONG: 1.0, ACT: 0.0, BLANK: 0.0, FITTED: of(fitted, "directions" if k == "turn" else k), SUM: of(sums, "directions" if k == "turn" else k),
                              VIEWS: of(views, "directions" if k == "turn" else k), "chosen": [{"own attribute": now(own), "what right %": f}]})
            for what in ("recolour_9", "slide_right"):
                tests.append({"group": "known", "what": what, "status": "met", "old": False, SWAP: of(swap, kind_of(what)), RIGHT: 90.0, FIND: 95.0})
            rows.append(seed_row({"split": split, "tests": tests}, seed, now(exact)))
        return rows
    base = {"A": arm(), "A_told": arm(find=30.0), "B": arm(find=10.0), "C_plain": arm(find=90.0, put=90.0)}
    def words(kind, name="C", others=base, **k):
        return judge(name, kind, others | {name: arm(**k)})
    d, c = "directions", "colours"
    cases = [
        ("a plain pass", "PASS", words(d, find=90.0, put=90.0)),
        ("known rules at 80", "no verdict: known rules", words(d, find=90.0, put=90.0, exact=80.0)),
        ("find 60, right codes 10, swaps 23 is no pass", "no verdict: pressure failed", words(d, find=60.0, put=10.0, swap=23.0)),
        ("find 90 and known swaps 60 is no pass", "no verdict: pressure failed", words(d, find=90.0, put=90.0, swap=60.0)),
        ("swaps fail for directions only: colours are still judged", "PASS", words(c, find=90.0, put=90.0, swap={c: 95.0, d: 23.0})),
        ("found, but by other codes than the value's own", "PARTIAL: found, but by other", words(d, find=90.0, put=90.0, own=False)),
        ("found, but the right codes give 40", "PARTIAL: found, but the right", words(d, find=90.0, put=40.0)),
        ("half of the directions at 100", "PARTIAL: some", words(d, half=4, put=60.0)),
        ("right codes at 5 in all seeds", "REFUTED", words(d, find=10.0, put=5.0)),
        ("the same with one void seed", "REFUTED", words(d, find=10.0, put=5.0, exact=[98.0, 98.0, 70.0])),
        ("the same with one seed whose pressure failed", "REFUTED", words(d, find=10.0, put=5.0, swap=[95.0, 40.0, 95.0])),
        ("the same with two void seeds", "no verdict", words(d, find=10.0, put=5.0, exact=[98.0, 70.0, 70.0])),
        ("colours 60 and directions 0: directions refuted", "REFUTED", words(d, find={c: 60.0, d: 0.0}, put={c: 60.0, d: 0.0})),
        ("colours 60 and directions 0: colours not refuted", "PARTIAL: some", words(c, find={c: 60.0, d: 0.0}, put={c: 60.0, d: 0.0})),
        ("two good seeds pass", "not shown: passes in the two", words(d, find=90.0, put=90.0, exact=[98.0, 98.0, 70.0])),
        ("the executor can, finding cannot", "PARTIAL: put together", words(d, find=30.0, put=80.0)),
        ("nothing much", "not shown", words(d, find=15.0, put=45.0)),
        ("views do better", "WORKS, BUT one whole code with views", words(d, find=80.0, put=90.0, others=base | {"A": arm(views=97.0)})),
        ("views are 3 points better", "PASS", words(d, find=94.0, put=94.0, others=base | {"A": arm(views=97.0)})),
        ("a told whole code is as good", "WORKS, BUT one whole code told", words(d, find=90.0, put=90.0, others=base | {"A_told": arm(find=85.0)})),
        ("B is as good on colours only: colours", "WORKS, BUT without any pressure", words(c, find=90.0, put=90.0, others=base | {"B": arm(find={c: 98.0, d: 8.0})})),
        ("B is as good on colours only: directions", "PASS", words(d, find=90.0, put=90.0, others=base | {"B": arm(find={c: 98.0, d: 8.0})})),
        ("arithmetic is as good on colours", "WORKS, BUT arithmetic", words(c, find=90.0, put=90.0, others=base | {"A": arm(sums={c: 99.0, d: 37.0})})),
        ("a fitted vector is as good", "WORKS, BUT one whole code with a fitted", words(d, find=90.0, put=90.0, others=base | {"A": arm(fitted=80.0)})),
        ("the colour wire alone", "WORKS, BUT only with the wire", words(c, find=90.0, put=90.0, others=base | {"C_plain": arm(find=20.0, put=20.0)})),
        ("a missing arm is named", "PASS [NOT COMPARED with A_told", words(d, find=90.0, put=90.0, others={k: v for k, v in base.items() if k != "A_told"})),
        ("a void A run is not a base", "PASS [NOT COMPARED with A views", words(d, find=90.0, put=90.0, others=base | {"A": arm(exact=70.0)})),
        ("two seeds only", "no verdict: only 2", words(d, find=90.0, put=90.0, seeds=(0, 1))),
    ]
    s = lambda **k: arm("selections", **k)  # noqa: E731
    second = {"A": s(), "E_alone": s(find=5.0), "E0": s(find=5.0)}
    cases += [("claim 2 with E0 failing", "WORKS, BUT shared codes are not enough", judge("E", c, second | {"E": s(find=90.0, put=90.0)})),
              ("claim 2 with E0 as good", "PASS", judge("E", c, second | {"E": s(find=90.0, put=90.0), "E0": s(find=88.0, put=90.0)})),
              ("claim 2, nothing pressed is as good", "WORKS, BUT without any pressure", judge("E", c, second | {"E": s(find=90.0, put=90.0), "E0": s(find=88.0), "E_alone": s(find=80.0)}))]
    for label, start, got in cases:
        assert got.startswith(start), (label, start, got)
    print(f"verdict: {len(cases)} made-up cases judged as MARKS.md says")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        return test()
    print("# Verdict by MARKS.md\n\n\"Told\" arms know which known rules share a value or an act. Nothing here predicts ARC accuracy.")
    for split, names in EXPECTED.items():
        table, missing = {}, []
        for name in names:
            arm, _, tail = name.partition("_")
            for seed in range(3):
                run = f"{arm}_{split}_s{seed}{'_' + tail if tail else ''}"
                if not (args.runs / run / "probe.json").exists():
                    missing.append(run)
                    continue
                table.setdefault(name, []).append(seed_row(load(args.runs / run)[0], seed, load(args.runs / run)[1]))
        if missing:
            print(f"\n**MISSING, split {split}: {len(missing)} of {3 * len(names)} runs: {', '.join(missing)}**")
        if table:
            report(split, table)


if __name__ == "__main__":
    main()
