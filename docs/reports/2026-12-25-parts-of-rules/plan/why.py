"""Were the practised halves learned on the training's own kind of question, or only not carried to new pictures?   why.py <checkpoint> <out.json> <questions a form>"""
import sys, os; src = open(os.path.dirname(os.path.abspath(__file__)) + "/measure_parts.py").read().split("for g in sys.argv[5:]")[0]; exec(compile(src, "measure_parts", "exec"))
import parts_practice as PP
P = PP.steps(); N = int(sys.argv[3]); res = {}; rows = []
for form in os.environ.get("FORMS", "choice act between").split():
    qs = [P.draw_numbers(10**9 + i, "list", form) for i in range(N)]; pr = [P.pairs(q) for q in qs]
    if form == "act": ok = right([(s, a) for s, a in pr])
    else:
        pic = [a["input"] if form == "choice" else a["beside"] for _, a in pr]; got = marks([(s, bare(a), x) for (s, a), x in zip(pr, pic)]); ok = [g == a["output"] for g, (_, a) in zip(got, pr)]
    part = [int(q["part"]) for q in qs]; many = [len(q["shown"]) for q in qs]; cells = [len(a["output"]) * len(a["output"][0]) for _, a in pr]
    res[form] = dict(all=rate(ok, part), by_shown={k: rate([o for o, m_ in zip(ok, many) if m_ == k], [p for p, m_ in zip(part, many) if m_ == k]) for k in sorted(set(many))}, by_cells={str(k): rate([o for o, c_ in zip(ok, cells) if k[0] <= c_ < k[1]], [p for p, c_ in zip(part, cells) if k[0] <= c_ < k[1]]) for k in ((0, 50), (50, 100), (100, 2000))})
    rows += [(form, p, m_, c_, bool(o)) for p, m_, c_, o in zip(part, many, cells, ok)]; print(form, json.dumps(res[form]), round(time.time() - T0), "s", flush=True)
json.dump(dict(res=res, rows=rows), open(OUT, "w"))
