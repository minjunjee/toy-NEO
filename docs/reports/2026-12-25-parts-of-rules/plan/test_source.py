"""The question source alone: speed, shares, that every question is answerable from what it shows, that nothing kept back is asked or shown, tokens a question.   test_source.py <list|told> <questions>"""
import os, sys, time, json, collections; sys.dont_write_bytecode = True
arm, n = sys.argv[1], int(sys.argv[2]); H = os.path.dirname(os.path.abspath(__file__)); E = "/data/minjun_dev/toy-NEO/arc/external"; RUN = "neo_on_arc_base_spliced_off_bank_all6_s42"
os.environ.update(json.load(open(f"{E}/mdl_work/{RUN}/specs/neo/{RUN}.environment.json")), CUDA_VISIBLE_DEVICES="", MDLARC_NEO_TWO_GRIDS="24", MDLARC_NEO_PARTS=arm, MDLARC_NEO_PARTS_SHARE="0.14"); sys.path[:0] = [H + "/tree/src"]
import numpy as np, common, parts_practice as pp
t = time.time(); s = pp.steps(); print("loaded in", round(time.time() - t, 1), "s; choices", sum(map(len, s.choices.values())), "in", len(s.choices), "classes; acts", len(s.after), "in", len(s.acts), "classes; joinings with 4 tasks", len(s.rule))
T = json.load(open(H + "/made/parts_test.json")); held = {tuple(k) for k in T["held"]}; new_c, new_b = set(T["new_choices"]), set(T["new_acts"]); count, tok, forms = collections.Counter(), collections.defaultdict(list), collections.Counter(); part = collections.defaultdict(collections.Counter)
t = time.time(); Q = [s.draw_numbers(i) for i in range(n)]; print(round(1000 * (time.time() - t) / n, 1), "ms a question")
for q in Q:
    f = q["form"]; forms[f] += 1; shown, asked = s.pairs(q); tokens, sep = common.encode_context(shown, asked); tok[f].append((len(tokens), len(tokens) - sep - 1, len(shown)))
    if f == "choice": assert s.cc[q["part"]] not in new_c; part[f][int(s.cc[q["part"]])] += 1
    if f == "act": assert s.cb[q["part"]] not in new_b and not any((c, q["part"]) in held for *_, c in (*q["shown"], q["asked"])); part[f][int(s.cb[q["part"]])] += 1
    if f in ("own", "told"): assert tuple(q["part"]) not in held and s.cc[q["part"][0]] not in new_c and s.cb[q["part"][1]] not in new_b and not any((c, q["part"][1]) in held for *_, c in q.get("act", ())); part[f][int(s.cb[q["part"][1]])] += 1
    for p in (*shown, asked):
        x = p.get("beside") or p["input"]; marks = p["output"] if f in ("choice", "between") or ("beside" not in p and any(v == 14 for r in p["output"] for v in r)) else p["input"] if "beside" in p else None
        if marks is not None: assert len(marks) == len(x) and all(v in (14, u) for r, e in zip(marks, x) for v, u in zip(r, e)) and any(v != 14 for r in marks for v in r)
print("forms", dict(forms)); [print(f, "tokens a question", round(np.mean([v[0] for v in q]), 1), "answer", round(np.mean([v[1] for v in q]), 1), "largest", max(v[0] for v in q), "pairs shown", dict(collections.Counter(v[2] for v in q)), "| questions a class of", n, "drawn: classes", len(part[f]), "least, middle, most", (min(part[f].values()), int(np.median(list(part[f].values()))), max(part[f].values())) if part[f] else "") for f, q in tok.items()]
print("mean tokens", round(np.mean([v[0] for q in tok.values() for v in q]), 1), "answer", round(np.mean([v[1] for q in tok.values() for v in q]), 1), "| nothing kept back was drawn; every marking is the picture's own colours or empty")
