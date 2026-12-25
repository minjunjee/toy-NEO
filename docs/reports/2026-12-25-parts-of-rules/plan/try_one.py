"""The one-piece form given the same chance as the list (attack_run/free.py): it reads the program from all three shown pairs or from one of them, tries each reading on the three shown pairs and keeps the one that reproduces most.
The same 250 questions a group.  try_one.py <checkpoint> <out.json> <group> [group ..]     (run inside attack_run; reads only)"""
import sys, os, json, time; sys.dont_write_bytecode = True
ck, OUT, GROUPS = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.argv = ["p3.py", "one", "0", "none.json"]; src = open("p3.py").read(); cut = src.index('if os.environ.get("LOAD")'); exec(compile(src[:cut], "p3.py", "exec"))
m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(ck, map_location="cuda").items()}); m.eval(); bad, _ = pickle.load(open("out/pilotparts.pkl", "rb"))
f = open("free.py").read(); a, b = f.index("ID = lambda"), f.index("def write_marks"); MANY = 250; exec(compile(f[a:b], "free.py", "exec"))
r_, r2_ = f.index("def right(todo)"), f.index("res = {}"); exec(compile(f[r_:r2_], "free.py", "exec")); res = {}
for g in GROUPS:
    t0 = time.time(); I = list(items(g)); cand = lambda i: [i["own"], *([o] for o in i["own"])]  # noqa: E731
    todo = [(n, c, j) for n in range(len(I)) for c in range(4) for j in range(4)]
    T = dict(zip(todo, right([("whole", cand(I[n])[c], I[n]["r"] if j == 3 else I[n]["own"][j]) for n, c, j in todo])))
    for n, i in enumerate(I):
        score = [sum(T[n, c, j] for j in range(3)) for c in range(4)]; c = max(range(4), key=lambda c: (score[c], -c))
        i["ok"] = dict(all_three=T[n, 0, 3], kept=T[n, c, 3], any=any(T[n, c, 3] for c in range(4)), sure=score[c] == 3, sure_right=score[c] == 3 and T[n, c, 3]); i["score"] = score
    by_score = {s: (sum(max(i["score"]) == s for i in I), sum(i["ok"]["kept"] for i in I if max(i["score"]) == s)) for s in range(4)}
    res[g] = [dict(rule=i["rule"], ok=i["ok"], score=i["score"], own_colours=i["rule"][0] not in bad) for i in I]; print(ck.split("/")[-1], g, len(I), {k: sum(r["ok"][k] for r in res[g]) for k in res[g][0]["ok"]}, "| shown pairs reproduced: questions, right", by_score, "| without the 6 choices that move", {k: sum(r["ok"][k] for r in res[g] if r["own_colours"]) for k in res[g][0]["ok"]}, round(time.time() - t0), "s", round(torch.cuda.max_memory_reserved() / 2**30, 2), "GiB", flush=True)
    json.dump(res, open(OUT, "w"))
