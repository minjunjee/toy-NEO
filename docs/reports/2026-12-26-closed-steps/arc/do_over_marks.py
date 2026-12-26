"""do_over_marks.py <arm>   Does step 2's code mean the same in another task, when the marks are right? The asked picture carries the fixed rule's marks for the wanted rule (A, d2); the second code comes from: the wanted task itself, a donor (another choice B, the same deed d2, other grids), a task with another deed, the host (A, d1).
And the same for step 1 with the marks as the goal: the first code from the wanted task (B, d1), a donor (B, d2) on other grids, a task with a third choice, the host."""
import sys, os; ARM_ = sys.argv[1]; sys.argv = ["trial.py", ARM_, "1"]
src = open(os.path.dirname(os.path.abspath(__file__)) + "/trial.py").read(); exec(compile(src[:src.index('if __name__ == "__main__":')], os.path.abspath(__file__), "exec"))
if DEV == "cuda": torch.cuda.set_per_process_memory_fraction(4.4 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
build_all(); t0 = time.time()
if os.path.exists(f"{HERE}/{ARM}.pt"): c = torch.load(f"{HERE}/{ARM}.pt", map_location=DEV); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"])
m.eval(); s.eval(); T = Q["tasks"]; SQ = Q["squares"] if not SMOKE else Q["squares"][:2] + Q["squares"][-2:]; keys = sorted({t for q in SQ for t in (q["host"], q["donor"], q["wrong"], q["want"])}); C = {}; r = random.Random(0); out = {}
with torch.no_grad(), amp():
    for i in range(0, len(keys), 40):
        ks = keys[i:i + 40]; b = ready(cuda(batch([T[k] for k in ks], r, False, False, shown=4, guess=False))); v, _ = read(b, False); C.update(zip(ks, s.nearest(v).tolist()))
    for part, k in (("do", 1), ("which", 0)):
        sq = [q for q in SQ if q["part"] == part]; res = {n: [] for n in ("want", "donor", "wrong", "host")}; done = []
        for i in range(0, len(sq), 40):
            qs = sq[i:i + 40]; b = ready(cuda(batch([T[q["want"]] for q in qs], r, False, False, shown=4, guess=False)))
            for n in res:
                e = F.normalize(s.codes[k], dim=-1)[torch.tensor([C[q[n]][k] for q in qs], device=DEV)][:, None].expand(-1, 2, -1)
                bad = (paint(step(b, e, 1, b["marks"].float()), b["x"]).argmax(-1) != b["y"]) if k else (s.mark(step(b, e, 0))[:, 0].float() > 0) != b["marks"]; res[n] += (summed(bad, b) == 0).tolist()
        res = {n: np.array(v) for n, v in res.items()}; kinds = np.array(["/".join(map(str, Q["names"][q["want"]][1][:2])) if k else Q["names"][q["want"]][0].split("|")[-1] for q in sq]); known = res["want"]
        out[part] = {"right with the code of: " + n: round(100 * float(v.mean()), 1) for n, v in res.items()}; out[part].update({"squares": len(sq), "where the wanted task's own code is right": int(known.sum()), "donor there": round(100 * float(res["donor"][known].mean()), 1) if known.any() else None, "wrong there": round(100 * float(res["wrong"][known].mean()), 1) if known.any() else None})
        same = np.array([C[q["donor"]][k] == C[q["want"]][k] for q in sq]); sbad = np.array([C[q["wrong"]][k] == C[q["want"]][k] for q in sq]); out[part]["the very same code: donor, wrong"] = [round(100 * same.mean(), 1), round(100 * sbad.mean(), 1)]
        if k: out[part]["by deed (squares, own, donor, wrong, same code)"] = {d: [int((kinds == d).sum())] + [round(100 * float(x[kinds == d].mean()), 1) for x in (res["want"], res["donor"], res["wrong"], same)] for d in sorted(set(kinds))}
say(ARM_, json.dumps(out, indent=0)); say(f"{time.time() - t0:.0f} s"); json.dump(out, open(f"{HERE}/do_over_marks_{ARM_}.json", "w"), indent=1) if not SMOKE else 0
