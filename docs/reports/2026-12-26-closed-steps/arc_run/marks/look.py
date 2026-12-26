"""look.py <checkpoint> <out.json>      what the two closed steps of a run do on tasks no run was trained on. 1 to 2 minutes, under 6 GiB. look.sh sets the run's switches (SRC=<the run's src>) and calls it; verdict.py holds the result against the limits.

  held    402 BARC tasks whose choice our library can name (the gate's exam) and `usual`, the 400 of the first trial: three pairs shown, the fourth asked. Questions, seeds, twins and the order of the batches are those of gate.py, so the
          numbers stand beside the gate's. "marks right": step 1 marks exactly what the fixed rule marks on the asked pair, with the task's own first code and with the first codes of three other tasks
  exchange  520 hand-made squares on real grids: ONE code of the host's program is replaced by the donor's (another choice / another deed, other grids); is the answer the wanted one? `wrong part`: the code of a third task. ALL squares count.
          Beside it the same over marks that we draw in (only step 2 is asked), and for "which" the marks alone (only step 1 is asked)
  names   600 hand-made tasks: how often do two on other grids have the same first / second code, by what they have in common"""
import sys, os, json, time, pickle, random, collections
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.dont_write_bytecode = True; sys.path.insert(0, os.environ.get("SRC", str(H.parent / "tree/src")))
import torch
CUDA = torch.cuda.is_available(); torch.set_num_threads(4)
if CUDA: torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GIB", 6)) * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
import list_steps

t0 = time.time(); L = list_steps.load(sys.argv[1], device="cuda" if CUDA else "cpu"); G = pickle.load(open(H / "data/gate_held.pkl", "rb")); D = pickle.load(open(H / "data/data_held.pkl", "rb")); Q = pickle.load(open(H / "data/squares.pkl", "rb")); TW = pickle.load(open(H / "data/twins.pkl", "rb"))
few = int(os.environ.get("FEW", 0))                                            # a short try on the processor
if few: G["tasks"], D = G["tasks"][:few], D[:few]; Q["squares"] = Q["squares"][:few] + Q["squares"][-few:]; need = {t for q in Q["squares"] for t in (q["host"], q["donor"], q["wrong"], q["want"])}; Q["tasks"] = {k: v for k, v in Q["tasks"].items() if k in need}
pairs = lambda g, n: [(x, y) for x, y, _ in g[:n]]; ends = lambda g, n: [y.shape for _, y, _ in g[:n]]; T, SQ = Q["tasks"], Q["squares"]; pc = lambda v: round(100 * float(np.mean(v)), 1) if len(v) else None  # noqa: E731
whole = lambda b, wrong: (L.per(b, wrong) == 0).cpu().numpy(); paint = lambda c, b, m: L.step2(c, b, m).argmax(-1); told = lambda b, g: L.flat(b, g).to(b["x"].device)  # noqa: E731


def held(tasks, twins, name):
    R, codes = collections.defaultdict(list), []; add = lambda k, v: R[k].extend(np.asarray(v).tolist())  # noqa: E731
    for i in range(0, len(tasks), 40):
        g = [v for _, v in tasks[i:i + 40]]; w = twins[i:i + 40]; h = L.read([pairs(v, 3) for v in g]); codes.append(h.cpu().numpy()); shown = [ends(v, 3) for v in g]; b = L.asked([v[3][0] for v in g], shown)
        m, y = told(b, [v[3][2] for v in g]).bool(), told(b, [v[3][1] for v in g]).long(); a = L.step1(h[:, 0], b) > 0; right = whole(b, a != m); both, some = L.per(b, a & m), L.per(b, a | m).clamp(min=1); over = whole(b, paint(h[:, 1], b, m) != y); none = paint(h[:, 1], b, torch.zeros_like(m))
        add("marks right", right); add("marks right, first code of other tasks", np.mean([whole(b, (L.step1(h[:, 0].roll(q), b) > 0) != m) for q in (1, 2, 4)], 0)); add("marks, likeness", (both / some).cpu().numpy()); add("marks nothing", whole(b, a)); add("two steps right", whole(b, paint(h[:, 1], b, a) != y))
        add("over the rule's marks", over); add("nothing marked", whole(b, none != y)); add("nothing marked, picture kept", whole(b, none != b["x"]))
        b2 = L.asked([x for x, _, _ in w], shown); put, y2 = told(b2, [u for _, _, u in w]).bool(), told(b2, [v for _, v, _ in w]).long(); o = paint(h[:, 1], b2, m); had = L.per(b2, put).cpu().numpy() > 0
        add("twin in: over the rule's marks", whole(b2, o != y2)[had]); add("same questions without twin", over[had]); add("twin itself left alone", whole(b2, (o != b2["x"]) & put)[had])
    codes = np.concatenate(codes); out = {k: pc(v) for k, v in R.items()}; out.update({"questions": len(tasks), "twins": len(R["twin itself left alone"]), "different codes": [len(set(codes[:, k])) for k in (0, 1)], "commonest code %": [pc(codes[:, k] == np.bincount(codes[:, k]).argmax()) for k in (0, 1)]})
    print(name, json.dumps(out), flush=True); return out, {k: v for k, v in R.items()}


def exchange():
    keys, C, ok = list(T), {}, {}
    for i in range(0, len(keys), 40):
        ks = keys[i:i + 40]; h = L.read([pairs(T[k], 4) for k in ks]); b = L.asked([T[k][4][0] for k in ks], [ends(T[k], 4) for k in ks]); m, y = told(b, [T[k][4][2] for k in ks]).bool(), told(b, [T[k][4][1] for k in ks]).long(); a = L.step1(h[:, 0], b) > 0
        for k, c, r, s in zip(ks, h.tolist(), whole(b, paint(h[:, 1], b, a) != y), whole(b, a != m)): C[k], ok[k] = c, (r, s)
    out = {"hand-made tasks right": pc([v[0] for v in ok.values()]), "their marks right": pc([v[1] for v in ok.values()])}; raw = {}
    for part, k in (("which", 0), ("do", 1)):
        sq = [q for q in SQ if q["part"] == part]; res = collections.defaultdict(list)
        for i in range(0, len(sq), 40):
            qs = sq[i:i + 40]; b = L.asked([T[q["want"]][4][0] for q in qs], [ends(T[q["host"]], 4) for q in qs]); m, y = told(b, [T[q["want"]][4][2] for q in qs]).bool(), told(b, [T[q["want"]][4][1] for q in qs]).long(); d = b["x"].device; code = lambda n, j: torch.tensor([C[q[n]][j] for q in qs], device=d)  # noqa: B023, E731
            for n in ("host", "donor", "wrong", "want"):
                w, o = (code(n, 0), code("host", 1)) if k == 0 else (code("host", 0), code(n, 1)); a = L.step1(w, b) > 0; res["program " + n] += whole(b, paint(o, b, a) != y).tolist(); res["alone " + n] += (whole(b, a != m) if k == 0 else whole(b, paint(o, b, m) != y)).tolist()
        r = {n: np.array(v) for n, v in res.items()}; same = lambda n: [C[q[n]][k] == C[q["want"]][k] for q in sq]; own = r["alone want"]; known = np.array([ok[q["host"]][0] and ok[q["donor"]][0] for q in sq], bool)  # noqa: B023, E731
        out[part] = {"squares": len(sq), "moved, all squares": pc(r["program donor"]), "wrong part": pc(r["program wrong"]), "nothing moved": pc(r["program host"]), "host and donor right": int(known.sum()), "moved there": pc(r["program donor"][known]), "wrong part there": pc(r["program wrong"][known]),
                     "same code, donor and wanted": pc(same("donor")), "same code, wrong and wanted": pc(same("wrong")), ("marks alone" if k == 0 else "over marks drawn by us"): {"own code right": pc(own), "squares with own code right": int(own.sum()), "donor's code there": pc(r["alone donor"][own]), "wrong part there": pc(r["alone wrong"][own]), "donor's code, all": pc(r["alone donor"]), "wrong part, all": pc(r["alone wrong"])}}
        raw[part] = {n: v.astype(int).tolist() for n, v in r.items()}
    print("exchange of one code", json.dumps(out), flush=True); return out, raw


def names(n=600):
    keys = sorted(T, key=str); random.Random(1).shuffle(keys); keys = keys[:n]; every = []
    for i in range(0, len(keys), 40):
        ks = keys[i:i + 40]
        for k, w in zip(ks, L.read([pairs(T[k], 4) for k in ks]).tolist()): c, d = Q["names"][k]; every.append((k[0], c.split("|", 1)[1] if c[0] in "om" else c, d, w))
    out = collections.defaultdict(list)
    for i, a in enumerate(every):
        for b in every[:i]:
            if a[0] != b[0]: out[("same choice" if a[1] == b[1] else "other choice") + ", " + ("same deed" if a[2] == b[2] else "other deed")].append((a[3][0] == b[3][0], a[3][1] == b[3][1]))
    out = {k: dict(pairs=len(v), first=pc([x for x, _ in v]), second=pc([y for _, y in v])) for k, v in sorted(out.items())}; print("names", json.dumps(out), flush=True); return out


if __name__ == "__main__":
    c = torch.load(sys.argv[1], map_location="cpu", weights_only=False, mmap=True); out = dict(checkpoint=sys.argv[1], epoch=c.get("epoch"), half=L.half); raw = {}
    print(f"{sys.argv[1]}: epoch {out['epoch']}, the first code is read from {'picture -> the marked things alone' if L.half else 'the whole pair'}", flush=True)
    out["chance"] = {k: round(float(v), 1) for k, v in G.items() if k not in ("tasks", "fit")}; out["held"], raw["held"] = held(G["tasks"], TW["held"], "held, choice can be named"); out["usual"], raw["usual"] = held(D, TW["usual"], "the 400 of the trial"); out["exchange"], raw["exchange"] = exchange(); out["names"] = names()
    out["seconds"], out["GiB"] = round(time.time() - t0), round(torch.cuda.max_memory_reserved() / 2 ** 30, 1) if CUDA else 0; Path(sys.argv[2]).write_text(json.dumps(out, indent=1)); Path(sys.argv[2]).with_suffix(".answers.json").write_text(json.dumps(raw)); print(f"{out['seconds']} s, {out['GiB']} GiB -> {sys.argv[2]}")
