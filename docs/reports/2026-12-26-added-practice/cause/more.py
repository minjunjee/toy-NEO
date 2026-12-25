"""run.sh <run> <GPU> more.py <epoch>    on one checkpoint, after measure.py has written its programs:
  operations   the programs of pairs that show one of the 52 practised operations alone (on small grids of training tasks), each pair read alone
  turned       every demonstration of the evaluation tasks asked from the others: how likely are the right answer, the right answer turned (7) or with two of its colours exchanged? (no evaluation output opened)
  agreed       the LOO questions and, for describing only, the test questions, with ONE program handed to all shown pairs: that of the pair which agrees most with the others"""
import itertools, pickle, random, sys, time, collections
from pathlib import Path
import numpy as np
C = Path(__file__).resolve().parent; sys.path[:0] = ["/home/minjun_dev/toy-NEO/scripts/arc"]
import mdl_model, torch, torch.nn.functional as F
torch.cuda.set_per_process_memory_fraction(0.075); run, e = sys.argv[1], sys.argv[2]; most = 40000; t0 = time.time()
W, R = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"), Path("/data/minjun_dev/toy-NEO/runs_mdlarc")
folder = R / {"neo_once_rearc": "neo-once-rearc-rearc-d384-e330"}.get(run, f"{run.replace('_', '-')}-d384-e330") / "pretrain"
common, model, saved = mdl_model.load(W / run / "src", folder / ("tiny.pt" if e == "330" else f"tiny.epoch{int(e):03d}.pt")); longest = model.config.max_seq_len; assert saved["epoch"] == int(e)
got, kept, given = {}, [], [None]
def per_question(logits, targets, valid, sequence_ids=None, num_sequences=None):
    s, l, t = sequence_ids[valid], logits[valid].float(), targets[valid]; z = lambda: torch.zeros(num_sequences, device=l.device)
    got["wrong"] = z().index_add(0, s, (l.argmax(-1) != t).float()).cpu().numpy(); got["nll"] = z().index_add(0, s, F.cross_entropy(l, t, reduction="none")).cpu().numpy(); return torch.zeros(6, device=l.device, dtype=torch.long)
model._compute_training_metric_counts = per_question; programmer = model._programmer_codes
def write(*a, **k):
    if given[0] is not None: return given[0].cuda(), {}
    out = programmer(*a, **k); kept.append(out[1].get("code_chosen") if isinstance(out, tuple) else None); return out
model._programmer_codes = write
def ask(pairs, x, y, view=0, colours=None, **about): return mdl_model.sequence(common, pairs, {"input": x, "output": y}, longest, view, None if colours is None else torch.tensor(colours), **about)
def run_all(qs, programs=None):
    """right, nll by question; programs: question number -> what the executor reads for each of its pairs"""
    for i, z in enumerate(qs): z["at"] = i
    right, nll, codes = np.zeros(len(qs), bool), np.zeros(len(qs)), [None] * len(qs)
    for b in mdl_model.batches(qs, most):
        at = [z["at"] for z in b]; kept.clear(); given[0] = None if programs is None else torch.cat([programs(z) for z in b]); mdl_model.forward(model, b, compute_training_metrics=True); given[0] = None
        right[at], nll[at] = got["wrong"] == 0, got["nll"]
        if programs is None and kept[0] is not None:
            c, s = kept[0].cpu().numpy(), 0
            for z in b: codes[z["at"]] = c[s:s + z["pairs"]]; s += z["pairs"]
    return right, nll, codes
Q = pickle.load(open(C / "lists.pkl", "rb")); out = {}; prog = model.program if hasattr(model, "program") else None
if prog is not None:                                                       # operations
    sys.path.append("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_spliced/src"); import output_rules, spliced_programs
    own = {q["key"][1]: q["pairs"] for q in Q if q["key"][0] == "new"}; pool = [(t, [g for g in (p["input"], p["output"]) if len(g) * len(g[0]) <= 100]) for t in sorted(own) for p in own[t]]; pool = [x for x in pool if x[1]]
    OPS = [("turn", k) for k in range(1, 8)] + [("exchange", a, b) for a, b in itertools.combinations(range(10), 2)]; shown = [(o, p) for o in OPS for p in spliced_programs.shown_alone(o, pool, random.Random(str(o)), 24, "")]
    _, _, c = run_all([ask([p], [[0]], [[0]]) for _, p in shown]); out["op"], out["op_codes"] = np.array([OPS.index(o) for o, _ in shown]), np.stack([x[0] for x in c])
    print("operations read", len(shown), f"{time.time() - t0:.0f} s", flush=True)
import common as COM
qs, about = [], []
for n, q in enumerate(Q):                                                  # turned
    if q["key"][0] != "loo" or q["key"][3]: continue
    seen, y = [q["y"]], q["y"]; ways = [("turn", k) for k in range(1, 8)] + [("exchange", a, b) for a, b in itertools.combinations(sorted({c for r in y for c in r}), 2)][:15]
    for w in ways:
        z = COM.apply_dihedral_transform(y, w[1]) if w[0] == "turn" else [[{w[1]: w[2], w[2]: w[1]}.get(c, c) for c in r] for r in y]
        if z not in seen: seen.append(z); qs.append(ask(q["pairs"], q["x"], z)); about.append((n, w[0] == "turn", w[1]))
    qs.append(ask(q["pairs"], q["x"], y)); about.append((n, False, -1))
r, nll, _ = run_all(qs); out["turned_about"], out["turned_nll"], out["turned_top"] = np.array(about, dtype=int), nll, r; print("turned", len(qs), f"{time.time() - t0:.0f} s", flush=True)
if prog is not None:                                                       # agreed
    z = np.load(C / f"out/{run}-e{e}.npz"); book, ww, blank = (F.normalize(prog.codes.detach().float(), dim=-1).cpu(), prog.write.detach().float().cpu(), prog.blank.detach().float().cpu())
    AT = getattr(prog, "at_once", 0)
    def reads(c):                                                          # as Program.forward
        v = book[torch.as_tensor(c.astype(np.int64))]; v = torch.einsum("sc,scw->w", v, ww)[None].expand(AT, -1) if AT else v @ ww
        return F.rms_norm(torch.cat([blank[None], v]), (blank.numel(),))
    def medoid(c): return c[int((c[:, None] == c[None]).sum((1, 2)).argmax())]
    these = [n for n, q in enumerate(Q) if q["key"][0] in ("loo", "test")]; q_ = [ask(Q[n]["pairs"], Q[n]["x"], Q[n]["y"], Q[n]["view"], Q[n]["colours"], n=n) for n in these]
    same = lambda x: torch.stack([reads(c) for c in z["codes"][x["n"]][:x["pairs"]]]); one = lambda x: reads(medoid(z["codes"][x["n"]][:x["pairs"]]))[None].expand(x["pairs"], -1, -1)
    r0, _, _ = run_all(q_[:400], same); print("check: the same programs handed back, answers that differ", int((r0 != (z["wrong"][these[:400]] == 0)).sum()), "of 400", flush=True)
    r, nll, _ = run_all(q_, one); out["agreed_at"], out["agreed_right"] = np.array(these), r; print("agreed", len(q_), f"{time.time() - t0:.0f} s", flush=True)
np.savez_compressed(C / f"out/more-{run}-e{e}.npz", **out); print("done", f"{time.time() - t0:.0f} s, {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GiB")
