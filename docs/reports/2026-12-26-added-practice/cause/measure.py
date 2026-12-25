"""run.sh <run> <GPU> measure.py <epoch,epoch,..>    the fixed questions of lists.pkl on checkpoints of one run. Writes out/<run>-e<epoch>.npz"""
import collections, pickle, sys, time, json
from pathlib import Path
import numpy as np
C = Path(__file__).resolve().parent; sys.path[:0] = ["/home/minjun_dev/toy-NEO/scripts/arc"]
import mdl_model, torch, torch.nn.functional as F
torch.cuda.set_per_process_memory_fraction(0.075); run, epochs = sys.argv[1], sys.argv[2].split(","); most = 40000
W, R = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"), Path("/data/minjun_dev/toy-NEO/runs_mdlarc")
folder = R / {"neo_once_rearc": "neo-once-rearc-rearc-d384-e330"}.get(run, f"{run.replace('_', '-')}-d384-e330") / "pretrain"
path = lambda e: folder / ("tiny.pt" if e == "330" else "tiny.rolling.pt" if e == "rolling" else f"tiny.epoch{int(e):03d}.pt")
common, model, saved = mdl_model.load(W / run / "src", path(epochs[0])); longest = model.config.max_seq_len
got = {}
def per_question(logits, targets, valid, sequence_ids=None, num_sequences=None):
    s, l, t = sequence_ids[valid], logits[valid].float(), targets[valid]; p = l.argmax(-1); wrong = p != t; z = lambda d=torch.float32: torch.zeros(num_sequences, device=l.device, dtype=d)
    got["wrong"] = z().index_add(0, s, wrong.float()).cpu().numpy(); got["tokens"] = z().index_add(0, s, torch.ones_like(s, dtype=torch.float32)).cpu().numpy()
    got["nll"] = z().index_add(0, s, F.cross_entropy(l, t, reduction="none")).cpu().numpy()
    first = torch.full((num_sequences,), len(s), device=l.device).scatter_reduce(0, s[wrong], wrong.nonzero().flatten(), "amin"); has = first < len(s); f = first.clamp(max=len(s) - 1)
    a, b = t[f] >= common.START_TOKEN_ID, p[f] >= common.START_TOKEN_ID                    # is the true token a mark (line end, grid end), is the written one
    got["kind"] = torch.where(~has, 0, torch.where(~a & ~b, 1, torch.where(a, 2, 3))).cpu().numpy()       # 0 right, 1 first error is a colour, 2 a mark was due (goes on too long, or the wrong mark), 3 a colour was due (stops too soon)
    return torch.zeros(6, device=l.device, dtype=torch.long)
model._compute_training_metric_counts = per_question
programmer, kept = model._programmer_codes, []
def write(*a, **k): out = programmer(*a, **k); kept.append(out[1].get("code_chosen") if isinstance(out, tuple) else None); return out
model._programmer_codes = write
Q = pickle.load(open(C / "lists.pkl", "rb"))
asked = [mdl_model.sequence(common, q["pairs"], {"input": q["x"], "output": q["y"]}, longest, q["view"], None if q["colours"] is None else torch.tensor(q["colours"]), key=n, had=len(q["pairs"])) for n, q in enumerate(Q)]
print(run, "questions", len(asked), "that lost pairs to the length limit", dict(collections.Counter(Q[z["key"]]["key"][0] for z in asked if z["pairs"] < z["had"])), flush=True)
for e in epochs:
    t0 = time.time()
    if e != epochs[0]: saved = torch.load(path(e), map_location="cpu", weights_only=False); model.load_state_dict(saved["model_state"])
    n = len(asked); out = {k: np.zeros(n, np.float32) for k in ("wrong", "tokens", "nll")}; out["kind"] = np.zeros(n, np.int8); most_pairs = max(z["pairs"] for z in asked); codes = np.full((n, most_pairs, 6), -1, np.int16)
    for batch in mdl_model.batches(asked, most):
        kept.clear(); mdl_model.forward(model, batch, compute_training_metrics=True); at = [z["key"] for z in batch]
        for k in out: out[k][at] = got[k]
        if kept[0] is not None:
            c, s = kept[0].cpu().numpy(), 0
            for z in batch: codes[z["key"], :z["pairs"]] = c[s:s + z["pairs"]]; s += z["pairs"]
            assert s == len(c)
    right = out["wrong"] == 0; by = collections.defaultdict(list)
    for q, r in zip(Q, right): by[q["key"][0]].append(r)
    np.savez_compressed(C / f"out/{run}-e{saved['epoch']}.npz", codes=codes, **out)
    print(f"{run} epoch {saved['epoch']}", " ".join(f"{k} {100 * np.mean(v):.2f}" for k, v in by.items()), f"| {time.time() - t0:.0f} s, {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GiB, {time.strftime('%H:%M:%S', time.gmtime(time.time() + 9 * 3600))} KST", flush=True)
