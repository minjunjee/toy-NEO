"""run.sh <run> follow.py <epochs>   Follows a training at its checkpoints (GPU 0, about 2.8 GiB). The fixed questions of cause/lists.pkl WITHOUT the set "test", so no evaluation answer is read out:
loo    a demonstration of an evaluation task asked from the task's other demonstrations (4 views)      few   a pair of the 507 tasks with few pairs
new    a new grid of a task that has made pairs                                                      unseen  a task never trained
Right = every token of the answer is the most likely one. Writes out/<run>-e<epoch>.npz (right, nll, tokens; -1 where not asked), skips what is written already."""
import pickle, sys, time
from pathlib import Path
import numpy as np
N = Path(__file__).resolve().parent; sys.path[:0] = ["/home/minjun_dev/toy-NEO/scripts/arc"]
import mdl_model, torch, torch.nn.functional as F
torch.cuda.set_per_process_memory_fraction(0.07); run, epochs = sys.argv[1], sys.argv[2].split(","); SETS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["loo", "few", "new", "unseen"]; assert "test" not in SETS
W, R = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"), Path("/data/minjun_dev/toy-NEO/runs_mdlarc"); folder = R / f"{run.replace('_', '-')}-d384-e330/pretrain"
path = lambda e: folder / ("tiny.pt" if e == "330" else f"tiny.epoch{int(e):03d}.pt")
Q = pickle.load(open(N.parent / "cause/lists.pkl", "rb")); keep = [n for n, q in enumerate(Q) if q["key"][0] in SETS]; model = None
for e in epochs:
    if not path(e).exists() or (N / f"out/{run}-e{e}.npz").exists(): print(run, e, "no checkpoint, or measured already"); continue
    t0 = time.time()
    if model is None:
        common, model, saved = mdl_model.load(W / run / "src", path(e))
        asked = [mdl_model.sequence(common, Q[n]["pairs"], {"input": Q[n]["x"], "output": Q[n]["y"]}, model.config.max_seq_len, Q[n]["view"], None if Q[n]["colours"] is None else torch.tensor(Q[n]["colours"]), key=n) for n in keep]
        got = {}
        def per(logits, targets, valid, sequence_ids=None, num_sequences=None):
            s, l, t = sequence_ids[valid], logits[valid].float(), targets[valid]; z = lambda v: torch.zeros(num_sequences, device=s.device).index_add(0, s, v).cpu().numpy()
            got.update(wrong=z((l.argmax(-1) != t).float()), nll=z(F.cross_entropy(l, t, reduction="none")), tokens=z(torch.ones_like(s, dtype=torch.float32))); return torch.zeros(6, device=s.device, dtype=torch.long)
        model._compute_training_metric_counts = per
    else: saved = torch.load(path(e), map_location="cpu", weights_only=False); model.load_state_dict(saved["model_state"])
    assert saved["epoch"] == int(e); out = {k: np.full(len(Q), -1, np.float32) for k in ("wrong", "nll", "tokens")}
    for b in mdl_model.batches(asked, 36000):
        mdl_model.forward(model, b, compute_training_metrics=True); at = [z["key"] for z in b]
        for k in out: out[k][at] = got[k]
    np.savez_compressed(N / f"out/{run}-e{e}.npz", **out); line = []
    for s in SETS:
        at = [n for n in keep if Q[n]["key"][0] == s]; t = np.array([Q[n]["key"][1] for n in at]); u, i = np.unique(t, return_inverse=True); line.append(f"{s} {100 * (np.bincount(i, out['wrong'][at] == 0) / np.bincount(i)).mean():.2f}")
    print(f"{run} epoch {e}, right %, every task the same weight:", "  ".join(line), f"| {time.time() - t0:.0f} s, {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GiB, {time.strftime('%H:%M', time.gmtime(time.time() + 9 * 3600))} KST", flush=True)
