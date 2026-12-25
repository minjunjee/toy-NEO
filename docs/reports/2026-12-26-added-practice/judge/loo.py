"""run.sh <run> loo.py <epochs>   Judge's own measurement: the 5,452 leave-one-out questions (1,363 demonstrations of the 400 evaluation tasks, 4 views, as in cause/lists.pkl) on checkpoints of one run.
Right = every token of the answer is the most likely one. Writes out/loo-<run>-e<epoch>.npy (right or not, in the order of the list)."""
import pickle, sys, time
from pathlib import Path
import numpy as np
J = Path(__file__).resolve().parent; sys.path[:0] = ["/home/minjun_dev/toy-NEO/scripts/arc"]
import mdl_model, torch
torch.cuda.set_per_process_memory_fraction(0.07); run, epochs = sys.argv[1], sys.argv[2].split(",")
W, R = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"), Path("/data/minjun_dev/toy-NEO/runs_mdlarc"); folder = R / f"{run.replace('_', '-')}-d384-e330/pretrain"
path = lambda e: folder / ("tiny.pt" if e == "330" else f"tiny.epoch{int(e):03d}.pt")
Q = [q for q in pickle.load(open(J.parent / "cause/lists.pkl", "rb")) if q["key"][0] == "loo"]; model = None
for e in epochs:
    if not path(e).exists(): print(run, e, "no checkpoint"); continue
    t0 = time.time()
    if model is None:
        common, model, saved = mdl_model.load(W / run / "src", path(e))
        asked = [mdl_model.sequence(common, q["pairs"], {"input": q["x"], "output": q["y"]}, model.config.max_seq_len, q["view"], None if q["colours"] is None else torch.tensor(q["colours"]), key=n) for n, q in enumerate(Q)]
        got = [None]
        def per(logits, targets, valid, sequence_ids=None, num_sequences=None):
            s = sequence_ids[valid]; got[0] = torch.zeros(num_sequences, device=s.device).index_add(0, s, (logits[valid].argmax(-1) != targets[valid]).float()).cpu().numpy() == 0; return torch.zeros(6, device=s.device, dtype=torch.long)
        model._compute_training_metric_counts = per
    else: saved = torch.load(path(e), map_location="cpu", weights_only=False); model.load_state_dict(saved["model_state"])
    assert saved["epoch"] == int(e); right = np.zeros(len(asked), bool)
    for b in mdl_model.batches(asked, 36000):
        mdl_model.forward(model, b, compute_training_metrics=True); right[[z["key"] for z in b]] = got[0]
    np.save(J / f"out/loo-{run}-e{e}.npy", right); t = np.array([q["key"][1] for q in Q]); u, i = np.unique(t, return_inverse=True)
    print(f"{run} epoch {e} LOO, every task the same weight {100 * (np.bincount(i, right) / np.bincount(i)).mean():.2f}  {time.time() - t0:.0f} s, {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GiB", flush=True)
