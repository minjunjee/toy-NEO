"""run.sh <run> codes_unseen.py <epochs>   The programs that a run writes for the 2,721 never-trained tasks (set "unseen" of cause/lists.pkl), and whether it answers them. Writes out/unseen-<run>-e<epoch>.npz"""
import pickle, sys, time
from pathlib import Path
import numpy as np
N = Path(__file__).resolve().parent; sys.path[:0] = ["/home/minjun_dev/toy-NEO/scripts/arc"]
import mdl_model, torch
torch.cuda.set_per_process_memory_fraction(0.07); run, epochs = sys.argv[1], sys.argv[2].split(",")
W, R = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"), Path("/data/minjun_dev/toy-NEO/runs_mdlarc"); folder = R / f"{run.replace('_', '-')}-d384-e330/pretrain"
path = lambda e: folder / ("tiny.pt" if e == "330" else f"tiny.epoch{int(e):03d}.pt")
Q = [q for q in pickle.load(open(N.parent / "cause/lists.pkl", "rb")) if q["key"][0] == "unseen"]; model = None
for e in epochs:
    if not path(e).exists() or (N / f"out/unseen-{run}-e{e}.npz").exists(): print(run, e, "no checkpoint, or done already"); continue
    t0 = time.time()
    if model is None:
        common, model, saved = mdl_model.load(W / run / "src", path(e)); got, kept = [None], []
        asked = [mdl_model.sequence(common, q["pairs"], {"input": q["x"], "output": q["y"]}, model.config.max_seq_len, q["view"], None if q["colours"] is None else torch.tensor(q["colours"]), key=n) for n, q in enumerate(Q)]
        def per(logits, targets, valid, sequence_ids=None, num_sequences=None):
            s = sequence_ids[valid]; got[0] = torch.zeros(num_sequences, device=s.device).index_add(0, s, (logits[valid].argmax(-1) != targets[valid]).float()).cpu().numpy() == 0; return torch.zeros(6, device=s.device, dtype=torch.long)
        model._compute_training_metric_counts = per; programmer = model._programmer_codes
        def write(*a, **k): out = programmer(*a, **k); kept.append(out[1].get("code_chosen")); return out
        model._programmer_codes = write
    else: saved = torch.load(path(e), map_location="cpu", weights_only=False); model.load_state_dict(saved["model_state"])
    assert saved["epoch"] == int(e); right = np.zeros(len(Q), bool); codes = np.full((len(Q), 4, 6), -1, np.int16)
    for b in mdl_model.batches(asked, 36000):
        kept.clear(); mdl_model.forward(model, b, compute_training_metrics=True); right[[z["key"] for z in b]] = got[0]; c, s = kept[0].cpu().numpy(), 0
        for z in b: codes[z["key"], :z["pairs"]] = c[s:s + z["pairs"]]; s += z["pairs"]
        assert s == len(c)
    np.savez_compressed(N / f"out/unseen-{run}-e{e}.npz", right=right, codes=codes); print(f"{run} epoch {e} never-trained tasks answered {100 * right.mean():.2f}%  {time.time() - t0:.0f} s, {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GiB", flush=True)
