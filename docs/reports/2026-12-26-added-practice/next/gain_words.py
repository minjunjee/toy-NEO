"""Which never-trained tasks does practice win? Right answers by concept word, practised run less control, base setting (seed 42 against the same run without the short questions; seed 43 against all six) and best setting at epoch 150. Words fixed before looking: CLOSE names what is practised (turns, flips, exchange, enlarging, cropping, filling, repeating)."""
import io, contextlib, re
import numpy as np
from pathlib import Path
N = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()): exec((N / "concepts.py").read_text().split("for run in (")[0].replace("Path(__file__)", f"Path('{N}/concepts.py')"))
CLOSE = re.compile(r"rotat|reflect|mirror|flip|swap|scal|enlarg|expan|crop|extract|fill|repeat|repetition|til(e|ing)|symmetr|magnif|zoom"); near = np.array([any(CLOSE.search(w) for w in words[b]) for b in bid]); has = np.array([len(words[b]) > 0 for b in bid])
print(f"tasks whose words are close to a practised operation {near.sum()}, other tasks with words {(has & ~near).sum()}, without words {(~has).sum()}")
g = lambda r, e: np.load(N / f"out/unseen-neo_on_arc_{r}-e{e}.npz")["right"].astype(float)
order = [Q[n]["key"][1] for n in range(len(Q)) if Q[n]["key"][0] == "unseen"]; pos = {t: i for i, t in enumerate(order)}; at2 = np.array([pos[t] for t in T])
for a, b, e in (("base_spliced_off_bank_all6_s42", "base_spliced_off_all6_s42", 330), ("base_spliced_off_bank_all6_s43", "base_all6_s43", 330), ("rearc_bank_all6_s42", "rearc_all6_s42", 150)):
    x, y = g(a, e)[at2], g(b, e)[at2]; line = []
    for name, m in (("close", near), ("other", has & ~near)):
        d = (x - y)[m]; s = d[rng.integers(0, len(d), (4000, len(d)))].mean(1); line.append(f"{name} {100 * x[m].mean():.1f} less {100 * y[m].mean():.1f} = {100 * d.mean():+.1f} [{100 * np.percentile(s, 2.5):.1f}, {100 * np.percentile(s, 97.5):.1f}]")
    print(a, "epoch", e, " | ".join(line))
