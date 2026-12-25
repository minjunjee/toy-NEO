"""Never-trained tasks answered right, paired by task (2,721), run less run."""
import numpy as np
from pathlib import Path
N = Path(__file__).resolve().parent; g = lambda r, e: np.load(N / f"out/unseen-neo_on_arc_{r}-e{e}.npz")["right"].astype(float); rng = np.random.default_rng(0)
for a, b, e in (("base_spliced_off_bank_all6_s42", "base_spliced_off_all6_s42", 330), ("base_spliced_off_bank_all6_s42", "base_all6_s42", 330), ("base_spliced_off_bank_all6_s43", "base_all6_s43", 330), ("rearc_bank_all6_s42", "rearc_all6_s42", 150), ("rearc_bank_all6_s42", "rearc_all6_s43", 150)):
    d = g(a, e) - g(b, e); m = d[rng.integers(0, len(d), (4000, len(d)))].mean(1); print(f"epoch {e} {a} {100 * g(a, e).mean():.1f} less {b} {100 * g(b, e).mean():.1f}: {100 * d.mean():.1f} [{100 * np.percentile(m, 2.5):.1f}, {100 * np.percentile(m, 97.5):.1f}]")
