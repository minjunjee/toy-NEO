"""beside.py <label> [<label> ...]     the logs of full_size.sh beside MANY's: the ordinary loss at every log line and epoch, the further questions, and the figures of the steps from out/updates_<label>.jsonl"""
import json, re, statistics as st, sys
from pathlib import Path
O = Path(__file__).resolve().parent / "out"; MANY = Path("/data/minjun_dev/toy-NEO/runs_mdlarc/neo_on_arc_base_spliced_off_bank_all6_many_s42.log")
def read(f):
    t = f.read_text(errors="replace"); r = {}
    for e, s, l in re.findall(r"^epoch=(\d+) (?:step=(\d+) )?lr=\S+ loss=([\d.]+)", t, re.M): r[int(e), int(s) if s else "all"] = float(l)
    for e, a in re.findall(r"^epoch=(\d+) lr=.*exact_output_accuracy=([\d.]+)", t, re.M): r[int(e), "right"] = float(a)
    for e, a, l in re.findall(r"^more epoch=(\d+) .*?right=([\d.]+)%.*? loss=([\d.]+)", t, re.M): r[int(e), "more"], r[int(e), "more_right"] = float(l), float(a)
    return r
runs = {n: read(O / f"full_{n}.log") for n in sys.argv[1:]}; m = read(MANY); keys = sorted({k for r in runs.values() for k in r if k[0] > 200}, key=lambda k: (k[0], isinstance(k[1], str), str(k[1]).zfill(4)))
print("epoch, step | MANY | " + " | ".join(runs))
for k in keys: print(f"{k[0]} {k[1]:>10} | {m[k]:.4f} | " + " | ".join("-" if k not in r else f"{r[k]:.2f}" if "right" in str(k[1]) else f"{100 * (r[k] / m[k] - 1):+.1f}%" for r in runs.values()))
for n in runs:
    f = O / f"updates_{n}.jsonl"; q = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []; print(f"\n{n}: {len(q)} updates measured")
    for i in range(0, len(q), 20):
        s = q[i:i + 20]; md = lambda k: st.median(x[k] for x in s if x[k] is not None); P = lambda j: sum(x["parts"][j] for x in s); print(f"  {i + 1:4d}-{i + len(s):<4d} length {md('length'):.3f} (most {max(x['length'] for x in s):.2f}) after the cut {md('after_cut'):.3f} | the questions {md('lists_s'):.2f} s of {md('whole_s'):.2f} s an update | peak {max(x['peak_lists'] for x in s)} GiB, the rest {max(x['peak_rest'] for x in s)}, reserved {max(x['reserved'] for x in s)} | "
              f"over the guess {P(0) / len(s):.3f}, own marks {P(1) / len(s):.3f}, foretell {P(2) / len(s):.3f} | right over the guess {100 * P(8) / P(9):.1f}%, marks {100 * P(5) / P(9):.1f}%")
