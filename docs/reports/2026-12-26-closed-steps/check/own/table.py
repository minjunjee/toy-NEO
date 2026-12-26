"""All my marks in one table.   python -B table.py <run> ...   (marks/<run>.json, _squares.npz, _state.json, _search.json)"""
import json, os, sys, numpy as np
print("run | trained private never-read never-searched | which: as theirs / wrong part (n), one place, real choices only (n) | do: the same | word codes >=90% (read by half) | same first code: one rule, same which, nothing in common | right answers with nothing marked")
for t in sys.argv[1:]:
    d = json.load(open(f"marks/{t}.json")); r, m = d["rules"], d["moved"]; z = np.load(f"marks/{t}_squares.npz"); every = 0 if "changed" not in t and not t.endswith(("s11", "s12")) else -1
    real = (z["rule"][:, 0] != every) & (z["rule"][:, 1] != every); o = []
    for p in ("which", "do"):
        k = z[f"{p}_k0"] & real; o.append(f"{m[p]['as_theirs']} / {m[p]['wrong_as_theirs']} ({m[p]['n']}), one place {max(m[p]['one_place'])}, real {100 * z[f'{p}_right'][k, 0].mean():.1f} ({k.sum()}), all squares {m[p]['unconditional']}")
    f = f"marks/{t}_state.json"; s = json.load(open(f)) if os.path.exists(f) else None; f = f"marks/{t}_search.json"; q = json.load(open(f)) if os.path.exists(f) else None
    e = "" if s is None else f"{s['words with a code of 90 % on other grids']} ({s['words with 90 % and read by half of their tasks']}) | {s['same_code']['one rule'][0]}, {s['same_code']['same which, other kind of doing'][0]}, {s['same_code']['nothing in common'][0]}; second code {s['same_code']['one rule'][1]}, same doing {s['same_code']['same doing, other which'][1]} | {s['marks']['share_among_right']['none']}, exact {s['marks']['share_among_right']['chosen']}"
    print(f"{t} | {r['trained']} {r['private']} {r['never']} {q['found'] if q else '-'} | {o[0]} | {o[1]} | {e} | never built {m['which_never']['as_theirs']}, {m['do_never']['as_theirs']}")
