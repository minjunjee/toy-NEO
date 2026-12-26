"""Every run of the small world with what differs from the defaults of train.py and its last marks.   python -B trials.py > TRIALS.txt"""
import glob, json, os, re, measure
src = open(f"{measure.HERE}/train.py").read(); dflt = dict(re.findall(r'a\("--(\w+)", type=\w+, default=([^,)]+)', src)); dflt["arm"] = "marks"
for tag, d in (("FIRST WORLD (274 trained pairs, about 15 partners a part)", "v1/out"), ("SECOND WORLD (101 trained pairs, 3 to 9 partners a part)", "out")):
    print(tag)
    for f in sorted(glob.glob(f"{measure.HERE}/{d}/*.json"), key=os.path.getmtime):
        r = json.load(open(f))
        if "history" not in r: continue
        h = r["history"][-1]; o = " ".join(f"{k}={v}" for k, v in r["args"].items() if k not in ("name", "rounds", "mem", "dev", "seed", "lr") and str(dflt.get(k, "")).strip('"') not in (str(v), str(float(v)) if isinstance(v, (int, float)) else ""))
        try: m = measure.line(h)
        except Exception as e: m = str(h.get("rules"))
        print(f"{os.path.basename(f)[:-5]} (seed {r['args']['seed']}, at {h.get('step')} of {r['args']['steps']}, {h.get('seconds', 0):.0f} s, {r['args'].get('dev', '?')}): {o}\n    {m}")
