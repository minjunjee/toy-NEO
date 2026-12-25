"""From the logs of operations.py: when a task's own program carries an operation out on unrelated grids, is that operation the whole rule of that task? At most four suppliers a kind are in the logs. No network."""
import ast, collections, pickle, re, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
H = Path(__file__).resolve().parent; whole = {str(k): v for k, v in pickle.load(open(H / "data/ops.pkl", "rb"))["whole"].items()}
for f in sorted((H / "out").glob("operations-*.log")):
    own, odd = set(), []
    for l in f.read_text().splitlines():
        if "supplied by [" not in l: continue
        k = l.split(" | ")[0].strip()
        for t in ast.literal_eval(re.findall(r"supplied by (\[.*?\])", l)[0]): own.add(t) if t in whole.get(k, ()) else odd.append((k, t))
    print(f.name[11:-4], "| tasks that supply an operation that is their whole rule:", len(own), sorted(own), "| others:", odd)
