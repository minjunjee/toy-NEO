"""Table of the fair ARC-16 continual runs (runs/arc16_fair_m<memory>_<name>_s<seed>/phases.jsonl): final test mean, test mean with
the observed mask, gate retries and rejected phases, by recipe, memory size and seed."""
import glob, json, re, sys
from collections import defaultdict

NAMES = ["joint", "ours", "oursnokeep", "derppkeep", "derpp", "oursaug", "finetune"]
rows = defaultdict(dict)
for path in sorted(glob.glob("runs/arc16_fair_m*_s*/phases.jsonl")):
    m = re.search(r"arc16_fair_m(\d+)_(\w+)_s(\d+)/", path)
    mem, name, seed = int(m.group(1)), m.group(2), int(m.group(3))
    last = None
    for line in open(path):
        try:
            last = json.loads(line)
        except Exception:
            pass
    if last is None:
        continue
    if last.get("final") or last.get("phase") == "joint":
        rows[(mem, name)][seed] = (last["test mean"], last.get("test mean with the observed mask"), last.get("gate retries used"), last.get("phases rejected"), last.get("test by phase"))
    else:
        rows[(mem, name)][seed] = ("phase %s: %.3f" % (last.get("phase"), last.get("test seen mean", float("nan"))),)
for mem in (100, 30):
    print(f"memory {mem}")
    for name in NAMES:
        r = rows.get((mem, name), {})
        if not r:
            continue
        done = {s: v for s, v in r.items() if len(v) > 1}
        cells = [("%.1f" % (100 * r[s][0]) if s in done else str(r[s][0])) if s in r else "-" for s in range(4)]
        mean = "%.1f" % (100 * sum(v[0] for v in done.values()) / len(done)) if done else "-"
        obs = [("%.1f" % (100 * done[s][1]) if s in done and done[s][1] is not None else "-") for s in range(4)]
        gate = [("%s/%s" % (done[s][2], done[s][3]) if s in done and done[s][2] is not None else "-") for s in range(4)]
        print(f"  {name:11s} test {cells} mean {mean} | observed mask {obs} | retries/rejected {gate}")
