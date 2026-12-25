"""A small copy of the base run's file: 90 tasks without an open question and 30 with one (the file holds no answer of those)."""
import json
d = json.load(open("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_s42/assets/challenges.json"))
size = lambda t: max(len(p["input"]) * len(p["input"][0]) + len(p.get("output") or p["input"]) * len((p.get("output") or p["input"])[0]) for p in t["train"] + t.get("test", []))
open_ = [k for k in sorted(d) if any(p.get("output") is None for p in d[k].get("test", []))]; known = [k for k in sorted(d) if k not in set(open_)]
print(len(d), "tasks,", len(known), "without an open question,", len(open_), "with one")
pick = [k for k in known if size(d[k]) <= 150][:90] + [k for k in open_ if size(d[k]) <= 120][:30]
json.dump({k: d[k] for k in pick}, open("e2e/assets/challenges.json", "w")); json.dump({}, open("e2e/assets/solutions.json", "w"))
print(len(pick), "kept,", sum(len(d[k]["train"]) for k in pick), "demonstration pairs")
