"""Small files for the sandbox: 40 small training tasks with 1000 generated pairs each (the first 30 kept), and 8 more of the training tasks that play the part of open questions: their test answers are taken out of the tasks and stand in solutions.json. No evaluation task."""
import json, sys
A, B = "/data/minjun_dev/toy-NEO/arc/external/mdl_work/repro_rearc/assets/", sys.argv[1] + "/external/mdl_work/repro_rearc/assets/"
raw = "/data/minjun_dev/toy-NEO/data/external/ARC-AGI/data/training/%s.json"
rearc = json.load(open(A + "rearc_challenges.json")); every = json.load(open(A + "challenges.json"))
size = lambda ps: max(len(p[k]) * len(p[k][0]) for p in ps for k in ("input", "output"))
small = sorted((t for t in rearc if size(json.load(open(raw % t))["train"] + json.load(open(raw % t))["test"]) <= 100), key=lambda t: size(rearc[t]["train"][:40]))
print(len(small), "small training tasks"); learnt, asked = small[8:48], small[:8]
print("form of a task in challenges.json:", {k: list(v[0]) for k, v in every[next(k for k in every if any(p.get('output') is None for p in every[k].get('test', [])))].items()})
json.dump({t: {"train": [p for p in rearc[t]["train"] if size([p]) <= 150][:40]} for t in learnt}, open(B + "rearc_challenges.json", "w"))
tasks, answers = {}, {}
for t in asked: d = json.load(open(raw % t)); tasks[t] = {"train": d["train"], "test": [{"input": p["input"]} for p in d["test"]]}; answers[t] = [p["output"] for p in d["test"]]
for t in learnt[:20]: d = json.load(open(raw % t)); tasks[t + "x"] = {"train": d["train"] + d["test"]}
json.dump(tasks, open(B + "challenges.json", "w")); json.dump(answers, open(B + "solutions.json", "w")); print(len(tasks), "tasks,", len(answers), "asked")
