import json, os, resource, collections, sys; sys.dont_write_bytecode = True
H=os.path.dirname(os.path.abspath(__file__)); E="/data/minjun_dev/toy-NEO/arc/external"; RUN="neo_on_arc_base_spliced_off_bank_all6_s42"
os.environ.update(json.load(open(f"{E}/mdl_work/{RUN}/specs/neo/{RUN}.environment.json")), CUDA_VISIBLE_DEVICES="", MDLARC_NEO_TWO_GRIDS="24", MDLARC_NEO_PARTS="list", MDLARC_NEO_PARTS_SHARE="0.14"); sys.path[:0]=[H+"/tree/src"]
import numpy as np, parts_practice as pp
s=pp.steps(); print("memory of one process with the table GiB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,1)); T=json.load(open(H+"/made/parts_test.json")); P=T["parts"]
N=8*171*330; print("questions a form over the run", N, "a class of choices", N//len(s.choices), "a class of acts", N//len(s.acts), "a class of acts again in between")
new_c,new_b=set(T["new_choices"]),set(T["new_acts"]); g={q["class"] for q in P["choice"] if q["ground"]}
pc=[q for i,q in enumerate(P["choice"]) if q["class"] not in new_c and s.t["choice_asked"][i]]; pb=[q for i,q in enumerate(P["act"]) if s.joined[:,i].any()]
tasks=lambda v: {t for q in v if len(q["tasks"])>1 for t in q["tasks"]}
print("ARC tasks that share a choice with another: through a practised one", len(tasks([q for q in pc if q["class"] not in g])), "through a kept-out one", len(tasks([q for q in P["choice"] if q["class"] in new_c])), "| an act: practised", len(tasks(pb)), "kept out", len(tasks([q for q in P["act"] if q["class"] in new_b])))
show=lambda q: " ; ".join(l.strip() for l in q["text"].strip().split("\n"))[:170]
print("new choices"); [print("  ", len(q["tasks"]), q["lines"], show(q)) for q in P["choice"] if q["class"] in new_c]; print("new acts"); [print("  ", len(q["tasks"]), q["lines"], show(q)) for q in P["act"] if q["class"] in new_b]
print("acts practised that only paint marked cells", sum(q["paints"] for q in pb), "of", len(pb)); d={int(k):v for k,v in T["partners"].items()}
print("joinings practised by partners", {k: sum(int(s.joined[:,i].sum()) for i,q in enumerate(P["act"]) if d.get(q["class"])==k) for k in (2,8,0)}, "painting acts by partners", {k: sum(q["paints"] for q in pb if d.get(q["class"])==k) for k in (2,8,0)})
print("same as known", len(T["same_as_known"]), collections.Counter(("task" if v[0] else "")+("bank" if v[1] else "") for v in T["same_as_known"].values()))
# distinct entries a dose
c=collections.defaultdict(list); [c[d[int(s.cb[b])]].append(len(v)) for b,v in s.after.items()]; print("different (picture, marking) an act, middle, by partners", {k:int(np.median(v)) for k,v in c.items()})
