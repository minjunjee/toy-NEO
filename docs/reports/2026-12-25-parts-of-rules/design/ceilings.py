"""How many of the 400 ARC training tasks have a natural cut whose two halves are both in my list (matrix.py), and how many of those halves occur in another training task as well. Counted from the hand-written programs."""
import pickle, collections, json, re
from cuts_read import D
import joined_tasks as j, matrix as m
j.start(D,j.RE_ARC,None); M=j.MAKER; L=M.language
K=pickle.load(open(D/"matrix.pkl","rb")); F={f["front"]:f for f in K["fronts"]}; B={b["back"]:b for b in K["backs"]}
fc={f["front class"] for f in K["fronts"]}; bc={b["back class"] for b in K["backs"]}
c0=M.cuts[0]; print(c0); print("cuts",len(M.cuts),"split",collections.Counter(M.split.values()))
KINDS=("cells","object","objects","grid")
nat=[c for c in M.cuts if c["kind"] in KINDS]
pf=collections.defaultdict(set); pb=collections.defaultdict(set)
for c in nat: pf[c["front class"]].add(c["task"]); pb[c["back class"]].add(c["task"])
both=[c for c in nat if c["front class"] in fc and c["back class"] in bc]
T=lambda q: len({c["task"] for c in q})
print("tasks with a cut of a kind that can be written",T(nat),"| both halves in my list",T(both),"| .. front met in another program",T([c for c in both if len(pf[c["front class"]])>1]),"| .. back met in another program",T([c for c in both if len(pb[c["back class"]])>1]),"| both",T([c for c in both if len(pf[c["front class"]])>1 and len(pb[c["back class"]])>1]))
print("only a choice (not a whole picture):",T([c for c in both if c["kind"]!="grid"]),"front shared",T([c for c in both if c["kind"]!="grid" and len(pf[c["front class"]])>1]))
anyf=[c for c in nat if len(pf[c["front class"]])>1]; anyb=[c for c in nat if len(pb[c["back class"]])>1]
print("any cut at all: front shared with another program",T(anyf),"| back shared",T(anyb), "| same cut both",T([c for c in nat if len(pf[c["front class"]])>1 and len(pb[c["back class"]])>1]))
good={(r[0],r[1]) for r in K["results"] if r[2]}
print("programs of the parts in my list:", len({t for f in F for t in K["programs"]["front"][f]}), len({t for b in B for t in K["programs"]["back"].get(b,[])}))
# same act, another fixed colour
col=re.compile(r"\b(ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|ZERO)\b"); g=collections.defaultdict(list)
for b in K["backs"]: g[(b["kind"],col.sub("#",L.text(b["task"],"RETURN",(b["value"],))))].append(b["back"])
print("backs with a fixed colour or number",sum(1 for b in K["backs"] if col.search(L.text(b["task"],"RETURN",(b["value"],)))),"of",len(B)); 
for k,v in sorted(g.items(),key=lambda x:-len(x[1]))[:6]: print(len(v),k[0],k[1].replace("\n"," | ")[:160],[ [col.findall(L.text(B[b]["task"],"RETURN",(B[b]["value"],))),B[b]["task"]] for b in v])
print("backs in a group of the same act with another number",sum(len(v) for v in g.values() if len(v)>1),"groups",sum(len(v)>1 for v in g.values()))
