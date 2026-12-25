import json, collections, re, statistics as st
import joined_tasks as j
P=json.load(open("given/parts.json")); L=j.Language((j.RE_ARC/"dsl.py").read_text(),(j.RE_ARC/"verifiers.py").read_text()); C=P["cuts"]
import sys
for side in j.SIDES:
    lib=[C[i] for i in P["library"][side]]; by=collections.defaultdict(set)
    for c in lib: by[c[side]].add(c["task"])
    print(side,"parts",len(by),"in 2+ programs",sum(len(v)>1 for v in by.values()),"in 3+",sum(len(v)>2 for v in by.values()),"classes",len({c[side+" class"] for c in lib}),"lines median",st.median(c[side+" steps"] for c in lib))
turn=re.compile(r"\b(dmirror|cmirror|hmirror|vmirror|rot90|rot180|rot270)\b")
lib={(C[i]["task"],C[i]["value"]):C[i] for i in P["library"]["front"]}; seen={}
for (t,v),c in lib.items(): seen.setdefault(c["front"],(c["kind"],L.text(t,v)))
sel=[k for k,(kind,tx) in seen.items() if kind!="grid"]; bad=[k for k in sel if turn.search(seen[k][1])]
print("fronts that are no grid",len(sel),"computed on a turned grid",len(bad))
const=lambda t: set(re.findall(r"\b(ZERO|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN)\b",t))
b={}
for i in P["library"]["back"]: b.setdefault(C[i]["back"],(C[i]["kind"],L.text(C[i]["task"],"RETURN",(C[i]["value"],))))
print("backs with a fixed colour or number:",sum(bool(const(t)) for _,t in b.values()),"/",len(b)," fronts:",sum(bool(const(t)) for _,t in seen.values()),"/",len(seen))
print("fronts that are no function of the content (size only: asindices, shape, height..):",sum(not re.search(r"objects|partition|ofcolor|color|mirror|half|frontiers|index|split|crop|subgrid|palette",t) for _,t in seen.values()))
# in the stream
fam=j.families_of(sorted(j.Path("given/stream").glob("*[0-9].npz"))); N=[n for q,_ in fam for n in q]; A=[n for n in N if n["role"]=="asked"]
kind=lambda n:n["kind"]
print("tasks",len(N),"drawn",sum(n["back"][0]=="drawn" for n in N),"asked by kind",collections.Counter(map(kind,A)))
print("asked, front on a turned grid and no grid handed on:",sum(n["parts"][0] in bad for n in A),"/",len(A))
print("asked, inputs from the front's program",sum(n["inputs of"]==n["front"][0] for n in A))
same=0
for q,_ in fam:
    src=[n["inputs of"] for n in q]; same+=src[0] in src[1:]
print("families where a source has inputs of the same program as the asked task",same,"/",len(fam))
f1=sum(any(q[i]["inputs of"]==q[0]["inputs of"] for i in (1,2)) for q,_ in fam); f2=sum(any(q[i]["inputs of"]==q[0]["inputs of"] for i in (3,4)) for q,_ in fam); print("  among the front sources",f1,"back sources",f2)
pr=collections.Counter(tuple(n["parts"]) for n in N); parts=collections.defaultdict(set)
for n in N:
    if n["back"][0]!="drawn": parts[n["parts"][0]].add(n["parts"][1]); parts[n["parts"][1]].add(n["parts"][0])
print("different rules in 3000 tasks",len(pr),"parts met",len(parts),"median partners met so far",st.median(len(v) for v in parts.values()))
cells=[(len(x)*len(x[0]),len(y)*len(y[0])) for _,ts in fam for t in ts for x,y in t]; print("mean cells input, output",[round(st.mean(c[i] for c in cells)) for i in (0,1)])
