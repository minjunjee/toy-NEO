import json, sys, collections
sys.dont_write_bytecode=True
D=json.load(open("../made/count.json"))["single"]; P=json.load(open("../made/arms.json"))["parts"]
d=json.load(open(f"out/lists2_{sys.argv[1]}.json")); T=d["tasks"]; CS=d["CS"]; old=lambda h:h[0]=="old"
one_old={t["name"] for t in T if any(old(h) for h in t["one"])}; one_new={t["name"] for t in T if any(not old(h) for h in t["one"])}
two_old={t["name"] for t in T if any(old(a) and old(b) for a,b in t["two"])}; two_any={t["name"] for t in T if t["two"]}
print("tasks",len(T),"ran out of time",sum(t["late"] for t in T),"not all pairs of steps tried",sorted(t["name"] for t in T if t.get("pool",0)>40000 and not t["one"]))
print("ONE step: old operations",len(one_old),"| choice+act of A",len(one_new),"| not already an old operation",len(one_new-one_old),sorted(one_new-one_old))
print("TWO steps, both old operations",len(two_old-one_old),sorted(two_old-one_old))
w=(one_old|one_new|two_any); base=one_old|two_old
print("written in one or two steps with everything",len(w),"| with the old operations alone",len(base),"| what the shared halves add",len(w-base),sorted(w-base))
print(" of these only in two steps",sorted(w-base-one_new))
for t in T:
    if t["name"] in w-base-one_new:
        s=min(t["two"],key=lambda g:sum(not old(h) for h in g)); f=lambda h:"old op" if old(h) else f"choice {CS[h[1]][0]} + {h[2:]}"; print("   ",t["name"],[f(h) for h in s])
g=lambda c:"cells of a colour" if CS[c][0]=="cells of" else P["choice"][CS[c][0]]["text"].replace("\n"," ; ")
for t in T:
    if t["name"] in one_new-one_old: h=next(h for h in t["one"] if not old(h)); print("   one:",t["name"],g(h[1])[:110],"||",h[2:])
