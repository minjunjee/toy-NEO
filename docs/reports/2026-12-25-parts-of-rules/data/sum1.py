import json, collections, statistics as st
from joined_tasks import KINDS
R=json.load(open("cuts_read.json")); P=json.load(open("given/parts.json")); lib={(P["cuts"][i]["task"],P["cuts"][i]["value"],s) for s in P["library"] for i in P["library"][s]}
pc=lambda a,b: f"{100*a/max(1,b):5.1f}% ({a}/{b})"
print("back names the input:", pc(sum(r["names_input"] for r in R),len(R)))
one=[r for r in R if (r["task"],r["value"],"back") in lib]; print("  library backs, cuts:", pc(sum(r["names_input"] for r in one),len(one)))
T=[r for r in R if r["n"]>=3]; print("run on >=3 grids", len(T), "| only the size of the input is read (blank grid of same size does as well)", pc(sum(r["size_only"] for r in T),len(T)))
print("input named and its content needed", pc(sum(r["names_input"] and not r["size_only"] for r in T),len(T)))
print(f"{'kind':8}{'cuts':>6} names  size-only | own symbol: written exact with_input | plain: written exact with_input alone")
for k in (*KINDS,"all"):
    q=[r for r in T if k in(r["kind"],"all")]; n=len(q)
    f=lambda key: f"{100*sum(bool(r.get(key)) for r in q)/n:6.1f}"
    print(f"{k:8}{n:6}",f("names_input"),f("size_only"),"|",f("written own"),f("exact own"),f("with_input own"),"|",f("written plain"),f("exact plain"),f("with_input plain"),f("alone plain"), "| bare", f("bare"), "pairs", f("pairs"))
q=[r for r in T if r["kind"] not in("number","colour")]; print("writable kinds:", len(q), {k: pc(sum(bool(r.get(k)) for r in q),len(q)) for k in ("exact own","with_input own","with_input plain","alone plain")})
# front/back both short, distinct tasks
for lim in (3,5,8,99):
    s=[r for r in T if r["f"]<=lim and r["b"]<=lim and r["f"]>=2 and r["b"]>=2]
    print("both sides 2..",lim,"lines: cuts",len(s),"tasks",len({r["task"] for r in s}),"| grid+input",len({r["task"] for r in s if r.get("with_input own")}),"| grid alone",len({r["task"] for r in s if r.get("alone plain")}))
M=json.load(open("made_run.json")); print("\nMADE", len(M), "again", sum(r["again"] for r in M), "back names input", pc(sum(r["names_input"] for r in M),len(M)))
for role in ("asked","all"):
    for k in (*KINDS,"all"):
        q=[r for r in M if role in(r["role"],"all") and k in(r["kind"],"all")]; n=len(q)
        if n: f=lambda key: f"{100*sum(bool(r.get(key)) for r in q)/n:6.1f}"; print(f"{role:6}{k:8}{n:5} written own",f("written own"),"with_input own",f("with_input own"),"| plain",f("with_input plain"),"black",f("with_input black"),"| alone plain",f("alone plain"),"alone black",f("alone black"), "any alone", f"{100*sum(bool(r.get('alone plain') or r.get('alone black')) for r in q)/n:6.1f}")
print("distinct pairings", len({(r["front"],r["back"]) for r in M}), "fronts", len({r["front"] for r in M}), "backs", len({r["back"] for r in M}))
u={(r["front"],r["back"]):r for r in M}.values(); print("distinct pairings: grid+input", pc(sum(bool(r.get("with_input own")) for r in u),len(u)), "grid alone", pc(sum(bool(r.get('alone plain') or r.get('alone black')) for r in u),len(u)))
C=json.load(open("chains.json")); n=len(C)
print("\nCHAINS programs", n, "lines median", st.median(c["whole"] for c in C), "no cut", sum(c["cuts"]==0 for c in C), "no written", sum(c["written"]==0 for c in C))
for name,g in (("one piece",lambda c:c["whole"]),("grid alone",lambda c:c["alone"]["largest"]),("input + last grid",lambda c:c["input"]["largest"]),("input + all grids",lambda c:c["all"]["largest"]),("input + all, numbers and colours too",lambda c:c["any"]["largest"])):
    v=[g(c) for c in C]; print(f"{name:38} largest step: median {st.median(v):5}  <=3 {pc(sum(x<=3 for x in v),n)} <=5 {pc(sum(x<=5 for x in v),n)}  <=8 {pc(sum(x<=8 for x in v),n)}  <=12 {pc(sum(x<=12 for x in v),n)}")
print("steps: alone", collections.Counter(len(c["alone"]["way"]) for c in C).most_common(), "all", st.median(c["all"]["steps"] for c in C), "any", st.median(c["any"]["steps"] for c in C))
print("programs with >=2 steps: alone", sum(len(c["alone"]["way"])>=2 for c in C), "input+last", sum(len(c["input"]["way"])>=2 for c in C), "all", sum(c["all"]["steps"]>=2 for c in C))
for key in ("two alone","two input"):
    q=[c for c in C if c[key]]; print(key,"tasks with a cut",len(q),"both sides>=2 lines",sum(min(c[key][1:3])>=2 for c in q), "larger side <=8:", sum(c[key][0]<=8 for c in q), "larger <= 2/3 of whole", sum(c[key][0]<=2/3*c["whole"] for c in q))
