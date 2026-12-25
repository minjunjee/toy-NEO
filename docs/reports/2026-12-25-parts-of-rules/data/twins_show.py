import json, random, collections
import joined_tasks as j, joined_tasks_limits as l
from multiprocessing import Pool
from cuts_read import D
def job(n):
    rng=random.Random(f"twins {n}"); way=j.ways("pairing never met")[0]; P=l.everything(); L=j.MAKER.language
    for _ in range(60):
        for b,a in way(rng):
            t=j.MAKER.new_task(b,a,rng)
            if not t: continue
            left=None
            for p in t["pairs"]: left=l.fitting(p,P,True,left)
            own=(b["front"],a["back"]); tx=lambda f,g:(L.text(*(lambda c:(c["task"],c["value"]))(cut["front"][f])), "drawn" if g=="drawn" else (lambda c:L.text(c["task"],"RETURN",(c["value"],)))(cut["back"][g]), "drawn" if g=="drawn" else cut["back"][g]["task"], cut["front"][f]["task"])
            cut={s:{name:o[0] for k in j.KINDS for name,o in j.MAKER.library[s][k].items()} for s in j.SIDES}
            oth=[q for q in left if q!=own]; res=[q for q in oth if q[1]=="drawn" or not j.reserved(cut["front"][q[0]],cut["back"][q[1]])]
            return n, own in left, len(oth), len(res), tx(*own), [tx(*q) for q in res[:2]], collections.Counter(("same front" if q[0]==own[0] else "same back" if q[1]==own[1] else "both other") for q in res)
if __name__=="__main__":
    with Pool(28,j.start,(D/"given",j.RE_ARC,None)) as p: R=[r for r in p.imap_unordered(job,range(120)) if r]
    print("own found",sum(r[1] for r in R),"of",len(R),"| some other pairing of the library on all ten pairs:",sum(r[2]>0 for r in R),"| one the stream may hold:",sum(r[3]>0 for r in R))
    c=collections.Counter()
    for r in R:
        if r[3]: c["also with the same front, other back" if r[6]["same front"] else "same back, other front" if r[6]["same back"] else "both parts other"]+=1
    print(c)
    for r in [r for r in R if r[3]][:9]:
        print("\nOWN  ",r[4][3],"|",r[4][2],"|", r[4][0].replace("\n"," ; "),"||",r[4][1].replace("\n"," ; "))
        for q in r[5][:1]: print("OTHER",q[3],"|",q[2],"|",q[0].replace("\n"," ; "),"||",q[1].replace("\n"," ; "))
