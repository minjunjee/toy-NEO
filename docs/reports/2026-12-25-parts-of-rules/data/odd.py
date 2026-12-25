import collections, json, re, ast
import joined_tasks as j
from cuts_read import D
from second import common
j.start(D/"given", j.RE_ARC, None); L=j.MAKER.language; by={(c["task"],c["value"]):c for c in j.MAKER.cuts}
fam=j.families_of(sorted((D/"given/stream").glob("*[0-9].npz"))); turn=re.compile(r"\b(dmirror|cmirror|hmirror|vmirror|rot90|rot180|rot270|lefthalf|righthalf|tophalf|bottomhalf|subgrid|crop|trim|hconcat|vconcat)\b")
size=lambda t: not re.search(r"objects|partition|ofcolor|color|mirror|half|frontiers|index|split|crop|subgrid|palette",t)
C=collections.Counter(); ex=collections.defaultdict(list)
for i,(n,t) in enumerate(fam):
    note,pairs=n[0],t[0]; f=L.text(*note["front"]); k=note["kind"]; fr=L.part(*note["front"])
    vals=[j.run(fr,x,seconds=2) for x,_ in pairs]
    turned=False
    if k in ("cells","object","objects","place"):                                # the selection is made on another grid than the one it is used on
        # run: does the front read the input only through a turned or cut grid?
        turned=bool(turn.search(f))
    a=turned; b=size(f); c=k=="grid" and sum(v==x for v,(x,_) in zip(vals,pairs))>=5
    off=k in("cells","object","objects") and sum(any(not(0<=at[0]<len(x) and 0<=at[1]<len(x[0])) for at in (v if k=="cells" else [m[1] for m in v] if k=="object" else [m[1] if isinstance(m[1],tuple) else m for q in v for m in q]) if isinstance(at,tuple) and all(type(z) is int for z in at)) for v,(x,_) in zip(vals,pairs))>=3
    for name,ok in (("selection made on a turned or cut grid, used on the original",a),("front depends on the size of the grid only",b),("front leaves the grid as it is in half of the pairs or more",c),("selection runs off the grid in 3 pairs or more",off),("place handed on",k=="place")):
        C[name]+=ok
        if ok: ex[name].append(i)
    C["any of these"]+=a or b or c or off or k=="place"
for k,v in C.most_common(): print(f"{k:70} {v}/600 {v/6:.1f}%")
