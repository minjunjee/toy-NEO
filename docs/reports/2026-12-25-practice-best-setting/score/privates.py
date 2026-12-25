"""Private rests on new grids of the training tasks: how often is the answer behind a first step right, by its share of the 16 views"""
import collections, json, sys
from pathlib import Path
from pooled import *
from nice import act
P=load('private-training'); G=json.loads(next(Path("/home/minjun_dev/toy-NEO/scripts/arc/lists/cache").glob("grids-base-*.json")).read_text())["unseen"]
by=collections.defaultdict(list)
for r in P: by[r['task']].append(r)
bins=collections.defaultdict(lambda:[0,0,set()])
F=json.loads((OUT/'acts.json').read_text())['families']
kind=lambda a: 'turn/move/exchange' if act(json.loads(a)).split()[0] in('turn','move','exchange') else act(json.loads(a)).split()[0]
kinds=collections.defaultdict(lambda:[0,0,set()])
for t,rs in by.items():
    for r in rs:
        for g,vs in enumerate(r['votes']):
            y=text(G[t][g]['output']); z=vs[0] if vs else (None,0); ok=text(z[0])==y; b=bins[min(int(z[1]/16*5),4)]; b[0]+=ok; b[1]+=1; b[2].add(t); k=kinds[kind(r['name'])]; k[0]+=ok; k[1]+=1; k[2].add(t)
print('by share of 16 views (fifths)',[(k,a,b,len(s)) for k,(a,b,s) in sorted(bins.items())]); print({k:(a,b,len(s)) for k,(a,b,s) in kinds.items()})
if __name__=='__main__':
  for t,rs in sorted(by.items()):
    print(t,[ (act(json.loads(r['name'])), sum(bool(v) and text(v[0][0])==text(G[t][g]['output']) for g,v in enumerate(r['votes'])), round(sum(v[0][1] if v else 0 for v in r['votes'])/64,2)) for r in rs])
