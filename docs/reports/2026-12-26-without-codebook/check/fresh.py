"""CPU: 40 more RE-ARC grids for every task with an accepted list in any of the three runs, from a seed of my own, none of them among the 16 used or the task's own pairs. The hand-written program has to give the output."""
import json, random, signal, sys
from pathlib import Path
import types
for n in ('matplotlib','matplotlib.pyplot','matplotlib.colors','tqdm'): sys.modules[n]=types.ModuleType(n)
for n in ('ListedColormap','Normalize'): setattr(sys.modules['matplotlib.colors'],n,None)
sys.modules['tqdm'].tqdm=lambda x,*a,**k:x
sys.modules['matplotlib'].pyplot=sys.modules['matplotlib.pyplot']; sys.dont_write_bytecode=True
sys.path.insert(0,'/data/minjun_dev/toy-NEO/arc/re-arc'); import generators, verifiers
S=Path(__file__).resolve().parents[2]; R=Path('/home/minjun_dev/toy-NEO/docs/reports/neo-on-arc'); N='neo_on_arc_base_spliced_off_bank_all6_'
G=json.loads((S/'lists/cache/grids-base-5e1ca03e.json').read_text())
T=set()
for f in (R/f'lists-{N}s42-all.json',R/f'lists-{N}s43-all.json',S/f'results/lists-{N}vectors_s42-all.json'):
    T|={t for t,v in json.loads(f.read_text())['tasks'].items() if v['accepted']}
ok=lambda g:isinstance(g,tuple) and 0<len(g)<=30 and all(isinstance(r,tuple) and len(r)==len(g[0]) and 0<len(r)<=30 for r in g) and all(isinstance(c,int) and 0<=c<=9 for r in g for c in r)
size=lambda g:len(g)*(len(g[0])+1); out={}
def late(*_): raise TimeoutError
signal.signal(signal.SIGALRM,late)
for t in sorted(T):
    random.seed(f'check of the codebook comparison {t}'); seen={json.dumps(p['input']) for k in ('own','unseen') for p in G[k][t]}; got=[]
    for _ in range(4000):
        if len(got)==40: break
        try:
            signal.setitimer(signal.ITIMER_REAL,3); p=getattr(generators,f'generate_{t}')(0,1); x,y=p['input'],p['output']; good=ok(x) and ok(y) and x!=y and size(x)+size(y)<=900 and getattr(verifiers,f'verify_{t}')(x)==y
        except Exception: continue
        finally: signal.setitimer(signal.ITIMER_REAL,0)
        if good and json.dumps(x) not in seen: seen.add(json.dumps(x)); got.append([x,y])
    out[t]=got
(S/'check/work/fresh.json').write_text(json.dumps(out)); print(len(out),'tasks',{t:len(v) for t,v in out.items() if len(v)<40})
