"""Question 3 again from the saved questions, own code: vectors, NEO s42, NEO s43; own grids and common grids; tasks drawn again."""
import json, pickle, sys
import numpy as np
from pathlib import Path
S=Path(__file__).resolve().parents[2]; C=Path('/home/minjun_dev/toy-NEO/scripts/arc/lists/cache'); N='neo_on_arc_base_spliced_off_bank_all6_'
Q={'neo42':pickle.loads((C/f'one_new_step-{N}s42.pkl').read_bytes()),'neo43':pickle.loads((C/f'one_new_step-{N}s43.pkl').read_bytes()),
   'vec':json.loads((S/f'results/one_new_step-{N}vectors_s42-questions.json').read_text()),
   'neo42 p24':json.loads((S/f'again/pairs24/one_new_step-{N}s42-questions.json').read_text()),'vec p24':json.loads((S/f'results/pairs24/one_new_step-{N}vectors_s42-questions.json').read_text())}
T='turn 1,3,6,7'
def cells(qs,f=lambda q:True,way='library'):
    """{(question, grid): right} for the questions of the mark that were searched, on grids where the rest alone is right"""
    o={}
    for q in qs:
        if q['sort']!='rule and operation' or q['kind']==T or 'found' not in q or q['found'] is None or not f(q): continue
        for j,ok in enumerate(q['ways']['rest alone']):
            if ok: o[(q['task'],q['place'],q['op'],q['kind'],j)]=bool(q['ways'][way][j])
    return o
def boot(ds,B=10000,seed=1):
    ts=sorted({k[0] for d in ds for k in d}); at={t:i for i,t in enumerate(ts)}; w=np.random.default_rng(seed).multinomial(len(ts),np.ones(len(ts))/len(ts),B); r=[]
    for d in ds:
        a=np.zeros((2,len(ts)))
        for k,v in d.items(): a[0,at[k[0]]]+=v; a[1,at[k[0]]]+=1
        with np.errstate(all='ignore'): r.append(100*(w@a[0])/(w@a[1]))
    return r
m=lambda d:100*np.mean(list(d.values()))
ci=lambda x:[round(float(v),1) for v in np.nanpercentile(x,(2.5,97.5))]
print({k:len(v) for k,v in Q.items()})
key=lambda q:(q['task'],q['sort'],q['place'],q['op'],q['rest'])
print('same questions', len({key(q) for q in Q['neo42']}&{key(q) for q in Q['vec']}), len({key(q) for q in Q['neo42']}&{key(q) for q in Q['neo43']}))
D={k:cells(v) for k,v in Q.items()}
for k,d in D.items(): print(f'{k:10}',round(m(d),1),ci(boot([d])[0]),len(d),'grids',len({x[0] for x in d}),'tasks',len({x[:4] for x in d}),'questions')
def pair(a,b,name):
    x,y=boot([a,b]); print(f'{name:60} {m(a):.1f} {m(b):.1f} diff {m(b)-m(a):+.1f} {ci(y-x)}  n {len(a)} {len(b)}  share of draws <= -10: {np.mean(y-x<=-10):.2f}')
def common(*ds): k=set.intersection(*map(set,ds)); return [{i:d[i] for i in k} for d in ds]
for a,b in (('neo42','vec'),('neo43','vec'),('neo42','neo43'),('neo42 p24','vec p24'),('neo43','vec p24')):
    pair(D[a],D[b],f'{a} -> {b}, own grids'); pair(*common(D[a],D[b]),f'{a} -> {b}, common grids')
z=common(D['neo42'],D['neo43'],D['vec']); x=boot(z); print('on grids of all three',len(z[0]),[round(m(d),1) for d in z],'vec - mean of both NEO',round(m(z[2])-(m(z[0])+m(z[1]))/2,1),ci(x[2]-(x[0]+x[1])/2))
x=boot([D['neo42'],D['neo43'],D['vec']]); print('own grids: vec - mean of both NEO',round(m(D['vec'])-(m(D['neo42'])+m(D['neo43']))/2,1),ci(x[2]-(x[0]+x[1])/2))
for kind in ('exchange','turn 2,4,5','bank'):
    g={k:cells(v,lambda q:q['kind']==kind) for k,v in Q.items()}; print(kind,{k:(round(m(v),1),len(v),len({x[0] for x in v})) for k,v in g.items()})
    pair(g['neo42'],g['vec'],f'  {kind}: neo42 -> vec'); pair(g['neo43'],g['vec'],f'  {kind}: neo43 -> vec'); pair(g['neo42'],g['neo43'],f'  {kind}: neo42 -> neo43')
# equal weight for each kind of operation
def even(k): return np.mean([m(cells(Q[k],lambda q:q['kind']==kd)) for kd in ('exchange','turn 2,4,5','bank')])
print('each kind the same weight',{k:round(even(k),1) for k in Q})
print('--- why: is the operation in the library, among the candidates, taken')
for k,qs in Q.items():
    g=[q for q in qs if q['sort']=='rule and operation' and q['kind']!=T and q.get('found') and any(q['ways']['rest alone'])]; r={}
    for kd in ('exchange','turn 2,4,5','bank'):
        x=[q for q in g if q['kind']==kd]; r[kd]=(len(x),'owned',sum(bool(q['owned']) for q in x),'among',sum(bool(q['among']) for q in x),'taken',sum(q['found'] in('its place','other place') for q in x),'whole',sum(q['found']=='straight' for q in x))
    print(k,r)
own={k:cells([q for q in v if q.get('owned')]) for k,v in Q.items()}; print('only questions whose operation the library has:',{k:(round(m(v),1),len(v)) for k,v in own.items()}); pair(own['neo42'],own['vec'],'owned: neo42 -> vec'); pair(own['neo43'],own['vec'],'owned: neo43 -> vec')
