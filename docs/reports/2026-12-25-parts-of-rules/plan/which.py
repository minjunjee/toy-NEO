import json,pickle,collections,numpy as np
d=json.load(open('out/why-100-many.json')); p=pickle.load(open('made/parts.pkl','rb'))
print(p['choice'][0], '\n---\n', p['act'][0])
t=np.load('/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_parts/src/parts_table.npz')
for form in ('choice','act'):
    by=collections.defaultdict(list)
    for f,q,m,c,o in d['rows']:
        if f==form: by[int((t['choice_class'] if f=='choice' else t['act_class'])[q])].append((o,q))
    r=sorted(((np.mean([o for o,_ in v]),len(v),v[0][1]) for v in by.values() if len(v)>=4),reverse=True)
    x=np.array([a for a,_,_ in r]); print(form,'classes with 4+ questions',len(x),'share right >=.75:',(x>=.75).mean().round(2),' 0 right:',(x==0).mean().round(2),'quartiles',np.quantile(x,(.25,.5,.75)).round(2))
    for a,n,q in r[:8]+r[-6:]: print(round(a,2),n,str(p[form][q])[:260].replace('\n',' ; '))
print()
for form in ('choice','act'):
    T=[(o,len(p[form][q]['tasks']),p[form][q]['lines'],p[form][q]['kind'],q) for f,q,m,c,o in d['rows'] if f==form]
    for name,k in (('lines',lambda x:min(x[2],8)),('ARC tasks with it',lambda x:min(x[1],4)),('kind',lambda x:x[3])):
        g=collections.defaultdict(list); [g[k(x)].append(x[0]) for x in T]; print(form,name,{a:(round(100*np.mean(v)),len(v)) for a,v in sorted(g.items())})
    if form=='act': g=collections.defaultdict(list); [g[p[form][x[4]]['paints']].append(x[0]) for x in T]; print('only paints',{a:(round(100*np.mean(v)),len(v)) for a,v in g.items()})
