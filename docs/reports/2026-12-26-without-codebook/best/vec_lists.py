import json,re,numpy as np
S='/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/after_vectors/results/'; O='docs/reports/neo-on-arc/'
F={'vectors':S+'lists-neo_on_arc_rearc_bank_all6_vectors_s42-all.json','NEO s42':O+'lists-neo_on_arc_rearc_bank_all6_s42-all.json','NEO s43':O+'lists-neo_on_arc_rearc_bank_all6_s43-all.json'}
import ast; SR=next(ast.literal_eval(x.value) for x in ast.parse(open('scripts/arc/mdl_edit_list.py').read()).body if isinstance(x,ast.Assign) and x.targets[0].id=='SAME_RULE')
G=[g.split() for g in SR.split(',')]; same=lambda t:{o for g in G for o in (g[1:] if g[0]==t else g[:1] if t in g else ())}
D={k:json.load(open(f)) for k,f in F.items()}; flag={}
for k,d in D.items():
    best={t:q['accepted'][0] for t,q in d['tasks'].items() if q['accepted']}
    has={t:{json.dumps(s[0][0]) for s in c['steps'] if s[1] is None} for t,c in best.items()}
    sh={t for t,v in has.items() if any(v&w for s,w in has.items() if s!=t and s not in same(t))}
    flag[k]={t for t in sh if best[t]['measure']>=4}; print(k,len(d['tasks']),len(best),len(sh),len(flag[k]),'twomore',sum(len(best[t]['steps'])>1 for t in flag[k]))
T=sorted(D['vectors']['tasks']); v=np.array([t in flag['vectors'] for t in T],float); n=np.array([[t in flag[k] for t in T] for k in('NEO s42','NEO s43')],float); r=np.random.default_rng(0); i=r.integers(0,len(T),(10000,len(T)))
for a,x in (('s42',n[0]),('s43',n[1]),('mean',n.mean(0))): z=((x-v)[i]).sum(1); print(a,'NEO minus vectors',(x-v).sum(),np.percentile(z,[2.5,97.5]))
print('in all three',len(flag['vectors']&flag['NEO s42']&flag['NEO s43']),'in both NEO',len(flag['NEO s42']&flag['NEO s43']))
print('NEO both, not vectors',sorted(flag['NEO s42']&flag['NEO s43']-flag['vectors']))
