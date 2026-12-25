import json,sys
S=sys.argv[1]; V='neo_on_arc_base_spliced_off_bank_all6_vectors_s42'
R=json.load(open(f'{S}/results/rewrite-vec-24.json')); L=json.load(open(f'{S}/results/draw24/lists-{V}-all.json'))
L=L.get('tasks',L); print(type(R),len(R)); n=same=0
for t,r in R.items():
    a=L[t]['accepted'][0]
    if len(a['steps'])<2: continue
    j,m=sum(r['list']['16'][:8]),sum(r['list']['16'][8:]); n+=1; ok=(j,m)==(a['judge'],a['measure']); same+=ok
    if not ok: print('differs',t,(j,m),(a['judge'],a['measure']))
    if 'fresh' not in r['list'] or 'fresh' not in r['one piece']: print('no new grids',t)
print('same',same,'of',n)
