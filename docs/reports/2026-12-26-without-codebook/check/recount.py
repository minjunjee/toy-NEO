"""The strict count of question 2 made again from my own rewriting (rewrite-*.json) with my own code for what is accepted, what is left out and what is shared.
Accepted: 4 of 8 judging grids; every step left out costs 2; a private step has to beat the one-piece program by 2. Left out: answers that can be guessed; a private step beside nothing but library steps that can be undone;
the last step undoes the first (from the names: the same turn 2,4,5 or exchange at both ends, or recorded by the tool). Shared: the same library number, or two numbers with the same hand-written operation, in the accepted list of a task with another rule."""
import collections, json, re, sys
from pathlib import Path
sys.path.insert(0,'/home/minjun_dev/toy-NEO/scripts/arc')
S=Path(__file__).resolve().parents[2]; R=Path('/home/minjun_dev/toy-NEO/docs/reports/neo-on-arc'); N='neo_on_arc_base_spliced_off_bank_all6_'
text=Path('/home/minjun_dev/toy-NEO/scripts/arc/mdl_edit_list.py').read_text(); groups=[g.split() for g in re.search(r'SAME_RULE = """(.*?)"""',text,re.S)[1].split(',')]
near=collections.defaultdict(set)
for g in groups:
    for o in g[1:]: near[g[0]].add(o); near[o].add(g[0])
def family(t):
    got,new={t},{t}
    while new: new=set().union(*(near[x] for x in new))-got; got|=new
    return got
def names(path):
    t=Path(path).read_text()
    return {int(k):v['does'][0][0] for k,v in json.loads(t).items()} if str(path).endswith('.json') else {int(m[1]):m[2] for l in t.splitlines() if (m:=re.match(r"(\d+) \| (\(.*?\)) \d+/\d+ ;",l))}
G=json.loads((S/'lists/cache/grids-base-5e1ca03e.json').read_text()); FR=json.loads((S/'check/work/fresh.json').read_text())
runs={'NEO s42':(R/f'lists-{N}s42-all.json','rewrite-neo42.json',S/f'again/old/names-{N}s42.json'),'NEO s43':(R/f'lists-{N}s43-all.json','rewrite-neo43.json',S.parent/'lists_s43/names.log'),'no codebook s42':(S/f'results/lists-{N}vectors_s42-all.json','rewrite-vec.json',S/f'results/names-{N}vectors_s42.json')}
for run,(lists,mine,nm) in runs.items():
    if not (S/'check/results'/mine).exists(): continue
    L,M,K=json.loads(lists.read_text())['tasks'],json.loads((S/'check/results'/mine).read_text()),names(nm); acc={}
    undone=lambda k:K.get(k,'').startswith("('exchange'") or K.get(k,'') in("('turn', 2)","('turn', 4)","('turn', 5)") or K.get(k,'').startswith("('move'")
    for t,r in M.items():
        nums=L[t]['accepted'][0]['numbers']; j=sum(r['list']['16'][:8]); w=[sum(r[f'without {i}']['16'][:8]) for i in range(len(nums))] if len(nums)>1 else [0]
        if j<4 or max(w)>j-2 or 'private' in nums and j<sum(r['one piece']['16'][:8])+2: print('   not accepted by my count:',run,t,nums,j,w); continue
        ys=[json.dumps(p['output']) for p in G['unseen'][t]]; cells=[len(p['output'])*len(p['output'][0]) for p in G['unseen'][t]]
        why='guessed' if sum(c==1 for c in cells)>=8 or max(collections.Counter(ys).values())>=4 else 'hidden' if 'private' in nums and all(undone(k) for k in nums if k!='private') else 'turned' if len(nums)>2 and 'private' not in (nums[0],nums[-1]) and K.get(nums[0])==K.get(nums[-1]) and undone(nums[0]) else ''
        acc[t]=dict(nums=nums,ops=[K.get(k,'private') for k in nums],why=why,measure=sum(r['list']['16'][8:]),fresh=sum(r['list']['fresh']),one=sum(r['one piece']['16'][8:]),onefresh=sum(r['one piece']['fresh']))
    long=[t for t,a in acc.items() if len(a['nums'])>1 and not a['why']]; use=collections.defaultdict(set); byop=collections.defaultdict(set)
    for t,a in acc.items():
        if a['why']: continue
        for k,o in zip(a['nums'],a['ops']):
            if k!='private': use[k].add(t); byop[o].add(t)
    sh=[t for t in long if any(k!='private' and use[k]-family(t) for k in acc[t]['nums'])]; sho=[t for t in long if any(o!='private' and byop[o]-family(t) for o in acc[t]['ops'])]
    both=[t for t in sh if acc[t]['measure']>=4]; bo=[t for t in sho if acc[t]['measure']>=4]
    print(f"{run}: strict lists {len(long)}, right {sum(acc[t]['measure']>=4 for t in long)}, shared {len(sh)} (by operation {len(sho)}), BOTH {len(both)} (by operation {len(bo)}) | tool:",json.loads(lists.read_text())['all']['lists of two or more, strict'])
    print('   right on half of 40 fresh grids and shared:',sum(acc[t]['fresh']>=20 for t in sho),'| of these the one-piece program is not right on half of the fresh grids:',sum(acc[t]['fresh']>=20 and acc[t]['onefresh']<20 for t in sho),'| share right on fresh grids over the counted lists',round(100*sum(acc[t]['fresh'] for t in bo)/(40*max(1,len(bo))),1))
    for t in sorted(set(sho)|set(both)): print('     ',t,acc[t]['nums'],acc[t]['ops'],'measure',acc[t]['measure'],'fresh',acc[t]['fresh'],'one piece',acc[t]['one'],acc[t]['onefresh'],'partners',sorted(set().union(*(byop[o] for o in acc[t]['ops'] if o!='private'))-family(t)))
    ones=[t for t,a in acc.items() if len(a['nums'])==1]; print('   lists of one step',len(ones),'left out of the longer ones',{t:(a['nums'],a['why']) for t,a in acc.items() if a['why'] and len(a['nums'])>1})
    print('   without the crop program, lists left in the count:',[t for t in bo if not any("'crop'" in o for o in acc[t]['ops'])])
