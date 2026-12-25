import sys; sys.dont_write_bytecode=True
from training_rule import *
from nice import act
D=load('found-deep'); print('\nthree steps:',len(D),'tasks'); H=load('byhand-training-practised-3')
for t,v in sorted(D.items()):
    if v['lists']:
        ls=believed('training',t,v); print(t,'by hand',min((int(n) for n,l in H[t].items() if n!='late' and l),default=0),'fit',v['fit'],'ways',[right_ways(l) for l in v['lists']],'the rule right',sum(lists_say({'lists':ls},g,least=LEAST)['answer']==text(G[t][g]['output']) for g in range(8)) if ls else None,'of 8; each list',[sum(sum(a[g] is not None and text(a[g])==text(G[t][g]['output']) for g in range(8))>=4 for a in l['answers']) for l in v['lists']],[' > '.join(map(act,l['acts'])) for l in v['lists']][:3])
x=[y for v in D.values() for y in v['tried'] if y[0]==3 and y[2]]; print('lists of three that give the smallest demonstration',len(x),'all',sum(y[1]==y[2] for y in x))
