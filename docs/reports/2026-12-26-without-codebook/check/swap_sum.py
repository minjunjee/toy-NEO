import json, numpy as np
from pathlib import Path
S=Path(__file__).resolve().parents[1]
for r,T in (('vec',['90c28cc7','f25fbde4','7468f01a','28bf18c6','a740d043']),('neo42',['90c28cc7','f25fbde4','7468f01a','28bf18c6','a79310a0','7b6016b9'])):
    d=json.loads((S/f'results/swap-{r}.json').read_text()); w=d['swap']; print(r)
    for t in T:
        x=w[t]; print('  ',t,x['does'],'list',x['right']['list'],'| every step from other tasks, mean',round(np.mean(x['right']['all']),1),x['right']['all'],'| step 0',x['right']['step 0'],'| step 1',x['right']['step 1'],'| differ',x['different from the library program'],'of',[len(q) for q in x['readings']])
    a=[100*w[t]['right']['list'][0]/w[t]['grids'] for t in T]; b=[100*np.mean(w[t]['right']['all'])/w[t]['grids'] for t in T]; one=[100*np.mean(w[t]['right']['step 0']+w[t]['right']['step 1'])/w[t]['grids'] for t in T]; half=[np.mean(np.array(w[t]['right']['all'])>=w[t]['grids']/2) for t in T]
    print('   mean of the counted tasks: list',round(np.mean(a),1),'| one step from another task',round(np.mean(one),1),'| all steps from other tasks',round(np.mean(b),1),'| median reading',round(np.mean([100*np.median(w[t]['right']['all'])/w[t]['grids'] for t in T]),1),'| replaced lists still right on half of the grids',np.round(half,2),round(np.mean(half),2)); print('  ',d['summary'])
    s=d['source']; print('   crop program:',[(k,v) for k,v in s.items() if "'crop'" in v['does']])
