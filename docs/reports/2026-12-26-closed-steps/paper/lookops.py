import sys; M="/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_tasks/final/marks"; sys.path.insert(0,M)
import os; os.chdir(M)
from hand import *
import collections, json
print(len(OPS), len(FAM)); print(collections.Counter(o[0] for o in OPS)); 
ex=collections.defaultdict(list)
for o in OPS: ex[o[0]].append(o)
for k,v in ex.items(): print(k, len(v), v[:2], v[-1])
p=[o for o in OPS if o[0]=='paint']; print(collections.Counter(json.dumps(o[1]) for o in p).most_common(40)); print(collections.Counter(json.dumps(o[2]) for o in p).most_common(40)); print(collections.Counter(json.dumps(o[3:]) for o in p).most_common(12))
print(FAM[0][0], np.array(FAM[0][1][0]).shape, len(FAM[0][1]))
