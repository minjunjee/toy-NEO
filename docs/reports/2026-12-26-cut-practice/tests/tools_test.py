"""Do the measuring tools of the project take the new practice file? What measure_operations.py does with it before the network is asked."""
import sys, collections, random; sys.dont_write_bytecode=True
J=str(__import__("pathlib").Path(__file__).resolve().parents[1]); D="/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_bank_all6_s42/src"
sys.path[:0]=[J+"/src",D]
import numpy as np, kinds, ops, bank as B, bank_practice as BP
p=BP.practice(); b=p.bank; print(BP.__file__[-40:],"grids",len(b.grids),"operations",len(b.ops))
for i in (len(b.ops)-5,):
    print(b.ops[i],"general:",kinds.general(b.ops[i]))
    try: print("result:",B.result(ops.View(np.asarray(b.grids[0][1],np.int8)),b.ops[i]))
    except Exception as x: print("result fails:",type(x).__name__,x)
G=collections.defaultdict(list)
for i,op in enumerate(b.ops):
    if len({b.task[g] for g in b.where[i]})>=4: G[kinds.general(op)].append(i)
print("kinds",len(G),"| our kinds with members",sum(len(p.members[k])>0 for k in BP.KINDS+BP.SIMPLE),"| kept back",len(BP.HELD_OUT))
r=random.Random(0); bad=0
for k in BP.KINDS+BP.SIMPLE:
    n=0
    for s in range(20):
        try: q=p.draw(r.getrandbits(48),(k,)); n+=1
        except RuntimeError: pass
        except Exception as x: print(k,type(x).__name__,x); break
    if n<20: print("drawn",n,"of 20 for",k)
