import sys, collections; sys.dont_write_bytecode = True; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import bank_practice as BP
p = BP.practice(); n = {k: len(p.members[k]) for k in BP.KINDS}; print("kinds", len(n), "operations", sum(n.values())); print(sorted(n.items(), key=lambda q: -q[1]))
c = collections.Counter(p.bank.ops[p.draw(i)["op"]] for i in range(20000)); per = 12 * 171 * 330 / 20000
import kinds
by = collections.defaultdict(list); [by[kinds.general(o)].append(v * per) for o, v in c.items()]
for k, v in sorted(by.items(), key=lambda q: -len(q[1]))[:22]: print(k, "ops drawn", len(v), "questions an operation over the run, middle", round(sorted(v)[len(v) // 2]), "a kind", round(sum(v)))
