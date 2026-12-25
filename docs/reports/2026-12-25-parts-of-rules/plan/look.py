import sys, pickle, collections; sys.dont_write_bytecode=True; sys.path.insert(0, sys.argv[1])
import joined_tasks as j
from cuts_read import D
j.start(D, j.RE_ARC, None); M=j.MAKER
print("splits", collections.Counter(M.split.values()), "tasks with cuts", len({c["task"] for c in M.cuts}), "of them not known", len({c["task"] for c in M.cuts if M.split[c["task"]]!="known"}))
N=pickle.load(open(D/"natural.pkl","rb")); print(len(N), N[0], collections.Counter(r[2] for r in N))
print("cuts keys", M.cuts[0].keys(), {k: M.cuts[0][k] for k in list(M.cuts[0])[:9]})
P=pickle.load(open(D/"pure.pkl","rb")); print(len(P["good"]), len(P["joinings"]), P["joinings"][0])
print(M.inputs.many("007bbfb7"), M.evaluation if hasattr(M,"evaluation") else None if not hasattr(M,"evaluation") else 0)
