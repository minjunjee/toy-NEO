"""Ordinary whole answers right in the training logs, epoch by epoch, of the runs in the best setting. Read only."""
import re, glob, sys
R="/data/minjun_dev/toy-NEO/runs_mdlarc/"
runs=sys.argv[1:]
for r in runs:
    t=open(R+r+".log",errors="replace").read().splitlines()
    print(r,len(t)); print("\n".join(l[:420] for l in t if re.search(r"epoch=?\s*150\b|Epoch 150\b",l) and "step=" not in l)[:3000])
