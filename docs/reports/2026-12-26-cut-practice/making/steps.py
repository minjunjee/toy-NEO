"""For prep_exam.py: carries out one step of a list, and finds for every task of the list the steps with their colours and directions."""
from places import *
import pickle, collections, json, random, multiprocessing, numpy as np
import kinds, ops
from bank import _OPS, result
from cut import run, under, swap, tup
from ceiling import unit, usable, lists, A, K0, K, cls, rows
lib=pickle.load(open("library.pkl","rb")); P=pickle.load(open("wide.pkl","rb")); ch,by=pickle.load(open("chosen.pkl","rb")); new,us=pickle.load(open("settled.pkl","rb"))
d=np.load(SRC/"bank_pool.npz"); ends=np.cumsum(d["shape"].prod(1)); cells=np.split(d["cells"],ends[:-1]); G=[(str(t),c.reshape(s)) for t,s,c in zip(d["task"],d["shape"],cells)]
half=lambda t: int(t,16)%2
def do(step,g):
    """step: ('hand', op) or (source, colours)"""
    if step[0]=="hand": y=result(ops.View(np.array(g,np.int8)),step[1]); return None if y is None else tup(y.tolist())
    s,w=step; cs=lib["colours"][s]; return run(s,g) if not cs or w==cs or len(cs)>3 else under(s,g,swap(list(zip(cs,w))))
def tasks():
    out=[]
    for t,l in sorted(ch.items()):
        found=None
        for X in (A,K0):
            if t in X and not found:
                n,res,dd,m,s=X[t]
                for z,k in sorted(res,key=lambda q:len(q[0])):
                    if m and k>=.9*m and None not in (u:=[unit(g) for g,_,_ in z]) and frozenset(u)==frozenset(l): found=[("hand",w) if g[0]=="hand" else (s_ or g,w) for g,w,s_ in z]; break
        if not found:
            for z,n,m in sorted(K.get(t,()),key=lambda q:len(q[0])):
                if m and n>=.9*m and frozenset(("hand",kinds.general(o)) for o in z)==frozenset(l): found=[("hand",o) for o in z]; break
        out.append((t,found,[isinstance(unit_,tuple) for unit_ in l]))
    return out
