"""my own count of limit (b): which words carry it"""
import pickle, collections, numpy as np, itertools, sys
F="../../final/arc/"; G=pickle.load(open(F+"gate_held.pkl","rb")); P=pickle.load(open("practice.pkl","rb")); LONE=set(P["held"]); WORDS=P["words"]
def wd(s): return "a colour" if "=" in s else (s.split("|",1)[1] if s[0] in "om" else s)
fit=[{wd(z) for z in f} for f in G["fit"]]; n=len(fit); free=[i for i in range(n) if "a colour" not in fit[i]]
print("tasks",n,"free",len(free),"ids",collections.Counter(t[0][0] for t in G["tasks"]))
print("words in fits not in WORDS", collections.Counter(w for f in fit for w in f if w not in WORDS))
prac=[w for w in WORDS if w not in LONE and w!="a colour"]
kinds=collections.Counter(); pairs={"p":[],"h":[],"n":[]}
for a in range(len(free)):
    for b in range(a):
        i,j=free[a],free[b]; c=fit[i]&fit[j]
        k="p" if c&set(prac) else "h" if c and c<=LONE else "n" if not c else "?"
        kinds[k]+=1; pairs.setdefault(k,[]).append((i,j))
print(kinds)
cnt={w:sum(w in fit[i] for i in free) for w in prac}; print("free tasks a practised word", sorted(cnt.items(),key=lambda x:-x[1]))
share={w:np.mean([w in fit[i]&fit[j] for i,j in pairs["p"]]) for w in prac}; print("share of the 4,844 pairs that have this word in common", {w:round(100*v,1) for w,v in sorted(share.items(),key=lambda x:-x[1])})
def b(code): f=lambda k:round(100*np.mean([code[i]==code[j] for i,j in pairs[k]]),1); return f("p"),f("n"),f("h")
def reader(ws):
    """tasks with one of the words ws read the word's one code (the first of ws they have); every other task a code of its own"""
    c=np.arange(n)+1000
    for i in range(n):
        for k,w in enumerate(ws):
            if w in fit[i]: c[i]=k; break
    return c
print("ONE shared word, every other task its own code: practised/nothing/held")
for w in sorted(prac,key=lambda w:-cnt[w])[:8]: print("  ",w,b(reader([w])))
top=sorted(prac,key=lambda w:-cnt[w])
best=sorted(((b(reader(c)),c) for c in itertools.permutations(top[:7],2)),key=lambda x:-x[0][0])[:6]; print("two words", best)
best=sorted(((b(reader(c)),c) for c in itertools.permutations(top[:7],3)),key=lambda x:-x[0][0])[:3]; print("three words", best)
# perfect reader: every task reads the code of one of its practised words, the commonest it has / a random
r=np.random.default_rng(0)
for name,ch in (("its commonest word",lambda f:max(sorted(f&set(prac)),key=lambda w:cnt[w])),("its rarest",lambda f:min(sorted(f&set(prac)),key=lambda w:cnt[w])),("one by lot",lambda f:r.choice(sorted(f&set(prac))))):
    c=np.array([WORDS.index(ch(f)) if f&set(prac) else 1000+i for i,f in enumerate(fit)]); print("a code a word, the task reads",name,b(c))
