# processor only: which pairs make up the baseline of limits 3 and 3b, and what a first code that carries NO choice at all, only "a colour or not", gets
import pickle, random, numpy as np
F="/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/closed_steps/final/arc/"; Q=pickle.load(open(F+"squares.pkl","rb")); keys=sorted(Q["tasks"],key=str); random.Random(1).shuffle(keys); keys=keys[:600]; N=[Q["names"][k] for k in keys]
word=np.array(["colour" if "=" in c else c.split("|")[-1] if c[0] in "om" else c for c,_ in N]); deed=np.array([str(d) for _,d in N]); fam=np.array([k[0] for k in keys]); i,j=np.tril_indices(600,-1); z=fam[i]!=fam[j]; i,j=i[z],j[z]
sc=word[i]==word[j]; od=deed[i]!=deed[j]; c=(word=="colour"); plain=~c[i]&~c[j]; base=~sc&od; A=sc&od
print("same choice other deed",A.sum(),"plain",(A&plain).sum(),"| baseline",base.sum(),"both plain",(base&plain).sum(),"one a colour",(base&~plain).sum(), "share both plain",round((base&plain).sum()/base.sum(),3))
rng=np.random.default_rng(0)
for nc,np_ in ((4,8),(4,6),(3,5),(2,4),(8,10)):
    code=np.where(c,rng.integers(0,nc,600),100+rng.integers(0,np_,600)); s=code[i]==code[j]; f=lambda q:round(100*s[q].mean(),1); a,b,n,bb=f(A),f(base),f(A&plain),f(base&plain)
    print(f"{nc} codes at random for colour choices, {np_} at random for the others: limit 3 {a}/{b} {'pass' if a>=10 and a>=3*b else 'miss'}; 3b {n}/{b} = x{n/b:.2f} {'pass' if n>=10 and n>=3*b else 'miss'}; against plain pairs only {n}/{bb} = x{n/bb:.2f}")
