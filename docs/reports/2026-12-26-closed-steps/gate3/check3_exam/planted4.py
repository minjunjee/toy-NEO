"""a whole planted reader through gate3.py's own third() and verdict3(): only carried_out is replaced. No network. argv: file with the exam's text (gate3.py or a repaired one)"""
import sys, os, json; H=os.getcwd(); FILE=sys.argv[1]; os.environ["SMOKE"]="cpu"; os.environ["PRACTICE"]="8"; os.environ["NAME"]="_practice"; sys.argv=["gate3.py","few","1","3000"]; __file__=H+"/gate3.py"; t=open(FILE).read(); t=t.replace("few = 2 if SMOKE else 40","few = 40"); exec(compile(t[:t.rindex('if __name__ == "__main__":')],__file__,"exec"))
from choices import cells as cells_
CW={w:k for k,w in enumerate(WORDS)}; CW["cells|*|rim"]=26; fits=[{word(z) for z in f} for f in G["fit"]]; col1=[next((int(z.split("=")[1]) for z in f if "=" in z),10) for f in G["fit"]]; cnt=collections.Counter(w for f in fits for w in f); q=random.Random(3); known_,new_=ASKED3=exam_tasks(); keys_=sorted(Q["tasks"],key=str); random.Random(1).shuffle(keys_); keys_=keys_[:600]
wrong_words=set()
def plant(real):
    """practised and hand-made tasks: one code a word, right marks. HELD: real(i) -> code"""
    def f(tasks,shown,give=None):
        if tasks is HELD: C=[(real(i)+256*(col1[i] if fits[i]=={"a colour"} else 10),0) for i in range(len(tasks))]; return np.array(C),np.ones(len(C),int),np.ones(len(C),int),None
        L_=len(tasks)
        if L_==600: W_=[word(Q["names"][k][0]) for k in keys_]; Z=[Q["names"][k][0] for k in keys_]
        elif L_==len(known_) and tasks[0] is known_[0][3]: W_=[k[0] for k in known_]; Z=[k[1] for k in known_]
        else: by={id(k[3]):k for k in new_}; W_=[by[id(g)][0] for g in tasks]; Z=[by[id(g)][1] for g in tasks]
        C=[(FC(w,z)+256*(int(z.split("=")[1]) if "=" in z else 10),0) for w,z in zip(W_,Z)]; marks=[]
        if give is not None:
            for g,(c) in zip(tasks,give):
                w=BACK[c%256][0]; x=g[-1][0]; z=BACK[c%256][1] if w!='a colour' else f"cells|*|={c//256}" if w=="a colour" else next(z for z in FORMS[w] if (v:=cells_(ops.View(x),z)) is not None) if any(cells_(ops.View(x),z) is not None for z in FORMS[w]) else None; v=cells_(ops.View(x),z) if z else None; marks.append(np.zeros(x.size,bool) if v is None else v.ravel())
            C=[(c,0) for c in give]
        return np.array(C),np.ones(L_,int),np.ones(L_,int),marks
    return f
own=lambda i:CW["*|all but largest"] if "*|all but largest" in fits[i] else 27+q.randrange(37)      # one word shared; every other real task one of the 38 codes that no practised task reads
own2=lambda i:27 if "*|all but largest" in fits[i] else 28+q.randrange(36)   # as this, and even that word has another code than its practised tasks
def lot(i): f=sorted(w for w in fits[i] if w not in LONE and w in CW and w!="a colour"); return CW[q.choice(f)] if f else CW["a colour"] if "a colour" in fits[i] else CW[sorted(fits[i])[0]]
def most(i): f=sorted((w for w in fits[i] if w not in LONE and w in CW and w!="a colour"),key=lambda w:-cnt[w]); return CW[f[0]] if f else CW["a colour"] if "a colour" in fits[i] else CW[sorted(fits[i])[0]]
two=lambda i:next((CW[w] for w in ("*|all but largest","cells|*|rare") if w in fits[i]),27+q.randrange(37))
five=lambda i:next((CW[w] for w in ("*|all but largest","cells|*|rare","*|smallest","*|rightmost","*|not full box") if w in fits[i]),27+q.randrange(37))
def noisy(p): return lambda i: lot(i) if q.random()<p else 27+q.randrange(37)

BYFORM=True; F_L=[z for z in REAL if "=" not in z]; FC=lambda w,z:99 if w=="a colour" else 100+F_L.index(z); BACK={99:("a colour",None),**{100+k:(word(z),z) for k,z in enumerate(F_L)}}
def lotf(i): f=[z for z in G["fit"][i] if word(z) not in LONE and "=" not in z and z in P3["choices"]]; return FC(word(z:=q.choice(f)),z) if f else 99 if any("=" in z for z in G["fit"][i]) else FC("",next(z for z in G["fit"][i] if z in F_L))
def firstf(i): f=[z for z in REAL if z in G["fit"][i] and word(z) not in LONE and "=" not in z and z in P3["choices"]]; return FC(word(f[0]),f[0]) if f else 99 if any("=" in z for z in G["fit"][i]) else FC("",next(z for z in G["fit"][i] if z in F_L))
for name,real in (("a code a FORM, one of its forms by lot",lotf),("a code a FORM, its first in the library",firstf)):
    carried_out=plant(real); o=third(True); v=verdict3({"third":o,"limits":{"the first gate's four":"GO"}}); b=o["(b) held real tasks"]
    print("==",name); print("   (b)" if 0 else "   (b)",{k:x["same first code"] for k,x in b["tasks that no colour names"].items()},"| (c)",o["(c) one fixed first code a practised word, new pictures"]["right in one of the word's forms, mean"],"| reads the practised code",b["reads the code its word's practised tasks use"],""); [print("  ",k,":",x) for k,x in v.items()]
