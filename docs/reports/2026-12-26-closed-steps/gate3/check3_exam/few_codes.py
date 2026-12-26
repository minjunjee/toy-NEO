"""limit (c): how few library codes reach 70 when chosen well (exchange search), a colour counted as its own code; and which words answer for one another"""
import sys, os, random, numpy as np, pickle
sys.argv=["x"]; exec(open("chance.py").read().split('if __name__ == "__main__":')[0].replace('os.path.dirname(os.path.abspath(__file__))','os.getcwd()'))
ws=[w for w in N if w in practised and w!="a colour"]; plain=[z for z,s in enumerate(REAL) if "=" not in s]
A=np.array([ANY[w].mean(0) for w in ws])*100      # words x codes. first 40 tasks a word in the exam
A40=np.array([ANY[w][:40].mean(0) for w in ws])*100
print("tasks a word", {w:len(ANY[w]) for w in ws})
def val(S): return A40[:,S].max(1).mean()
r=random.Random(0)
for k in range(5,14):
    top=None
    for _ in range(30):
        S=r.sample(plain,k); v=val(S); go=True
        while go:
            go=False
            for i in range(k):
                c=[val(S[:i]+[z]+S[i+1:]) if z not in S else -1 for z in plain]; b=int(np.argmax(c))
                if c[b]>v+1e-9: S[i]=plain[b]; v=c[b]; go=True
        if top is None or v>top[0]: top=(v,S)
    v,S=top; a21=(v*len(ws)+100)/(len(ws)+1); code=L[:,S].argmax(1)
    print(k,"codes, 20 words",round(v,1),"| with a colour as one more code, 21 words",round(a21,1),"| words at 70+",int((A40[:,S].max(1)>=70).sum()),"| (b) by likeness",b(code) if False else None,[REAL[z] for z in S] if k in (8,9,10) else "")
W1={w:[z for z in plain if word(REAL[z])==w] for w in dict.fromkeys(word(REAL[z]) for z in plain)}
print("word: right by its own best code | by the best code of ANOTHER word")
for i,w in enumerate(ws):
    o=max(((A40[i,z].max(),v) for v,z in W1.items() if v!=w),key=lambda x:x[0]); print(f"  {w:24s} {A40[i,W1[w]].max():5.1f} | {o[0]:5.1f} {o[1]}")
print("mean by the best code of another word", round(np.mean([max(A40[i,z].max() for v,z in W1.items() if v!=w) for i,w in enumerate(ws)]),1))
