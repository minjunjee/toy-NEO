"""Question 3 with libraries drawn again at the same settings (8 readings, 60 tries; draws 6 and 7), beside the reported draw (5), the 24 readings and NEO's second seed."""
exec(open(__file__.replace('q3_draws','q3')).read().split("print({k:len(v)")[0])
for d in (6,7):
    for n,r in (('vec','vectors_s42'),('neo42','s42')):
        f=S/f'check/results/draw{d}/one_new_step-{N}{r}-questions.json'
        if f.exists(): Q[f'{n} draw {d}']=json.loads(f.read_text())
D={k:cells(v) for k,v in Q.items()}
for k,d in D.items(): print(f'{k:14}',round(m(d),1),ci(boot([d])[0]),len(d),'grids | exchange, turn, bank:',[round(m(cells(Q[k],lambda q:q['kind']==kd)),1) for kd in ('exchange','turn 2,4,5','bank')],'| exchanges the library has, of 30:',sum(bool(q['owned']) for q in Q[k] if q['sort']=='rule and operation' and q['kind']=='exchange' and q.get('found') and any(q['ways']['rest alone'])))
def pair(a,b,name):
    x,y=boot([a,b]); c=ci(y-x); d=m(b)-m(a); mark='SHARE' if d<=-10 and c[1]<0 else 'no share' if c[1]>=0 else 'not decided'; print(f'{name:46} {d:+.1f} {c} {mark}')
def common(*ds): k=set.intersection(*map(set,ds)); return [{i:d[i] for i in k} for d in ds]
for a in [k for k in Q if k.startswith('neo')]:
    for b in [k for k in Q if k.startswith('vec')]: pair(D[a],D[b],f'{a} -> {b}'); pair(*common(D[a],D[b]),f'      on the grids both were asked')
for a,b in [('vec','vec draw 6'),('vec','vec draw 7'),('vec','vec p24'),('neo42','neo42 draw 6'),('neo42','neo42 p24'),('neo42','neo43')]:
    if b in D: pair(D[a],D[b],f'repeat: {a} -> {b}')
v=[k for k in ('vec','vec draw 6','vec draw 7') if k in D]; n=[k for k in ('neo42','neo42 draw 6') if k in D]
if len(v)>1:
    x=boot([D[k] for k in v+n+['neo43']]); V=np.mean(x[:len(v)],0); A=np.mean(x[len(v):-1],0); mv=np.mean([m(D[k]) for k in v]); mn=np.mean([m(D[k]) for k in n]); W=(A+x[-1])/2; mw=(mn+m(D['neo43']))/2
    print('mean of the draws at 8 readings: no codebook',round(mv,1),v,'| NEO s42',round(mn,1),n,'| difference',round(mv-mn,1),ci(V-A),'| both NEO seeds',round(mw,1),'difference',round(mv-mw,1),ci(V-W),'| against s43 alone',round(mv-m(D['neo43']),1),ci(V-x[-1]))
