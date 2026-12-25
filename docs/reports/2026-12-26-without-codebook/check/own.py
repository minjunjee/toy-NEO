"""My own reader, runner and decoder of a trained run; of the tools only mdl_model.load is used (it loads the checkpoint into the run's own network). run.sh sets the run's switches."""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,'/home/minjun_dev/toy-NEO/scripts/arc'); import mdl_model
D=Path('/data/minjun_dev/toy-NEO')
class Own:
    def __init__(s,run,most=30000):
        s.t0=time.time(); torch.cuda.set_per_process_memory_fraction(float(os.environ.get('MEMORY','0.03'))); s.most=most
        s.c,s.m,saved=mdl_model.load(D/'arc/external/mdl_work'/run/'src',D/'runs_mdlarc'/f"{run.replace('_','-')}-d384-e330/pretrain/tiny.pt"); assert saved['epoch']==330
        p=s.m.program; s.W=p.write.detach().float().cpu(); s.blank=p.blank.detach().float().cpu(); s.centre=p.centre.detach().float().cpu(); s.width=p.width; s.many=p.at_once; assert s.many and s.W.ndim==3
        s.book=torch.nn.functional.normalize(p.codes.detach().float(),dim=-1).cpu() if p.entries else None; s.native=s.m._programmer_codes; s.gave=None
    def vectors(s,program):                       # six numbers of a codebook, or six vectors already
        v=np.asarray(program); return s.book[torch.as_tensor(v)] if v.dtype.kind in 'iu' else torch.as_tensor(v).float()
    def reads(s,v):                               # what the executor sees of (k,6,32): the blank, then the sum over places of vector times matrix, at one length
        row=sum(v[:,i]@s.W[i] for i in range(v.shape[1])); rms=lambda a:a/a.pow(2).mean(-1,keepdim=True).add(torch.finfo(torch.float32).eps).sqrt()
        return torch.cat([rms(s.blank)[None,None].expand(len(v),1,-1),rms(row)[:,None].expand(-1,s.many,-1)],1)
    def forward(s,seqs,seps,places,programs):
        ends=np.cumsum([0]+[len(q) for q in seqs]).tolist(); s.m._programmer_codes=s.native if programs is None else (lambda *a,**k:(torch.cat(programs).cuda(),{}))
        with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
            return s.m(input_ids=torch.cat(seqs).cuda(),example_ids=torch.zeros(len(seqs),dtype=torch.long).cuda(),sep_indices=torch.tensor(seps,dtype=torch.int32).cuda(),positions_3d=torch.cat(places).cuda(),cu_seqlens=torch.tensor(ends,dtype=torch.int32).cuda(),max_seqlen=max(map(len,seqs)),compute_mtp_loss=False),ends
    def batches(s,size):
        out=[[]]; n=0
        for i in sorted(range(len(size)),key=lambda i:size[i]):
            if out[-1] and n+size[i]>s.most: out.append([]); n=0
            out[-1].append(i); n+=size[i]
        return out if out[0] else []
    def read(s,pairs):
        """(n,6,32): the vectors of every pair read alone; for a codebook the numbers (n,6) as well"""
        q=[s.c.encode_context([{'input':x,'output':y}],{'input':[[0]],'output':[[1]]}) for x,y in pairs]; out=[None]*len(q)
        for b in s.batches([len(t) for t,_ in q]):
            r,_=s.forward([q[i][0] for i in b],[q[i][1] for i in b],[s.c.compute_positions_3d(q[i][0][None])[0] for i in b],None); raw=r['code_raw'].float().cpu()-s.centre
            for i,v in zip(b,raw/raw.norm(dim=-1,keepdim=True)): out[i]=v.numpy()
        v=np.stack(out); return v,(np.argmax(v@s.book.numpy().T,-1) if s.book is not None else None)
    def write(s,items,drafts=None):
        """items: (grid, program (6,) (6,32) (k,6) or (k,6,32), where its k pairs ended or None) -> the grid written greedily, token by token: a draft is only kept as far as it is what the network says itself; None if it is no grid"""
        c=s.c; END,NL=c.END_PAIR_TOKEN_ID,c.NEXT_LINE_TOKEN_ID; J=[]
        for n_,(g,p,ends) in enumerate(items):
            guess=drafts[n_] if drafts and drafts[n_] else g
            v=s.vectors(p); v=v if v.ndim==3 else v[None]; t,sep=c.encode_context([{'input':[[0]],'output':[[1]]}]*len(v),{'input':g}); assert sep==len(t)-1
            J.append(dict(t=t,sep=sep,r=s.reads(v),ends=ends,k=len(v),got=[],draft=[int(a) for r in guess for a in (*r,NL)][:-1]+[END],done=False))
        passes=0
        while todo:=[j for j in J if not j['done']]:
            passes+=1
            if passes%10==1: print('     pass',passes,len(todo),'left',round(time.time()-s.t0),'s',flush=True)
            for j in todo:
                d=j['draft']; all_=j['got']+d
                if len(d)<24 and (not d or d[-1]!=END):                    # the draft runs out: go on with the last row again
                    nl=[i for i,a in enumerate(all_) if a==NL]; period=nl[-1]-nl[-2] if len(nl)>1 else 0
                    while period and len(d)<48: d=d+[(j['got']+d)[-period]]
                j['draft']=d[:max(0,930-len(j['got']))]; j['seq']=torch.cat([j['t'],torch.tensor(j['got']+j['draft'],dtype=torch.long)]); pl=c.compute_positions_3d(j['seq'][None])[0]
                if j['ends'] is not None:
                    at=(j['seq'][:j['sep']]==END).nonzero()[:,0][:j['k']]; pl[at,:2]=torch.tensor(j['ends'],dtype=pl.dtype)
                j['pl']=pl
            for b in s.batches([len(j['seq']) for j in todo]):
                b=[todo[i] for i in b]; r,ends=s.forward([j['seq'] for j in b],[j['sep'] for j in b],[j['pl'] for j in b],[j['r'] for j in b]); says=r['logits'].argmax(-1).cpu().numpy(); del r
                for j,a,z in zip(b,ends,ends[1:]):
                    p=says[a+j['sep']:z].tolist(); o=j['got']+j['draft']; n=len(j['got'])       # p[i] is what the network puts at place i of the answer
                    while n<len(o) and p[n]==o[n] and o[n]!=END: n+=1
                    j['got']=o[:n]+[p[n]]; j['draft']=p[n+1:]; j['done']=p[n]==END or len(j['got'])>=930 or s.lost(j['got'],NL)
                    if END in j['draft']: j['draft']=j['draft'][:j['draft'].index(END)+1]
        out=[]
        for j in J:
            rows,row,good=[],[],j['got'][-1]==END
            for a in j['got'][:-1]:
                if a==NL: rows.append(tuple(row)); row=[]
                elif 0<=a<=9: row.append(int(a))
                else: good=False
            if row: rows.append(tuple(row))
            out.append(tuple(rows) if good and rows and rows[0] and len({len(r) for r in rows})==1 and len(rows)<=30 and len(rows[0])<=30 else None)
        return out
    @staticmethod
    def lost(got,NL):
        """Can no grid come of it any more? Two rows of different length, a row or a side over 30: stop here, it counts as no grid"""
        w=[];n=0
        for a in got:
            if a==NL: w.append(n); n=0
            else: n+=1
        return len(set(w))>1 or n>30 or len(w)>=30 and n>0 and len(w)>30 or bool(w) and n>w[0]
    def run(s,jobs,guess=None):
        """jobs: (grid, [(program, ends), ..]) -> the last grid, every grid in between really written. The same step on the same grid is written once"""
        at=[g for g,_ in jobs]
        for k in range(max(len(l) for _,l in jobs)):
            todo=[i for i,(_,l) in enumerate(jobs) if len(l)>k and at[i] is not None]; key={i:(at[i],np.asarray(jobs[i][1][k][0]).tobytes(),str(jobs[i][1][k][1])) for i in todo}; first={v:i for i,v in reversed(list(key.items()))}
            z=dict(zip(first,s.write([(at[i],*jobs[i][1][k]) for i in first.values()],[guess(i,k,at[i]) for i in first.values()] if guess else None)))
            for i in todo: at[i]=z[key[i]]
        return at
tup=lambda g:tuple(tuple(int(a) for a in r) for r in g)

class Hand:
    """the hand-written operations of the bank, by the name that names.py prints"""
    def __init__(h):
        import bank, ops, bank_practice as BP
        h.bank,h.ops,h.b=bank,ops,BP.practice().bank; h.OP={str(x):x for x in h.b.ops}
    def __call__(h,name,g):
        op=h.OP.get(name)
        if op is None: return None
        try: r=h.bank.result(h.ops.View(np.asarray(g,np.int8)),op)
        except Exception: return None
        return None if r is None else tup(r)
def names_of(path):
    """{library number: name of the operation it does best} from names-<run>.json or from the printed log of names.py"""
    text=Path(path).read_text()
    if path.endswith('.json'): return {int(k):v['does'][0][0] for k,v in json.loads(text).items() if v['does']}
    import re; return {int(m[1]):m[2] for l in text.splitlines() if (m:=re.match(r"(\d+) \| (\(.*?\)) \d+/\d+ ;",l))}
