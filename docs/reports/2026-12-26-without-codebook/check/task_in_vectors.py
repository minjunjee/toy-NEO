"""Do the readings carry the task they were read on? 3,428 pairs, up to 8 readings of 431 operations from different tasks."""
import collections, sys
import numpy as np
from pathlib import Path
S=Path(__file__).resolve().parents[1]
for r in ('vectors_s42','s42'):
    f=S/f'results/pool-{r}.npz'
    if not f.exists(): continue
    Z=np.load(f); V=Z['vectors'].reshape(len(Z['vectors']),-1)/6**.5; T=np.unique(Z['task'],return_inverse=True)[1]; O=np.unique(Z['op'],return_inverse=True)[1]; print(r,len(V),'readings',O.max()+1,'operations',T.max()+1,'tasks')
    for name,X in (('vectors',V),):
        C=X-X.mean(0); tot=(C**2).sum()
        def res(X,g): m=np.zeros((g.max()+1,X.shape[1])); np.add.at(m,g,X); n=np.bincount(g); return X-(m/n[:,None])[g]*(n[g]>1)[:,None]*1.0, n[g]>1
        R,ok=res(C,O); print('  spread explained by the operation',round(1-(R**2).sum()/tot,3)); R=R[ok]; t,o=T[ok],O[ok]
        R2,_=res(R,t); share=1-(R2**2).sum()/(R**2).sum(); g=np.random.default_rng(0); perm=[]
        for _ in range(100): R3,_=res(R,g.permutation(t)); perm.append(1-(R3**2).sum()/(R**2).sum())
        print('  of what is left, explained by the source task',round(share,3),'by chance (tasks shuffled)',round(np.mean(perm),3),'+-',round(np.std(perm),4),'| so of the whole spread above chance',round((share-np.mean(perm))*(R**2).sum()/tot,4))
        U=R/np.linalg.norm(R,axis=1,keepdims=True).clip(1e-9); K=U@U.T; same=(t[:,None]==t[None]); other=(o[:,None]!=o[None]); iu=np.triu_indices(len(U),1); a=K[iu]; s=same[iu]&other[iu]; d=~same[iu]&other[iu]; print('  likeness of what is left: same task, other operation',round(a[s].mean(),4),s.sum(),'| other task, other operation',round(a[d].mean(),4))
        np.fill_diagonal(K,-9); K[o[:,None]==o[None]]=-9; nn=K.argmax(1); print('  nearest of what is left (other operation) has the same source task',round((t[nn]==t).mean(),4),'chance',round(np.mean([(t==x).mean() for x in t]),4))
