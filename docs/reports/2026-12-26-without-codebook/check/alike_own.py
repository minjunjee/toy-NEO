import re, numpy as np
from pathlib import Path
S=Path(__file__).resolve().parents[1]
for r in ('s42','vectors_s42'):
    Z=np.load(S/f'results/pool-{r}.npz'); V=Z['vectors'].reshape(len(Z['vectors']),-1)/6**.5; O=Z['op']; o=np.unique(O,return_inverse=True)[1]; k=np.unique([re.sub(r"\b\d\)$|=\d","#",x) for x in O],return_inverse=True)[1]
    K=V@V.T; iu=np.triu_indices(len(V),1); same=(o[:,None]==o[None])[iu]; kind=(k[:,None]==k[None])[iu]; a=K[iu]
    print(r,'vectors before the codebook' if r=='s42' else 'vectors','| two readings of one operation',a[same].mean().round(3),'| two operations',a[~same].mean().round(3),'| two operations of one kind (my own grouping: colour left open)',a[~same&kind].mean().round(3),end=' ')
    np.fill_diagonal(K,-9); print('| most alike other reading is the same operation %',round(100*(o[K.argmax(1)]==o).mean(),1))
