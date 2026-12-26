"""attention without a card, for checks (as plain_attention of the trial). import after the tree is on the path"""
import torch, torch.nn.functional as F, tinytransformer as tt
def plain_attention(self, queries=None, keys=None, values=None, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None, max_seqlen_k=None, dropout_p=0., is_causal=False):
    out = []; cq, ck = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for a, b, c, d in zip(cq, cq[1:], ck, ck[1:]):
        mask = torch.ones(b - a, d - c, dtype=torch.bool).tril((d - c) - (b - a)) if is_causal else None
        out.append(F.scaled_dot_product_attention(queries[a:b].transpose(0, 1).float(), keys[c:d].transpose(0, 1).float(), values[c:d].transpose(0, 1).float(), attn_mask=mask).transpose(0, 1))
    return torch.cat(out).to(queries.dtype)
tt.MultiHeadSelfAttention._apply_varlen_flash_attention = plain_attention; tt.TinyTransformer._has_varlen_flash_attention = lambda self: True
