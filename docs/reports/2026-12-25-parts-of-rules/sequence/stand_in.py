"""The varlen attention kernel on the CPU: every segment by itself through scaled_dot_product_attention. With causal, query i of a segment reads the keys up to (keys - queries + i), as FlashAttention does."""
import torch, torch.nn.functional as F
def varlen(self, queries, keys, values, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p, is_causal):
    out = []
    cq, ck = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    assert len(cq) == len(ck) and cq[-1] == len(queries) and ck[-1] == len(keys) == len(values)
    for a, b, c, d in zip(cq, cq[1:], ck, ck[1:]):
        if a == b: continue
        q, k, v = (x.transpose(0, 1)[None] for x in (queries[a:b], keys[c:d], values[c:d])); mask = None
        assert b - a <= max_seqlen_q and d - c <= max_seqlen_k
        if is_causal: mask = torch.arange(d - c)[None, :] <= (torch.arange(b - a)[:, None] + (d - c) - (b - a))
        out.append(F.scaled_dot_product_attention(q, k, v, attn_mask=mask)[0].transpose(0, 1))
    return torch.cat(out)
def install(tt, model):
    tt.MultiHeadSelfAttention._apply_varlen_flash_attention = varlen
    model._has_varlen_flash_attention = lambda: True
