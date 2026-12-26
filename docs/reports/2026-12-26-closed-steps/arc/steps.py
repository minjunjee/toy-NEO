"""The two closed steps on the network that runs today, written beside it (from ../../design1/arc/steps.py; two places in place of three).
    codes     the demonstrations are read as ever; two new places (which | do) read their mean end state: (B, 384) -> (B, 2, 32) -> a code of the place's own 256 -> (B, 384) for the lookup
    step 1    [START, one end token a demonstration = the first code, the picture, SEP], the 28 layer applications once, every cell of the picture gives one number -> marked or not
    step 2    the same tokens over the state, the end tokens = the second code, a marked cell has one learned vector added; every cell gives ten numbers -> its new colour
    guess     training only: starts as what the fixed rule says (log odds +5 / -5) and has a learned correction, read from the asked pair with its answer"""
import torch, torch.nn as nn, torch.nn.functional as F
W, S, BOOK, K = 384, 32, 256, 2
class Steps(nn.Module):
    def __init__(s, m):
        super().__init__(); p = m.program; at = [1, 0]
        s.read, s.write = nn.Parameter(p.read.detach().float()[at].clone()), nn.Parameter(p.write.detach().float()[at].clone())
        s.codes = nn.Parameter(F.normalize(torch.randn(K, BOOK, S), dim=-1)); s.register_buffer("centre", torch.zeros(K, S)); s.register_buffer("use", torch.full((K, BOOK), 1.0 / BOOK)); s.seen = 0
        s.ink = nn.Parameter(torch.randn(W) * .02); s.mark, s.guess, s.cell = nn.Linear(W, 1), nn.Linear(W, 1), nn.Linear(W, 10)
        for l in (s.mark, s.guess, s.cell): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
        s.copy = nn.Parameter(torch.tensor(3.0))
    def vectors(s, ends, task, B):
        with torch.autocast("cuda", enabled=False):
            raw = torch.einsum("pw,kws->pks", F.rms_norm(ends.float(), (W,)), s.read); raw = raw.new_zeros(B, K, S).index_add_(0, task, raw) / torch.bincount(task, minlength=B)[:, None, None]
            if s.training:
                with torch.no_grad(): s.centre.copy_(raw.mean(0) if not s.seen else .97 * s.centre + .03 * raw.mean(0)); s.seen += 1
            return F.normalize(raw - s.centre, dim=-1)
    def nearest(s, v): return torch.einsum("bks,kns->bkn", v.detach(), F.normalize(s.codes, dim=-1)).argmax(-1)
    def settle(s, v, h):
        n = torch.stack([F.normalize(s.codes[k], dim=-1)[h[:, k]] for k in range(K)], 1)
        return v + (n - v).detach(), ((n - v.detach()).square().mean() + .25 * (n.detach() - v).square().mean()) * S
    def pinned(s, e, step):
        with torch.autocast("cuda", enabled=False): return F.rms_norm(e[:, step] @ s.write[step], (W,))
    @torch.no_grad()
    def after(s, v, h, move=True):
        for k in range(K):
            s.use[k].mul_(.97).add_(torch.bincount(h[:, k], minlength=BOOK).float() / len(h), alpha=.03)
            if not move: continue
            dead = (s.use[k] < .1 / BOOK).nonzero().flatten(); far = (1 - (v[:, k] @ F.normalize(s.codes[k], dim=-1).T).amax(1)).clamp(min=1e-6)
            if len(dead): pick = torch.multinomial(far, min(len(dead), len(far), 8)); s.codes.data[k, dead[:len(pick)]] = v[pick, k]; s.use[k, dead[:len(pick)]] = 1 / BOOK

def through(m, ids, embeds, pos, cu, sep, B, layout=None, pairs=None, pin=None):
    """the 28 layer applications of the network. pairs: (rows, pair_cu, pair_max) reads every pair alone; pin: (rows, vectors) the codes in the end tokens. -> final states, normalised"""
    from group_attention import role_positions
    n = (cu[1:] - cu[:-1]).long(); T = len(ids); z = torch.repeat_interleave(pos[cu[:-1].long() + sep.long(), 2], n, output_size=T); p = role_positions(pos, z); tab = m.blocks[0].attention.rope.tables(p)
    h, tr, er, dr = m._prepare_input_streams(embeds, example_embeds=torch.zeros_like(embeds), dihedral_embeds=None); h = m.embedding_dropout(h)
    if pairs: rows, pcu, pmax = pairs; h, tr, er, p = h[rows], tr[rows], er[rows], p[rows]; tab = (tab[0][rows], tab[1][rows]); cu, mx, lay = pcu, pmax, None
    else: mx = int(n.max()); lay = m._build_packed_prefix_lm_layout(cu_seqlens=cu, total_tokens=T, prefix_lengths=sep + 1, input_ids=ids, precomputed=layout)
    pre = None
    for i, l in enumerate(m.layer_schedule):
        h, pre = m._loop_input(h, pre, i); before = h
        h = m.blocks[l](h, token_input_residual=tr, example_input_residual=er, dihedral_input_residual=dr, attention_mask=None, causal_mask=None, pos_xyz=p, sdpa_mask=None, is_causal=False, cu_seqlens=cu, max_seqlen=mx,
                        prefix_lm_layout=lay, rope_tables=tab, value_embed=None, code_pin=pin, **m._loop_block_options(i))
        h = m._loop_gate(before, h, i); h, pre = m._loop_output(h, pre, i)
    return m.norm(h) if not pairs else h
