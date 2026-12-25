"""The network, its batches and the exam. Used by trial.py (training) and measure.py.   GPU 2 alone, at most GIB GiB."""
import json, os, pickle, sys, time
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); E = "/data/minjun_dev/toy-NEO/arc/external"; RUN = "neo_on_arc_base_spliced_off_bank_all6_s42"; RUNS = "/data/minjun_dev/toy-NEO/runs_mdlarc"; START = f"{RUNS}/{RUN.replace('_', '-')}-d384-e330/pretrain/tiny.pt"
os.environ.update(json.load(open(f"{E}/mdl_work/{RUN}/specs/neo/{RUN}.environment.json")), CUDA_VISIBLE_DEVICES="GPU-37da427c-e23c-7d0f-9283-075083ce9ac9", MDLARC_NEO_PARTS="list", MDLARC_NEO_PARTS_SHARE="0.14", MDLARC_NEO_TWO_GRIDS="24")
sys.path[:0] = [E + "/mdlARC_neo_parts/src"]
import numpy as np, torch; torch.set_num_threads(4)
import common
from common import EMPTY_TOKEN_ID as EMPTY, compute_positions_3d, encode_context, packed_prefix_layout_for_batch
GIB = float(os.environ.get("GIB", 13.4))

def load(path, dropout=None):
    import build, tinytransformer as tt
    torch.cuda.set_per_process_memory_fraction(GIB / (torch.cuda.get_device_properties(0).total_memory / 2**30)); torch.backends.cuda.matmul.allow_tf32 = True
    c = torch.load(path, map_location="cpu", weights_only=False)
    c["config"]["vocab_size"] = 15; st = {k: v.float() if v.is_floating_point() else v for k, v in c["model_state"].items()}
    for k in [k for k, v in st.items() if v.dim() == 2 and v.size(0) == 14 and ("token_embedding" in k or "lm_head" in k)]: st[k] = torch.cat((st[k], st[k][:10].mean(0, keepdim=True)))      # the row of 'empty', a token the finished run did not have
    torch.manual_seed(0); m = tt.TinyTransformer(build.build_checkpoint_config(c)); m.load_state_dict(st); return m.cuda(), c

def ask(demos, pair, way=0, colours=None): t, s = encode_context(demos, pair, way, colours); return dict(tokens=t, sep=s, places=compute_positions_3d(t[None])[0])
def pack(qs):
    """on the CPU, with the lists of the attention, as the training's own loader does it"""
    n = torch.tensor([len(q["tokens"]) for q in qs], dtype=torch.int32); cu = torch.zeros(len(qs) + 1, dtype=torch.int32); cu[1:] = torch.cumsum(n, 0); ids = torch.cat([q["tokens"] for q in qs]); sep = torch.tensor([q["sep"] for q in qs], dtype=torch.int32)
    lay = packed_prefix_layout_for_batch(ids, cu, sep, "pair_group")
    return dict(input_ids=ids, example_ids=torch.zeros(len(qs), dtype=torch.long), sep_indices=sep, cu_seqlens=cu, positions_3d=torch.cat([q["places"] for q in qs]), max_seqlen=int(n.max()), prefix_layout=lay)
def gpu(b):
    """every tensor of the batch in one piece a type, so that the card is not asked fifty times"""
    walk = lambda v, f: {k: walk(x, f) for k, x in v.items()} if isinstance(v, dict) else f(v) if torch.is_tensor(v) else v  # noqa: E731
    by = {}; walk(b, lambda v: by.setdefault(v.dtype, []).append(v.reshape(-1))); big = {t: torch.cat(v).cuda(non_blocking=True) for t, v in by.items()}; at = dict.fromkeys(by, 0)
    def one(v): a = at[v.dtype]; at[v.dtype] += v.numel(); return big[v.dtype][a: a + v.numel()].view(v.shape)
    return walk(b, one)
amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731

class Exam:
    def __init__(self, m, cap=40000): self.m, self.cap = m, cap
    def batches(self, qs):
        t = [[]]
        for q in sorted(qs, key=lambda q: len(q["tokens"])):
            if t[-1] and sum(len(x["tokens"]) for x in t[-1]) + len(q["tokens"]) > self.cap: t.append([])
            t[-1].append(q)
        return [x for x in t if x]
    def forward(self, qs):
        b = pack(qs)
        with torch.no_grad(), amp(): return self.m(**gpu(b), compute_mtp_loss=False), b["cu_seqlens"].tolist()
    def right(self, todo):
        """(shown pairs, full pair) -> is the most likely answer, token for token, the true one"""
        qs = [dict(ask(*t), at=i) for i, t in enumerate(todo)]; out = [None] * len(todo)
        for t in self.batches(qs):
            r, cu = self.forward(t); best = r["logits"].argmax(-1).cpu()
            for q, l in zip(t, cu): out[q["at"]] = bool((best[l + q["sep"]: l + len(q["tokens"]) - 1] == q["tokens"][q["sep"] + 1:]).all())
        return out
    def marks(self, todo, true=None):
        """(shown pairs, pair without the marking, the picture) -> the marking; every cell is 'empty' or the picture's own colour. With `true` (the markings) only: is it exactly that one? One pass instead of many."""
        qs = []
        for i, (demos, pair, x) in enumerate(todo):
            q = dict(ask(demos, dict(pair, output=[[EMPTY] * len(x[0]) for _ in x])), at=i); a = q["tokens"][q["sep"] + 1:]; q["cell"] = a == EMPTY; own = torch.zeros_like(a); own[q["cell"]] = torch.tensor([v for r in x for v in r]); q["own"] = own
            if true is not None: g = a.clone(); g[q["cell"]] = torch.tensor([v for r in true[i] for v in r]); q["goal"] = g; q["tokens"] = torch.cat((q["tokens"][: q["sep"] + 1], g))
            qs.append(q)
        left, out = qs, [None] * len(todo)
        for _ in range(200):
            again = []
            for t in self.batches(left):
                r, cu = self.forward(t); z = r["logits"]; at = torch.cat([torch.arange(l + q["sep"], l + len(q["tokens"]) - 1) for q, l in zip(t, cu)]).cuda(); s = z.index_select(0, at).float(); own = torch.cat([q["own"] for q in t]).cuda()
                new = torch.where(s.gather(1, own[:, None])[:, 0] > s[:, EMPTY], own, torch.full_like(own, EMPTY)).cpu(); k = 0
                for q in t:
                    a = q["tokens"][q["sep"] + 1:]; n = torch.where(q["cell"], new[k: k + len(a)], a); k += len(a)
                    if true is not None: out[q["at"]] = bool(torch.equal(n, q["goal"]))
                    elif not torch.equal(n, a): q["tokens"] = torch.cat((q["tokens"][: q["sep"] + 1], n)); again.append(q)
            if true is not None: return out
            left = again
            if not left: break
        for q in qs: x = todo[q["at"]][2]; v = q["tokens"][q["sep"] + 1:][q["cell"]].tolist(); w = len(x[0]); out[q["at"]] = [v[i: i + w] for i in range(0, len(v), w)]
        return out

rng_ = np.random.default_rng(0)
def rate(v, units, many=4000):
    """[right, asked, %, 95% interval when the halves (or joinings) are drawn again, how many of them, mean of the halves' own shares %]"""
    names = sorted(set(map(str, units))); units = list(map(str, units)); by = [np.array([float(x) for x, u in zip(v, units) if u == n]) for n in names]
    if not by: return None
    s, n = np.array([b.sum() for b in by]), np.array([len(b) for b in by]); i = rng_.integers(len(by), size=(many, len(by))); got = s[i].sum(1) / n[i].sum(1)
    return [int(s.sum()), int(n.sum()), round(100 * float(s.sum() / n.sum()), 1), [round(100 * float(np.quantile(got, q)), 1) for q in (.025, .975)], len(by), round(100 * float((s / n).mean()), 1)]
bare = lambda p: {k: v for k, v in p.items() if k != "output"}  # noqa: E731
def halves_alone(ex, X, parts):
    """the two halves alone on the exam; {part: {form: (right, class)}}"""
    out = {}
    for a in parts:
        c, b = X[a, "choice"], X[a, "act"]; out[a] = dict(choice=(ex.marks([(q["shown"], bare(q["asked"]), q["asked"]["input"]) for q in c], [q["asked"]["output"] for q in c]), [q["cls"] for q in c]), act=(ex.right([(q["shown"], q["asked"]) for q in b]), [q["cls"] for q in b]))
    return out
