"""tests_cpu.py <gate | gate2>   Processor. `gate` writes down what arm half of gate.py starts from and is asked; `gate2` compares, and looks at the renaming. -> logs/start_of_half.pkl, removed by hand"""
import sys, os, pickle; WHO = sys.argv[1]; H = os.path.dirname(os.path.abspath(__file__)); FILE = H + "/logs/start_of_half.pkl"; os.environ["SMOKE"] = "cpu"
def head(p): t = open(p).read(); return compile(t[:t.rindex('if __name__ == "__main__":')], p, "exec")
if WHO == "gate": F_ = H + "/../../final/arc"; sys.argv = ["gate.py", "half", "1", "3000"]; __file__ = F_ + "/gate.py"; exec(head(__file__))
else: ARM_ = sys.argv[2]; sys.argv = ["gate2.py", ARM_, "1", "3000"]; __file__ = H + "/gate2.py"; exec(head(__file__))
from common import END_PAIR_TOKEN_ID as END, IO_SEPARATOR_TOKEN_ID as IO
TASKS = 24
def questions(n=40):
    """what the loader itself puts into the queue: a call of batch() beside it did not show that the loader of the second gate pasted nothing (26 December)"""
    class Got(list):
        def put(s, x, timeout=None): s.append(pickle.loads(x))
        def is_set(s): return len(s) >= n
    q = Got(); loader(100, q, q); return list(q)
def flat(b, p=""):
    for k, v in b.items():
        if isinstance(v, dict): yield from flat(v, p + k + ".")
        elif torch.is_tensor(v): yield p + k, v
build_all(); start = {**{"m." + k: v.clone() for k, v in m.state_dict().items()}, **{"s." + k: v.clone() for k, v in s.state_dict().items()}}; B = questions()
if WHO == "gate": pickle.dump((start, B), open(FILE, "wb")); print("written", len(start), "tensors,", len(B), "batches"); sys.exit()
old, OB = pickle.load(open(FILE, "rb")); new = sorted(set(start) - set(old)); diff = [k for k in old if not torch.equal(old[k], start[k])]
print(ARM_, "| start: tensors of the first gate's arm half", len(old), "of these different", diff, "| new", new)
had = [[int((torch.zeros(len(b["many"])).index_add_(0, torch.repeat_interleave(torch.arange(len(b["many"])), b["many"]), b["put"].float()) > 0).sum()) for b in Z] for Z in (OB, B)]; assert had[0] == had[1] and min(had[1]) > 0; print("questions with a pasted thing", sum(had[1]), "of", sum(len(b["many"]) for b in B), "in both")
# the questions: only the demonstrations' colours may differ from the first gate's
moved = set(); cells = [0, 0, 0]; kept = 0; perm = True
for a, b in zip(OB, B):
    A, C = dict(flat(a)), dict(flat(b)); assert set(C) - set(A) == {"table"}; T = b["table"]
    for k in A:
        if not torch.equal(A[k], C[k]): moved.add(k)
    row = b["bare"]["prefix_layout"]["code_once_plan"]["exec_rows"]; assert torch.equal(a["bare"]["input_ids"][row], b["bare"]["input_ids"][row]), "a step would see a renamed demonstration"
    perm &= all(sorted(t.tolist()) == list(range(11)) and t[10] == 10 for t in T)
    for name in ("alone", "half"):                                                # every token of the demonstrations, translated back, is the first gate's; the asked pairs are untouched
        ids, was = b[name]["input_ids"], a[name]["input_ids"]; cu = b[name]["cu_seqlens"].tolist()
        for i, (x, y) in enumerate(zip(cu, cu[1:])):
            p, q = ids[x:y], was[x:y]; t = T[i]; n = int(b["asks"][i]) if name == "alone" else 0
            pl = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), (q == END).long()[:-1])), 0); demo = pl < int((q == END).sum()) - n; col = q < 10
            assert (p[~col] == q[~col]).all() and (p[col & ~demo] == q[col & ~demo]).all(); d = col & demo; assert (p[d] == t[q[d]]).all(); back = torch.argsort(t); assert (back[p[d]] == q[d]).all(); cells[0] += int(d.sum()); cells[1] += int((p[d] != q[d]).sum()); cells[2] += int((col & ~demo).sum())
    kept += int((T[:, :10] == torch.arange(10)).sum())
print("questions: fields that differ from the first gate's:", sorted(moved), "| every table a permutation with none in place:", perm, "| demonstration cells", cells[0], "renamed", round(cells[1] / cells[0], 3), "| asked cells untouched", cells[2], "| colours that keep their name", round(kept / (10 * 24 * len(B)), 3))
# marks: in a half the marked things are exactly the cells that the renamed picture shows there, on the renamed ground
r = random.Random(100); n = 0
for b in B[:10]:
    ids = b["half"]["input_ids"]; cu = b["half"]["cu_seqlens"].tolist(); al = b["alone"]["input_ids"]; ca = b["alone"]["cu_seqlens"].tolist()
    for i in range(len(b["asks"])):
        h, a = ids[cu[i]:cu[i + 1]], al[ca[i]:ca[i + 1]]; e = [-1] + (h == END).nonzero().flatten().tolist(); f = [-1] + (a == END).nonzero().flatten().tolist()
        for j in range(len(e) - 1):
            part = lambda v, g: (lambda w: (w[:(w == IO).nonzero()[0, 0]], w[(w == IO).nonzero()[0, 0] + 1:]))(v[g[j] + 1:g[j + 1]])  # noqa: E731
            (hx, hm), (ax, ay) = part(h, e), part(a, f); hx, hm, ax = (v[v < 10] for v in (hx, hm, ax)); assert torch.equal(hx, ax); keep = hm == hx; assert (hm[~keep] == hx.bincount(minlength=10).max(0).indices).all() or len(hm[~keep].unique()) == 1; assert len(hm[~keep].unique()) <= 1; n += 1
print("halves whose picture is the demonstration's and whose rest is one ground colour:", n)
# the named colour goes through the table: what a place names in the demonstrations' naming becomes the question's name
s.train(); torch.manual_seed(5); st = torch.randn(24, K, 384); T = B[0]["table"]; s.usual.zero_(); one = s.names(st, torch.arange(11).expand(24, -1)); s.usual.zero_(); two = s.names(st, T); s.usual.zero_(); a, c = (torch.cat((v, 1 - v.sum(-1, keepdim=True)), -1).argmax(-1) for v in (one, two)); print("translation: demonstrations' name = table[question's name] in", int((T.gather(1, c) == a).sum()), "of", a.numel(), "| none stays none", bool(((a == 10) == (c == 10)).all()))
