"""The program alone, on the CPU: the colour handed over under a table, in both directions, for all ten colours and none; the gradient against finite differences."""
import sys, random
sys.path.insert(0, sys.argv[1] + "/src")
import torch, torch.nn.functional as F
import neo_program as N
torch.set_num_threads(4); torch.manual_seed(0); rng = random.Random(0)
W, S = 48, 6
p = N.Program(W, S, 32, 8, price=0.001).eval()
colours = torch.randn(10, W) * 0.3
unit = F.rms_norm(colours, (W,))
def by_hand(states, names):
    """what the executor must read, worked out one place at a time; names: the colour of the QUESTION's view or 10"""
    s = states / states.pow(2).mean(-1, keepdim=True).sqrt(); out = []
    for i in range(len(states)):
        rows = [p.blank]
        for t in range(S):
            v = F.normalize(s[i] @ p.read[t] - p.centre[t], dim=0); k = int((F.normalize(p.codes, dim=-1) @ v).argmax())
            r = F.normalize(p.codes, dim=-1)[k] @ p.write
            rows.append(r + unit[names[i][t]] if names[i][t] < 10 else r)
        out.append(torch.stack([r / r.pow(2).mean().sqrt() for r in rows]))
    return torch.stack(out)
# 1. force every name; the pair's name is table[c], the executor must read c
worst = 0.0; done = set(); real = p.pick
with torch.no_grad():
    for trial in range(40):
        table = rng.sample(range(10), 10) + [10]; inverse = [table.index(c) for c in range(11)]
        assert trial or inverse != table
        states = torch.randn(11, W); said = torch.tensor([[(i + t) % 11 for t in range(S)] for i in range(11)])
        def forced(st, co): h = F.one_hot(said, 11).float(); return h, h, said
        p.pick = forced
        read, _, _, _, picked = p(states, None, colours, torch.tensor([table] * 11))
        want = by_hand(states, [[inverse[int(c)] for c in row] for row in said]); wrong = by_hand(states, [[table[int(c)] for c in row] for row in said])
        worst = max(worst, float((read - want).abs().max())); assert float((read - wrong).abs().max()) > 0.1
        assert torch.equal(picked, said)
        done |= {(int(c), inverse[int(c)]) for c in said.flatten()}
        same = p(states, None, colours, None)[0]; worst = max(worst, float((same - by_hand(states, said.tolist())).abs().max()))
p.pick = real
print(f"1. handed over = the question's name of the colour, worst difference {worst:.1e}; {len(done)} of the 101 couples (name in the pair, name in the question) tried, none always none: {all((a == 10) == (b == 10) for a, b in done)}")
# 2. the pick: hard, and the gradient that of the softmax. The function whose true gradient the straight-through one is: hard choice + (soft(x) - soft(x0))
p = p.double(); p.price = 0.3; colours = colours.double()                    # a large price, so that its gradient is seen
assert p.ask.dtype == torch.float32                                      # Program keeps its own precision; so it is cast by hand
for n, q in list(p.named_parameters()): q.data = q.data.to(torch.float64)
for n, q in list(p.named_buffers()): q.data = q.data.to(torch.float64) if q.is_floating_point() else q.data
F64 = torch.float64
class Double:                                                            # .float() inside the module would cut the finite differences to single precision
    def __enter__(self): self.was = torch.Tensor.float; torch.Tensor.float = lambda t: t.to(F64)
    def __exit__(self, *a): torch.Tensor.float = self.was
with Double():
    x0 = torch.randn(5, W, dtype=F64); tables = torch.tensor([rng.sample(range(10), 10) + [10] for _ in range(5)]); aim = torch.randn(5, 1 + S, W, dtype=F64)
    def soft_of(x, col, ask, key, none):
        s = F.rms_norm(x, (W,)); co = F.rms_norm(col, (W,))
        q = F.normalize(torch.einsum("pw,swc->psc", s, ask), dim=-1); k = F.normalize(torch.cat((co @ key, none)), dim=-1)
        return (5.0 * torch.einsum("psc,kc->psk", q, k)).softmax(-1)
    base = [x0, colours, p.ask.data.clone(), p.key.data.clone(), p.none.data.clone()]
    soft0 = soft_of(*base); hard0 = F.one_hot(soft0.argmax(-1), 11).double()
    sx = F.rms_norm(x0, (W,)); v0 = F.normalize(torch.einsum("pw,swc->psc", sx, p.read) - p.centre, dim=-1); cb = F.normalize(p.codes, dim=-1); near0 = cb[(v0 @ cb.t()).argmax(-1)]
    def surrogate(x, col, ask, key, none):
        soft = soft_of(x, col, ask, key, none); named = hard0 + soft - soft0
        moved = torch.stack([torch.stack([named[i][:, tables[i][c]] for c in range(11)], -1) for i in range(5)])       # question's c <- pair's table[c]
        v = F.normalize(torch.einsum("pw,swc->psc", F.rms_norm(x, (W,)), p.read) - p.centre, dim=-1)
        step = (near0 + v - v0) @ p.write + moved[..., :10] @ F.rms_norm(col, (W,))
        read = F.rms_norm(torch.cat((p.blank.expand(5, 1, W), step), 1), (W,))
        code = ((near0 - v0.detach()) ** 2).mean((1, 2)) + 0.25 * ((near0 - v) ** 2).mean((1, 2))
        return (read * aim).sum() + (code + 0.3 * (1 - soft[..., 10]).mean(1)).mean()
    leaves = [b.clone().requires_grad_() for b in (x0, colours)]
    read, loss, _, _, picked = p(leaves[0], None, leaves[1], tables); ((read * aim).sum() + loss).backward()
    assert torch.equal(picked, soft0.argmax(-1))
    grads = [leaves[0].grad, leaves[1].grad, p.ask.grad, p.key.grad, p.none.grad]
    assert abs(float(((read * aim).sum() + loss).detach() - surrogate(*base))) < 1e-9
    for name, i in zip(("end states", "colour embeddings", "ask", "key", "none"), range(5)):
        gaps = []
        for _ in range(40):
            d = torch.randn_like(base[i]); d /= d.norm(); up, down = list(base), list(base); up[i], down[i] = base[i] + 1e-5 * d, base[i] - 1e-5 * d
            num = float(surrogate(*up) - surrogate(*down)) / 2e-5; ana = float((grads[i] * d).sum()); gaps.append(abs(num - ana) / max(abs(num), abs(ana), 1e-9))
        print(f"2. {name}: finite differences against backward, worst relative gap over 40 directions {max(gaps):.1e} (gradient length {float(grads[i].norm()):.2e})")
