"""The whole network on real carried batches. What may reach what:
 a. another answer, another question's input: the programs stay       b. other demonstrations with the programs held fixed: the logits stay
 c. another table with every place naming none: the logits stay; with places that name colours they move
 d. a place that names a colour the task does not show: finite loss and gradient, the executor reads the colour that is called so
 e. the losses: the total the training puts together again equals the total of the network, with the price at its place"""
import sys, collections
from setup import *
args, (model, dataset, loader, *_ ) = built(sys.argv[1], d_model=96, n_heads=4, d_ff=192, batch_size=8)
import common, neo_program
from tinytransformer import TinyTransformer
torch.cuda.set_per_process_memory_fraction(0.055); torch.manual_seed(3)
model.cuda().eval(); program = model.program
with torch.no_grad():
    for n, p in model.named_parameters():
        if not n.startswith("program."): p.add_(0.05 * torch.randn_like(p))
some = list(epoch(loader, 11, 6)); keys = ("input_ids", "example_ids", "sep_indices", "positions_3d", "cu_seqlens", "max_seqlen", "dihedral_ids", "prefix_layout")
real, handed, held = TinyTransformer._programmer_codes, [], []
def between(self, *a, **k):
    got = (held[0], {"code_raw": None}) if held else real(self, *a, **k); handed.append(got[0].detach()); return got
TinyTransformer._programmer_codes = between
def run(b, ids=None, table=None, grad=False):
    b = dict(b); b["input_ids"] = b["input_ids"] if ids is None else ids
    if table is not None: b["prefix_layout"] = dict(b["prefix_layout"], code_once_plan=dict(b["prefix_layout"]["code_once_plan"], argument_table=table))
    with torch.set_grad_enabled(grad), torch.autocast("cuda", torch.bfloat16): return model(**{k: b[k].cuda() if torch.is_tensor(b[k]) else b[k] for k in keys})
def parts(b):
    demo = torch.zeros(len(b["input_ids"]), dtype=torch.bool); demo[b["prefix_layout"]["code_once_plan"]["demo_rows"]] = True
    row = torch.repeat_interleave(torch.arange(len(b["sep_indices"])), b["cu_seqlens"].diff().long()); at = torch.arange(len(row)) - b["cu_seqlens"][:-1].long()[row]
    colour = b["input_ids"] < 10
    return demo & colour, colour & ~demo & (at < b["sep_indices"].long()[row]), colour & (at > b["sep_indices"].long()[row])
real_pick, count = program.pick, collections.Counter()
for b in some:
    demo, asked, answer = parts(b); ids = b["input_ids"]; handed.clear()
    base = run(b)["logits"]; kept = handed[0]
    for name, where in (("answer", answer), ("question's input", asked)):
        other = ids.clone(); other[where] = (other[where] + 3) % 10; got = run(b, other)["logits"]
        assert torch.equal(handed[-1], kept), name; assert not torch.equal(got, base); count["programs unmoved by another " + name] += 1
    other = ids.clone(); other[demo] = torch.randint(0, 10, (int(demo.sum()),)); run(b, other); assert not torch.equal(handed[-1], kept)
    held.append(kept); got = run(b, other)["logits"]; held.clear(); assert torch.equal(got, base); count["logits unmoved by other demonstrations when the programs are held"] += 1
    T = b["prefix_layout"]["code_once_plan"]["argument_table"]; turned = T[:, [*torch.randperm(10).tolist(), 10]]
    moved = run(b, table=turned)["logits"]; count["logits moved by another table"] += not torch.equal(moved, base)
    def none(s, c): p = torch.full((len(s), 6), 10, device=s.device); h = torch.nn.functional.one_hot(p, 11).float(); return h, h, p
    program.pick = none; one = run(b)["logits"]; two = run(b, table=turned)["logits"]; program.pick = real_pick
    assert torch.equal(one, two); count["logits unmoved by another table when nothing is named"] += 1
# d
model.train(); named_unseen = 0
for b in some[:4]:
    plan = b["prefix_layout"]["code_once_plan"]; T = plan["argument_table"]; ids = b["input_ids"]; pair = torch.zeros(len(T), 10, dtype=torch.bool)
    pair[plan["pair_in_demo"][ids[plan["demo_rows"]] < 10], ids[plan["demo_rows"]][ids[plan["demo_rows"]] < 10]] = True
    absent = (~pair).float().argmax(1)                                   # a colour the renamed pair does not show
    def pick(s, c):
        _, likely, _ = real_pick(s, c); p = absent.cuda()[:, None].expand(-1, 6); return torch.nn.functional.one_hot(p, 11).float() + likely - likely.detach(), likely, p
    program.pick = pick; model.zero_grad(); handed.clear(); out = run(b, grad=True); out["loss"].backward(); program.pick = real_pick
    assert torch.isfinite(out["loss"]) and all(torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None)
    back = torch.tensor([T[i].tolist().index(int(absent[i])) for i in range(len(T))]).cuda(); embed = torch.nn.functional.rms_norm(model.token_embedding.weight[:10].float(), (96,))
    code = torch.nn.functional.normalize(program.codes.float(), dim=-1)[out["code_chosen"]] @ program.write.float()
    want = torch.nn.functional.rms_norm(code + embed[back][:, None], (96,)); named_unseen = max(named_unseen, float((handed[0][:, 1:] - want).abs().max()))
count["pairs that named a colour they do not show"] = sum(len(b["prefix_layout"]["code_once_plan"]["pair_sequence"]) for b in some[:4])
print(dict(count)); print(f"d. the executor reads the question's name of that colour, worst difference {named_unseen:.0e}; loss and gradients finite")
# e
model.eval(); b = some[0]; out = run(b); c = model.config
total = out["output_loss"] + c.mtp_weight * out["mtp_loss"] + c.loop_exit_weight * out["loop_exit_loss"] + out["code_loss"]
was = program.price; program.price = 0.0; free = run(b); program.price = 1000.0; dear = run(b); program.price = was
print(f"e. total {float(out['loss']):.6f}, put together by hand {float(total):.6f}; price 0 / {was} / 1000: code_loss {float(free['code_loss']):.5f} / {float(out['code_loss']):.5f} / {float(dear['code_loss']):.2f}, total {float(free['loss']):.5f} / {float(out['loss']):.5f} / {float(dear['loss']):.2f}")
