"""The trained tiny network asked as evaluation asks it (half precision, padded on the left, written token by token) and as training asks it (packed, full precision with autocast).
Same colours, same codes, same next token? Is a table ever used, though the switch for carrying is set? The largest batch of the base setting goes through as well."""
import sys, copy
from setup import *
args, (small, dataset, loader, *_ ) = built(sys.argv[1], d_model=48, n_heads=4, d_ff=64, batch_size=32)
import common, evaluate, build
import tinytransformer as tt
torch.cuda.set_per_process_memory_fraction(0.055)
saved = torch.load("runs/whole/pretrain/tiny.pt", map_location="cpu", weights_only=False)
model = tt.TinyTransformer(build.build_checkpoint_config(saved)); model.load_state_dict(saved["model_state"]); model.cuda().eval()
print("saved with", saved["argument"], "| carry of the environment", common.ARGUMENT_CARRY)
known = json.load(open("e2e/assets/challenges.json")); seen = []
real = type(model.program).forward
def noting(self, states, added=None, colours=None, table=None):
    got = real(self, states, added, colours, table); seen.append((got[2].cpu(), got[4].cpu(), table, got[0].cpu())); return got
type(model.program).forward = noting
prompts, truth = [], []
import random; rng = random.Random(0)
for t in sorted(known):                                              # a demonstration of the task is asked with the others shown; no test question
    p = [x for x in known[t]["train"] if x.get("output")]
    if len(p) < 3: continue
    names = torch.arange(common.VOCAB_SIZE); names[:10] = torch.tensor(rng.sample(range(10), 10)); turned = rng.randrange(8)
    tokens, sep = common.encode_context(p[1:4], p[0], turned, names); prompts.append(tokens[:sep + 1].tolist()); truth.append((tokens, sep))
packed, half = [], copy.deepcopy(model); half = evaluate._prepare_model_for_inference(half)
assert half.token_embedding.weight.dtype == torch.bfloat16 and half.program.ask.dtype == torch.float32
def ask(m, amp):
    out = []
    for tokens, sep in truth:
        seen.clear()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
            o = m(input_ids=tokens.cuda(), example_ids=torch.zeros(1, 2, dtype=torch.long).cuda(), sep_indices=torch.tensor([sep], dtype=torch.int32).cuda(), positions_3d=common.compute_positions_3d(tokens[None])[0].cuda(),
                  cu_seqlens=torch.tensor([0, len(tokens)], dtype=torch.int32).cuda(), max_seqlen=len(tokens))
        assert len(seen) == 1 and seen[0][2] is None; out.append((*seen[0][:2], o["logits"][sep].float().cpu()))
    return out
a, b = ask(model, True), ask(half, False)
c = []
order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
for k in range(0, len(order), 16):
    these = order[k: k + 16]; seen.clear(); firsts = []
    was = half.forward_generate
    def first(*x, **y):
        o = was(*x, **y)
        if y.get("past_key_values") is None: firsts.append(o["logits"][:, -1].float().cpu() if o["logits"].dim() == 3 else o["logits"].float().cpu())
        return o
    half.forward_generate = first
    evaluate.batched_greedy_generate(half, [prompts[i] for i in these], [(0, 0)] * len(these), torch.device("cuda"), max_new_tokens=8)
    del half.forward_generate
    assert len(seen) == 1 and seen[0][2] is None, len(seen)
    many = [prompts[i].count(common.END_PAIR_TOKEN_ID) for i in these]; at = 0
    for i, n, l in zip(these, many, firsts[0]): c.append((i, seen[0][0][at: at + n], seen[0][1][at: at + n], l)); at += n
    assert at == len(seen[0][0])
c = [x[1:] for x in sorted(c, key=lambda x: x[0])]
def compare(x, y):
    n = sum(p[1].numel() for p in x); return (f"colours differ in {sum(int((p[1] != q[1]).sum()) for p, q in zip(x, y))} of {n} places, codes in {sum(int((p[0] != q[0]).sum()) for p, q in zip(x, y))}, "
        f"the next token in {sum(int(p[2].argmax() != q[2].argmax()) for p, q in zip(x, y))} of {len(x)} questions, logits apart by {max(float((p[2] - q[2]).abs().max()) for p, q in zip(x, y)):.2f} at most")
print("training form against the same in half precision:", compare(a, b)); print("training form against written as evaluation writes:", compare(a, c)); print("half precision packed against evaluation:", compare(b, c))
# largest batches
type(model.program).forward = real; torch.cuda.empty_cache(); small.cuda().train(); big = {}
for e in (0, 50):
    for b_ in epoch(loader, e, 80):
        for what, v in (("tokens", len(b_["input_ids"])), ("pairs", len(b_["prefix_layout"]["code_once_plan"]["pair_sequence"]))):
            if v > big.get(what, (0,))[0]: big[what] = (v, b_)
move = lambda v: v.cuda() if torch.is_tensor(v) else v  # noqa: E731
for what, (v, b_) in big.items():
    for table in (True, False):
        plan = {k: x for k, x in b_["prefix_layout"]["code_once_plan"].items() if table or k != "argument_table"}; torch.cuda.reset_peak_memory_stats(); small.zero_grad(set_to_none=True)
        try:
            with torch.autocast("cuda", torch.bfloat16): o = small(**{k: move(b_[k]) for k in ("input_ids", "example_ids", "sep_indices", "positions_3d", "cu_seqlens", "max_seqlen", "dihedral_ids")}, prefix_layout=dict(b_["prefix_layout"], code_once_plan=plan))
            o["loss"].backward(); print(f"most {what} ({v}), table {table}: loss {float(o['loss']):.3f}, {len(b_['input_ids'])} tokens, {len(plan['pair_sequence'])} pairs, peak {torch.cuda.max_memory_allocated() / 2**30:.3f} GiB at width 48")
        except torch.cuda.OutOfMemoryError: print(f"most {what} ({v}): not enough of my 5.3 GiB")
        o = None
states = torch.randn(400, 384, device="cuda", requires_grad=True); import neo_program
for price in (None, 0.001):
    p = neo_program.Program(384, 6, 512, 32, price=price).cuda(); torch.cuda.reset_peak_memory_stats(); before = torch.cuda.memory_allocated()
    more = () if price is None else (None, torch.randn(10, 384, device="cuda"), torch.stack([torch.cat((torch.randperm(10), torch.tensor([10]))) for _ in range(400)]).cuda())
    o = p(states, *more); (o[0].sum() + o[1]).backward(); print(f"the program alone, width 384, 400 pairs, colour {price is not None}: {(torch.cuda.max_memory_allocated() - before) / 2**20:.0f} MiB")
