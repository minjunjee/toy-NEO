#!/usr/bin/env python3
"""Checks of the program over a shared codebook in the modified Looped mdlARC copy: MDLARC_NEO_PROGRAM (see common.py, neo_program.py).

    MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=16 \\
    MDLARC_NEO_BOOK_SIZE=8 <venv>/bin/python -I mdlarc_neo_program_check.py <repo>/src

With random weights and three tiny tasks, under "codes" and under "vectors":
  1. choice and loss are those of the lab NEO's VQ (toy-NEO src/components/codes.py, no sampling, gradient of the commitment on)
  2. the program stays in full precision when the model is cast to half precision, as evaluation does
  3. in every path a layer of loop iteration t is given code t of every pair, every layer outside the loop the blank, also in the
     early exits, and the pass that writes the program is given nothing
  4. dense, packed in two passes, and packed split into demonstrations and the rest choose the same codes and give the same logits
     outside the demonstrations; three tasks in one batch give what they give alone
  5. a program depends on its own pair: an edit in one pair moves its vectors and no other pair's, a new test input moves none
  6. the state of the test side is untouched until the iteration whose code is changed, and moves from there on
  7. the loss is the sum of its parts, and its gradient reaches the pair's tokens, read, write, blank and, with a codebook, the codes
  8. greedy decoding through the split cache gives the tokens the packed forward puts first, alone and in a batch of unequal prompts
  9. the model compiled as one graph agrees and gives every parameter a finite gradient
 10. an unused code moves onto a vector of the batch, a used one stays
"""
import random
import sys

import torch
import torch.nn.functional as F

sys.path[:0] = [sys.argv[1], "/home/minjun_dev/toy-NEO/src"]
import tinytransformer as tt  # noqa: E402
from common import BOOK_ENTRIES, BOOK_SIZE, END_PAIR_TOKEN_ID, GROUP_SEQUENCE_FORMAT, PROGRAM, START_TOKEN_ID, compute_positions_3d, encode_context  # noqa: E402
from components.codes import VQ  # noqa: E402
from evaluate import batched_greedy_generate  # noqa: E402
from neo_program import Program  # noqa: E402
from tinytransformer import TinyTransformer, TinyTransformerConfig  # noqa: E402

assert torch.cuda.is_available() and PROGRAM in ("vectors", "codes")
WITH_BOOK = PROGRAM == "codes"
print("sequence format", GROUP_SEQUENCE_FORMAT)
NOISE = 0.1                                                 # bf16 kernels on different batch layouts round differently
rng = random.Random(0)
grid = lambda h, w: [[rng.randrange(10) for _ in range(w)] for _ in range(h)]  # noqa: E731
TASKS = [
    ([{"input": [[1, 2], [3, 4]], "output": [[2, 1], [4, 3]]}, {"input": [[3, 5, 5]], "output": [[5, 5, 3]]}, {"input": [[7], [8]], "output": [[7], [8]]}],
     {"input": [[5, 6, 1]], "output": [[1, 6, 5]]}),
    ([{"input": [[9]], "output": [[9, 9]]}, {"input": [[2, 2]], "output": [[2, 2, 2, 2]]}], {"input": [[4, 1]], "output": [[4, 1, 4, 1]]}),
    ([{"input": grid(9, 8), "output": grid(9, 8)}, {"input": grid(7, 10), "output": grid(7, 10)}, {"input": grid(10, 10), "output": grid(6, 6)}, {"input": grid(5, 9), "output": grid(8, 4)}],
     {"input": grid(9, 9), "output": grid(9, 9)}),
]

# 1. against the lab's VQ
torch.manual_seed(3)
part = Program(96, 3, BOOK_ENTRIES, BOOK_SIZE)
lab = VQ(BOOK_ENTRIES, BOOK_SIZE, num_tokens=3, stochastic=False, commitment_grad=True)
lab.embedding.weight.data = part.codes.data.clone()
states = torch.randn(40, 96, requires_grad=True)
read, loss, chosen, vectors = part(states)
theirs = lab(torch.einsum("pw,swc->psc", F.rms_norm(states, (96,)), part.read))
assert torch.equal(chosen.flatten(), theirs.indices) and len(chosen.unique()) > 3
assert torch.allclose(loss, theirs.loss_per_sample.mean(), atol=1e-7), (float(loss), float(theirs.loss_per_sample.mean()))
ours = torch.autograd.grad(loss, (states, part.codes), retain_graph=True)
labs = torch.autograd.grad(theirs.loss_per_sample.mean(), (states, lab.embedding.weight), retain_graph=True)
assert all(torch.allclose(a, b, atol=1e-7) for a, b in zip(ours, labs))
codes = F.normalize(part.codes, dim=-1)
assert torch.allclose(read[:, 1:], F.rms_norm(codes[chosen] @ part.write, (96,)), atol=1e-5), "the lookup must read exactly the chosen codes"
assert torch.allclose(read[:, 0], F.rms_norm(part.blank, (96,)).expand(40, 96), atol=1e-6)
weight = torch.randn(40, 3, BOOK_SIZE)                      # straight through: d(values)/d(vectors) is the identity
assert torch.allclose(torch.autograd.grad((theirs.values * weight).sum(), states, retain_graph=True)[0],
                      torch.autograd.grad((F.normalize(torch.einsum("pw,swc->psc", F.rms_norm(states, (96,)), part.read), dim=-1) * weight).sum(), states)[0], atol=1e-6)
print(f"1. choice, loss and gradients equal the lab VQ's; {len(chosen.unique())} of {BOOK_ENTRIES} codes chosen for 40 pairs")

# 10. moves of unused codes
before = part.codes.data.clone()
part.usage.copy_(torch.where(torch.arange(BOOK_ENTRIES) % 2 == 0, 1.0, 0.01) / BOOK_ENTRIES)
moved = part.restart(vectors)
assert moved == BOOK_ENTRIES // 2 and torch.equal(part.codes.data[::2], before[::2])
assert all(bool((vectors.reshape(-1, BOOK_SIZE) == c).all(-1).any()) for c in part.codes.data[1::2]) and part.restart(vectors) == 0
share = part.usage.clone()
counts = part.count(chosen)
assert int(counts.sum()) == chosen.numel() and torch.allclose(part.usage, 0.99 * share + 0.01 * counts / counts.sum())
print("10. unused codes move onto vectors of the batch, used ones stay, and the running share follows the choices")

torch.manual_seed(0)
SETTING = dict(d_model=96, n_heads=4, d_ff=192, n_layers=4, num_examples=2, num_task_embedding_latents=3, task_embeddings=False, FA=2, dropout=0,
               embedding_dropout=0, attention_dropout=0, n_predict=4, attention_pattern="pair_group", split_target_demo_attention=True,
               loop_iterations=3, loop_start_layer=1, loop_end_layer=3, loop_exit_weight=0.3)
model = TinyTransformer(TinyTransformerConfig(**SETTING)).cuda()
with torch.no_grad():                                       # the gate of the demo lookup starts closed; open it so the lookup matters
    for name, p in model.named_parameters():
        if p.dim() >= 1 and not name.startswith("program."):
            p.add_(torch.randn_like(p) * 0.05)
full = {k: v.clone() for k, v in model.program.state_dict().items()}
model = model.bfloat16().eval()
assert all(v.dtype == torch.float32 and torch.equal(v, full[k]) for k, v in model.program.state_dict().items())
assert model.token_embedding.weight.dtype == torch.bfloat16
print("2. the program keeps full precision in a model cast to half precision")

LAYERS = len(model.layer_schedule)                          # 1 + 3 * 2 + 1 = 8 applications: iteration 0, 1, 1, 2, 2, 3, 3, 0
WANT = [0, 1, 1, 2, 2, 3, 3, 0]
seen, written, outputs_of = [], [], []


def watch(block, original):
    def call(hidden_states, *args, code_pin=None, **kwargs):
        seen.append(None if code_pin is None else code_pin[1].detach().float().cpu())
        out = original(hidden_states, *args, code_pin=code_pin, **kwargs)
        outputs_of.append((out[0] if isinstance(out, tuple) else out).detach().float().cpu())
        return out
    return call


plain = [(b.forward, b.forward_with_cache) for b in model.blocks]


def watching(on):
    for b, (f, g) in zip(model.blocks, plain):
        b.forward, b.forward_with_cache = (watch(b, f), watch(b, g)) if on else (f, g)


model.program.register_forward_hook(lambda m, i, o: written.append(o))


def ends_of(tokens, sep):
    return (tokens[: sep + 1] == END_PAIR_TOKEN_ID).nonzero().flatten().tolist()


def inputs(demos, target):
    tokens, sep = encode_context(demos, target)
    pos = compute_positions_3d(tokens[None]).cuda()
    padded = dict(input_ids=tokens[None].cuda(), example_ids=torch.tensor([0], device="cuda"), sep_indices=torch.tensor([sep], device="cuda", dtype=torch.int32), positions_3d=pos)
    packed = dict(padded, input_ids=tokens.cuda(), positions_3d=pos[0], cu_seqlens=torch.tensor([0, len(tokens)], device="cuda", dtype=torch.int32), max_seqlen=len(tokens))
    return tokens, sep, padded, packed


def run(kind, demos, target, grad=False):
    _, _, padded, packed = inputs(demos, target)
    for kept in (seen, written, outputs_of):
        kept.clear()
    with torch.set_grad_enabled(grad):
        if kind == "dense":
            out = model(**padded)
            logits = out["logits"][0]
        else:
            tt.CODE_PASSES = kind
            out = model(**packed)
            logits = out["logits"]
    assert len(written) == 1, f"{kind}: the program must be written exactly once a forward, found {len(written)}"
    return out, logits.detach().float().cpu()


watching(True)
alone = {}
for n, (demos, target) in enumerate(TASKS):
    tokens, sep, _, _ = inputs(demos, target)
    ends = ends_of(tokens, sep)
    outside = torch.tensor([0] + list(range(ends[-1] + 1, len(tokens))))
    got = {}
    for kind in ("dense", "full", "split"):
        out, logits = run(kind, demos, target)
        read = written[0][0].float().cpu()
        assert read.shape == (len(demos), 1 + 3, 96)
        # 3. who is given what
        assert len(seen) == 2 * LAYERS and all(s is None for s in seen[:LAYERS]), f"{kind}: the pass that writes the program must be given no code"
        assert all(torch.equal(s, read[:, t]) for s, t in zip(seen[LAYERS:], WANT)), f"{kind}: a layer was given a code that is not its iteration's"
        got[kind] = (logits[outside], written[0], out)
    model.train()
    out, _ = run("split", demos, target)                    # in training the early exits add the closing layer after iterations 1 and 2
    read = written[0][0].float().cpu()
    assert len(seen) == 2 * LAYERS + 2 and all(torch.equal(s, read[:, 0]) for s in seen[-2:]), "the early exits must be given the blank"
    assert out["loop_exit_loss"] is not None
    model.eval()
    # 4. three implementations
    for kind in ("full", "split"):
        assert float((got[kind][0] - got["dense"][0]).abs().max()) < NOISE, f"task {n}: {kind} leaves the dense reference by {float((got[kind][0] - got['dense'][0]).abs().max()):.4f}"
        if WITH_BOOK:
            assert torch.equal(got[kind][1][2], got["dense"][1][2]) and torch.equal(got[kind][2]["code_chosen"], got[kind][1][2])
        else:
            assert got[kind][1][1] is None and "code_loss" not in got[kind][2]
    alone[n] = (got["split"][0], got["split"][1][2])
    print(f"3, 4. task {n}: every layer was given its own code; logits differ from the dense form by at most "
          f"{max(float((got[k][0] - got['dense'][0]).abs().max()) for k in ('full', 'split')):.4f}" + (f"; programs {got['split'][1][2].tolist()}" if WITH_BOOK else ""))

    # 5. a program depends on its own pair
    vectors_of = lambda: F.normalize(written[0][0][:, 1:].float() @ torch.linalg.pinv(model.program.write.float()), dim=-1) if not WITH_BOOK else written[0][3]  # noqa: E731
    run("split", demos, target)
    base = vectors_of()
    edited = [dict(d, input=[list(r) for r in d["input"]]) for d in demos]
    edited[0]["input"][0][0] = (edited[0]["input"][0][0] + 3) % 10
    run("split", edited, target)
    own, other = float((vectors_of()[0] - base[0]).abs().max()), float((vectors_of()[1:] - base[1:]).abs().max())
    _, moved_logits = run("split", demos, dict(target, input=[[(c + 5) % 10 for c in r] for r in target["input"]]))
    third = float((vectors_of() - base).abs().max())
    assert own > 0.005 and other < own / 2 and other < 0.03 and third < 0.03, (own, other, third)
    assert float((moved_logits[outside] - got["split"][0]).abs().max()) > 0.01
    print(f"5. task {n}: an edit moves its own pair's vectors by {own:.3f}, another pair's by {other:.4f}; another test input by {third:.4f}")

    # 6. nothing of a code before its iteration
    run("split", demos, target)
    clean = [o.clone() for o in outputs_of[LAYERS:]]
    for t in (1, 2, 3):
        swap = model.program.register_forward_hook(lambda m, i, o, t=t: (torch.cat((o[0][:, :t], -o[0][:, t:t + 1], o[0][:, t + 1:]), 1), *o[1:]))
        run("split", demos, target)
        swap.remove()
        first = WANT.index(t)
        changed = [float((a - b)[torch.tensor([0] + list(range(1 + len(demos), len(a))))].abs().max()) for a, b in zip(outputs_of[LAYERS:], clean)]
        assert max(changed[:first], default=0.0) == 0.0 and min(changed[first:]) > 0.0, (t, changed)
    print(f"6. task {n}: changing code t leaves every state before iteration t as it was and moves every later one")

    # 7. the loss and its gradient
    model.train()
    for kind in ("full", "split", "dense"):
        model.zero_grad(set_to_none=True)
        out, _ = run(kind, demos, target, grad=True)
        parts = out["output_loss"] + model.config.mtp_weight * out["mtp_loss"] + model.config.loop_exit_weight * out["loop_exit_loss"] + (out["code_loss"] if WITH_BOOK else 0.0)
        assert abs(float(out["loss"]) - float(parts)) < 2e-3 * max(1.0, float(parts)), (kind, float(out["loss"]), float(parts))
        out["output_loss"].backward(retain_graph=WITH_BOOK)     # through the answer alone: the codes get none of it, the vectors do
        grads = {k: getattr(model.program, k).grad for k in ("read", "write", "blank") + (("codes",) if WITH_BOOK else ())}
        assert all(grads[k] is not None and float(grads[k].abs().sum()) > 0 for k in ("read", "write", "blank")), kind
        if WITH_BOOK:
            assert grads["codes"] is None or float(grads["codes"].abs().sum()) == 0
            out["code_loss"].backward()
            rows = model.program.codes.grad.abs().sum(1) > 0
            assert rows[out["code_chosen"].unique()].all() and int(rows.sum()) == len(out["code_chosen"].unique()), "only the chosen codes are pulled"
        assert bool(torch.isfinite(model.token_embedding.weight.grad.float()).all())
    model.eval()
    print(f"7. task {n}: the loss is the sum of its parts and reaches the pair's tokens, read, write and blank" + (" and the chosen codes" if WITH_BOOK else ""))
watching(False)

# 8. decoding
single = {}
for n, (demos, target) in enumerate(TASKS):
    tokens, sep, _, _ = inputs(demos, target)
    prompt = tokens[: sep + 1].tolist()
    tt.CODE_PASSES = "split"
    written.clear()
    generated = batched_greedy_generate(model, [prompt], [0], torch.device("cuda"), max_new_tokens=12)[0]
    if WITH_BOOK:
        assert torch.equal(written[0][2], alone[n][1]), "the prompt pass must choose the codes of the forward"
    new = generated[len(prompt):]
    cut = next((i for i, t in enumerate(new) if t in (START_TOKEN_ID, END_PAIR_TOKEN_ID)), len(new) - 1)       # what follows is no well-formed output
    new = new[: cut + 1]
    whole = torch.tensor(prompt + new[:cut], dtype=torch.long)
    again = dict(input_ids=whole.cuda(), example_ids=torch.tensor([0], device="cuda"), sep_indices=torch.tensor([sep], device="cuda", dtype=torch.int32),
                 positions_3d=compute_positions_3d(whole[None]).cuda()[0], cu_seqlens=torch.tensor([0, len(whole)], device="cuda", dtype=torch.int32), max_seqlen=len(whole))
    with torch.no_grad():
        logits = model(**again)["logits"].float()[len(prompt) - 1: len(whole)]
    top2 = logits.topk(2, dim=-1).values
    clear = [i for i, g in enumerate((top2[:, 0] - top2[:, 1]).tolist()) if g >= 0.08]
    first = logits.argmax(-1).tolist()
    assert clear and all(new[i] == first[i] for i in clear), f"task {n}: the decode and the packed forward disagree at a position with a clear best token"
    single[n] = (prompt, new, set(clear))
    print(f"8. task {n}: {len(clear)} of {len(new)} decoded tokens have a clear best token and all agree with the packed forward")
together = batched_greedy_generate(model, [single[n][0] for n in single], [0] * len(single), torch.device("cuda"), max_new_tokens=12)
for n, generated in enumerate(together):
    prompt, new, clear = single[n]
    differ = [i for i, (a, b) in enumerate(zip(generated[len(prompt):], new)) if a != b]
    assert not differ or differ[0] not in clear, f"task {n}: the batched decode leaves the single one at position {differ[0]}, which has a clear best token"
print("8. three prompts of unequal length in one batch give the same tokens")

# 4, 9. the three tasks in one batch, and the model compiled as one graph
parts = [inputs(demos, target) for demos, target in TASKS]
lengths = [len(p[0]) for p in parts]
batch = dict(input_ids=torch.cat([p[0] for p in parts]).cuda(), example_ids=torch.tensor([0, 0, 0], device="cuda"), sep_indices=torch.tensor([p[1] for p in parts], device="cuda", dtype=torch.int32),
             positions_3d=torch.cat([p[3]["positions_3d"] for p in parts]), cu_seqlens=torch.tensor([0, lengths[0], lengths[0] + lengths[1], sum(lengths)], device="cuda", dtype=torch.int32), max_seqlen=max(lengths))


def against_alone(logits, bound):
    offset, worst = 0, 0.0
    for n, p in enumerate(parts):
        outside = torch.tensor([0] + list(range(ends_of(p[0], p[1])[-1] + 1, lengths[n])))
        worst = max(worst, float((logits[offset: offset + lengths[n]][outside] - alone[n][0]).abs().max()))
        offset += lengths[n]
    assert worst < bound, worst
    return worst


chosen_alone = torch.cat([alone[n][1] for n in alone]) if WITH_BOOK else None
for kind in ("full", "split"):
    tt.CODE_PASSES = kind
    with torch.no_grad():
        out = model(**batch)
    assert not WITH_BOOK or torch.equal(out["code_chosen"], chosen_alone)
    print(f"4. packed {kind}: three tasks in one batch, logits within {against_alone(out['logits'].float().cpu(), NOISE):.4f} of the tasks alone")
model.program._forward_hooks.clear()
from train import _enable_compile_scalar_capture  # noqa: E402
_enable_compile_scalar_capture()
tt.CODE_PASSES = "split"
for backend, bound in (("aot_eager", 0.1), ("inductor", 0.3)):
    compiled = torch.compile(model, backend=backend)
    for repeat in range(2):
        model.zero_grad(set_to_none=True)
        out = compiled(**batch)
        assert not WITH_BOOK or torch.equal(out["code_chosen"], chosen_alone)
        worst = against_alone(out["logits"].detach().float().cpu(), bound)
        out["loss"].backward()
        assert all(q.grad is not None and bool(torch.isfinite(q.grad).all()) for q in model.parameters() if q.requires_grad), "a parameter has no finite gradient"
    print(f"9. compiled with {backend}: logits within {worst:.4f}, every parameter has a finite gradient")
    torch._dynamo.reset()
print(f"checks passed under MDLARC_NEO_PROGRAM={PROGRAM}")
