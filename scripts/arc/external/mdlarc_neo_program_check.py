#!/usr/bin/env python3
"""Checks of the program over a shared codebook in the modified Looped mdlARC copy: MDLARC_NEO_PROGRAM (see common.py, neo_program.py).

    MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=16 \\
    MDLARC_NEO_BOOK_SIZE=8 <venv>/bin/python -I mdlarc_neo_program_check.py <repo>/src

With random weights and three tiny tasks, under "codes" and under "vectors":
  1. choice and loss are those of toy-NEO's VQ (src/components/codes.py, no sampling, gradient of the commitment on) on the vectors
     with their step's mean taken off; the means follow the batches, the same whether an update is one batch or four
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
 10. unused codes move onto vectors of the batch, no two onto one and none onto a vector that has its code; used ones stay
 11. with the means taken off, steps whose vectors sit in different corners choose from the same codes
Under MDLARC_NEO_PROGRAM_READ=all, with or without MDLARC_NEO_PROGRAM_LENGTH, the same holds, and besides
 12. every iteration of the loop is given one and the same sum of all codes, each through the matrix of its place
Under MDLARC_NEO_PROGRAM_WRITE=each the same holds, the writing pass ends with the loop, and besides
 13. while it writes, a pair's tokens are given in iteration t the code their own pair wrote after iteration t - 1 and the blank before that
     (always the blank under MDLARC_NEO_PROGRAM_FEED=blank), and another code fed back after iteration t moves only the codes after t
"""
import contextlib
import random
import sys

import torch
import torch.nn.functional as F

sys.path[:0] = [sys.argv[1], "/home/minjun_dev/toy-NEO/src"]
import tinytransformer as tt  # noqa: E402
from common import BOOK_ENTRIES, BOOK_SIZE, END_PAIR_TOKEN_ID, GROUP_SEQUENCE_FORMAT, PROGRAM, PROGRAM_FEED, PROGRAM_LENGTH, PROGRAM_READ, PROGRAM_WRITE, START_TOKEN_ID, compute_positions_3d, encode_context  # noqa: E402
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
part.centre.copy_(0.3 * torch.randn(3, BOOK_SIZE))
lab = VQ(BOOK_ENTRIES, BOOK_SIZE, num_tokens=3, stochastic=False, commitment_grad=True)
lab.embedding.weight.data = part.codes.data.clone()
states = torch.randn(40, 96, requires_grad=True)
read, loss, chosen, raw = part(states)
vectors = F.normalize(raw - part.centre, dim=-1)
assert torch.allclose(raw, torch.einsum("pw,swc->psc", F.rms_norm(states, (96,)), part.read)) and not raw.requires_grad
theirs = lab(torch.einsum("pw,swc->psc", F.rms_norm(states, (96,)), part.read) - part.centre)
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
                      torch.autograd.grad((F.normalize(torch.einsum("pw,swc->psc", F.rms_norm(states, (96,)), part.read) - part.centre, dim=-1) * weight).sum(), states)[0], atol=1e-6)
print(f"1. choice, loss and gradients equal the lab VQ's; {len(chosen.unique())} of {BOOK_ENTRIES} codes chosen for 40 pairs")

# 1. the running means and shares
for batches in (1, 4):
    other = Program(96, 3, BOOK_ENTRIES, BOOK_SIZE)
    places, picks = torch.randn(3, BOOK_SIZE), torch.zeros(6, 3, dtype=torch.long)
    first = other.count(places.expand(6, -1, -1) + 1.0, picks, batches)
    assert torch.allclose(other.centre, places + 1.0, atol=1e-6) and first.shape == (3, BOOK_ENTRIES) and first[:, 0].tolist() == [6, 6, 6]
    for _ in range(100 * batches - 1):
        other.count(places.expand(6, -1, -1), picks, batches)
    assert torch.allclose(other.centre - places, torch.full_like(places, 0.97 ** ((100 * batches - 1) / batches)), atol=1e-4)
    assert abs(float(other.usage[1]) * BOOK_ENTRIES - 0.97 ** 100) < 1e-3
print("   the running means and shares fade by the update, not by the batch")

# 10. moves of unused codes
part.usage.copy_(torch.where(torch.arange(BOOK_ENTRIES) % 2 == 0, 1.0, 0.01) / BOOK_ENTRIES)
before = part.codes.data.clone()
moved = part.restart(raw)
flat = vectors.reshape(-1, BOOK_SIZE)
assert moved == BOOK_ENTRIES // 2 and torch.equal(part.codes.data[::2], before[::2]) and len(part.codes.data.unique(dim=0)) == BOOK_ENTRIES
assert all(bool((flat - c).abs().amax(-1).lt(1e-6).any()) for c in part.codes.data[1::2]) and part.restart(raw) == 0
part.usage.zero_()
few = raw[:1, :2].repeat(1, 1, 1)
small = Program(96, 2, BOOK_ENTRIES, BOOK_SIZE); small.usage.zero_()
assert small.restart(few) == 2 and int((small.usage == 0).sum()) == BOOK_ENTRIES - 2, "codes without a vector to move onto must wait"
small.usage.zero_()
assert small.restart(few) == 0, "a vector that has its code must not draw another"
print("10. unused codes move onto vectors of the batch, no two onto one; used ones stay")

# 11. six corners, one codebook
corners = Program(96, 6, 64, 8)
noise = lambda n: 0.1 * torch.randn(n, 6, 8)  # noqa: E731
offsets = 2.0 * torch.randn(6, 8)
for with_means in (False, True):
    corners.codes.data = F.normalize(torch.randn(64, 8), dim=-1); corners.usage.fill_(1 / 64)
    for step in range(400):
        raw_now = offsets + noise(40)
        if with_means:
            corners.count(raw_now, torch.zeros(40, 6, dtype=torch.long)) if step == 0 else None
        else:
            corners.centre.zero_()
        v = F.normalize(raw_now - corners.centre, dim=-1)
        pick = (v @ corners.codes.data.t()).argmax(-1)
        counts = torch.bincount((pick + 64 * torch.arange(6)).flatten(), minlength=384).view(6, 64).float()
        corners.usage.mul_(0.97).add_(0.03 * counts.sum(0) / counts.sum())
        if step % 50 == 49:
            corners.restart(raw_now)
    v = F.normalize(offsets + noise(2000) - corners.centre, dim=-1)
    pick = (v @ corners.codes.data.t()).argmax(-1)
    counts = torch.bincount((pick + 64 * torch.arange(6)).flatten(), minlength=384).view(6, 64).float()
    text = corners.report(counts)
    shared, live = (int(k) for k in text.split("shared=")[1].split(" ")[0].split("/"))
    print(f"11. {'with' if with_means else 'without'} the means taken off: {text}")
    assert (shared >= 0.9 * live) if with_means else (shared <= 0.2 * live)

torch.manual_seed(0)
SETTING = dict(d_model=96, n_heads=4, d_ff=192, n_layers=4, num_examples=2, num_task_embedding_latents=3, task_embeddings=False, FA=2, dropout=0,
               embedding_dropout=0, attention_dropout=0, n_predict=4, attention_pattern="pair_group", split_target_demo_attention=True,
               loop_iterations=3, loop_start_layer=1, loop_end_layer=3, loop_exit_weight=0.3)
model = TinyTransformer(TinyTransformerConfig(**SETTING)).cuda()
with torch.no_grad():                                       # the gate of the demo lookup starts closed; open it so the lookup matters
    for name, p in model.named_parameters():
        if p.dim() >= 1 and not name.startswith("program."):
            p.add_(torch.randn_like(p) * 0.05)
CODES = PROGRAM_LENGTH or 3                                 # codes a program has, and what the module must have been built with
assert model.program.steps == CODES and model.program.at_once == (3 if PROGRAM_READ == "all" else 0) and model.program.write.dim() == (3 if PROGRAM_READ == "all" else 2)
model.program.centre.copy_(0.05 * torch.randn(CODES, BOOK_SIZE))
full = {k: v.clone() for k, v in model.program.state_dict().items()}
model = model.bfloat16().eval()
assert all(v.dtype == full[k].dtype and (v.dtype == torch.float32 or k == "batches_seen") and torch.equal(v, full[k]) for k, v in model.program.state_dict().items())
assert model.token_embedding.weight.dtype == torch.bfloat16
print("2. the program keeps full precision in a model cast to half precision")

LAYERS = len(model.layer_schedule)                          # 1 + 3 * 2 + 1 = 8 applications: iteration 0, 1, 1, 2, 2, 3, 3, 0
WANT = [0, 1, 1, 2, 2, 3, 3, 0]
EACH = PROGRAM_WRITE == "each"
FIRST = LAYERS - 1 if EACH else LAYERS                      # applications in the pass that writes: written step by step, it ends with the loop
seen, written, outputs_of, fed = [], [], [], []


def watch(block, original):
    def call(hidden_states, *args, code_pin=None, own_code=None, **kwargs):
        seen.append(None if code_pin is None else code_pin[1].detach().float().cpu())
        fed.append(None if own_code is None else own_code[2].detach().float().cpu())
        out = original(hidden_states, *args, code_pin=code_pin, own_code=own_code, **kwargs)
        outputs_of.append((out[0] if isinstance(out, tuple) else out).detach().float().cpu())
        return out
    return call


plain = [(b.forward, b.forward_with_cache) for b in model.blocks]


def watching(on):
    for b, (f, g) in zip(model.blocks, plain):
        b.forward, b.forward_with_cache = (watch(b, f), watch(b, g)) if on else (f, g)


part_of = "finish" if EACH else "forward"                   # the method of the program that hands over what the executor reads


@contextlib.contextmanager
def handing_over(change):
    """The program's result goes through `change` before the executor gets it."""
    before = getattr(model.program, part_of)
    setattr(model.program, part_of, lambda *a, **k: change(before(*a, **k)))
    try:
        yield
    finally:
        setattr(model.program, part_of, before)


def noted(o):
    written.append(o)
    return o


noting = handing_over(noted)
noting.__enter__()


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
    for kept in (seen, written, outputs_of, fed):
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


if WITH_BOOK:                                               # a vector halfway between two codes may take either after rounding; draw a codebook without one
    for draw in range(200):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1000 + draw)
            model.program.codes.data.copy_(F.normalize(torch.randn(BOOK_ENTRIES, BOOK_SIZE), dim=-1))
        leads = []
        for demos, target in TASKS:
            run("dense", demos, target)
            two = (F.normalize(written[0][3] - model.program.centre, dim=-1) @ F.normalize(model.program.codes.float(), dim=-1).t()).topk(2, dim=-1).values
            leads.append(float((two[..., 0] - two[..., 1]).min()))
        if min(leads) > 0.03:
            break
    else:
        raise RuntimeError("no codebook without a near tie")
    print(f"   codebook {draw}: the two nearest codes of every vector are at least {min(leads):.3f} apart in cosine")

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
        assert len(seen) == FIRST + LAYERS and all(s is None for s in seen[:FIRST]), f"{kind}: the pass that writes the program must be given no code"
        assert all(torch.equal(s, read[:, t]) for s, t in zip(seen[FIRST:], WANT)), f"{kind}: a layer was given a code that is not its iteration's"
        assert all(o is None for o in fed[FIRST if EACH else 0:])                        # 13.
        assert not EACH or all(torch.allclose(o, read[:, 0 if PROGRAM_FEED == "blank" else max(t - 1, 0)], atol=1e-6) for o, t in zip(fed[:FIRST], WANT)), f"{kind}: a pair does not read its own last code"
        if PROGRAM_READ == "all":                           # 12.
            values = F.normalize(written[0][3] - model.program.centre, dim=-1) if not WITH_BOOK else F.normalize(model.program.codes.float(), dim=-1)[written[0][2]]
            whole = F.rms_norm(sum(values[:, s] @ model.program.write[s] for s in range(CODES)), (96,)).float().cpu()
            assert values.shape[1] == CODES and all(torch.allclose(read[:, t], whole, atol=1e-4) for t in (1, 2, 3)), f"{kind}: an iteration does not read all codes"
        got[kind] = (logits[outside], written[0], out)
    model.train()
    out, _ = run("split", demos, target)                    # in training the early exits add the closing layer after iterations 1 and 2
    read = written[0][0].float().cpu()
    assert len(seen) == FIRST + LAYERS + 2 and all(torch.equal(s, read[:, 0]) for s in seen[-2:]), "the early exits must be given the blank"
    assert out["loop_exit_loss"] is not None
    model.eval()
    # 4. three implementations
    if WITH_BOOK:
        for kind in ("full", "split"):
            apart = (got[kind][1][2] != got["dense"][1][2]).nonzero().tolist()
            v = F.normalize(got["dense"][1][3] - model.program.centre, dim=-1) @ F.normalize(model.program.codes.float(), dim=-1).t()
            lead = v.topk(2, dim=-1).values
            for pair, step in apart:
                print(f"   task {n}, {kind}: pair {pair}, step {step} takes another code than the dense form; the two nearest codes are {float(lead[pair, step, 0] - lead[pair, step, 1]):.5f} apart in cosine, "
                      f"the vectors of the two forms {float((got[kind][1][3][pair, step] - got['dense'][1][3][pair, step]).abs().max()):.5f}")
    for kind in ("full", "split"):
        assert float((got[kind][0] - got["dense"][0]).abs().max()) < NOISE, f"task {n}: {kind} leaves the dense reference by {float((got[kind][0] - got['dense'][0]).abs().max()):.4f}"
        if WITH_BOOK:
            assert torch.equal(got[kind][1][2], got["dense"][1][2]) and torch.equal(got[kind][2]["code_chosen"], got[kind][1][2])
        else:
            assert got[kind][1][1] is None and "code_loss" not in got[kind][2]
        assert torch.equal(got[kind][2]["code_raw"], got[kind][1][3])
    alone[n] = (got["split"][0], got["split"][1][2])
    print(f"3, 4. task {n}: every layer was given its own code; logits differ from the dense form by at most "
          f"{max(float((got[k][0] - got['dense'][0]).abs().max()) for k in ('full', 'split')):.4f}" + (f"; programs {got['split'][1][2].tolist()}" if WITH_BOOK else ""))

    # 5. a program depends on its own pair
    vectors_of = lambda: F.normalize(written[0][3] - model.program.centre, dim=-1)  # noqa: E731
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
    clean = [o.clone() for o in outputs_of[FIRST:]]
    for t in (1, 2, 3):
        with handing_over(lambda o, t=t: (torch.cat((o[0][:, :t], -o[0][:, t:t + 1], o[0][:, t + 1:]), 1), *o[1:])):
            run("split", demos, target)
        first = WANT.index(t)
        changed = [float((a - b)[torch.tensor([0] + list(range(1 + len(demos), len(a))))].abs().max()) for a, b in zip(outputs_of[FIRST:], clean)]
        assert max(changed[:first], default=0.0) == 0.0 and min(changed[first:]) > 0.0, (t, changed)
    print(f"6. task {n}: changing code t leaves every state before iteration t as it was and moves every later one")
    if EACH:                                                # 13.
        write_step, base = model.program.write_step, run("split", demos, target)[0]["code_raw"]
        for t in range(3):
            model.program.write_step = lambda states, step, t=t: (lambda got: (-got[0], *got[1:]) if step == t else got)(write_step(states, step))
            moved = (run("split", demos, target)[0]["code_raw"] - base).abs().amax((0, 2)).tolist()
            model.program.write_step = write_step
            assert max(moved[: t + 1]) == 0.0 and (min(moved[t + 1:], default=1.0) > 0.01) == (PROGRAM_FEED == "code" or t == 2), (t, moved)
        print(f"13. task {n}: a pair reads its own last code while it writes" + ("; another code fed back moves only the codes after it" if PROGRAM_FEED == "code" else "; with the blank fed back no code depends on another"))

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
noting.__exit__(None, None, None)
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
print(f"checks passed under MDLARC_NEO_PROGRAM={PROGRAM}, read {PROGRAM_READ}, written {PROGRAM_WRITE}, fed {PROGRAM_FEED}, {CODES} codes")
