#!/usr/bin/env python3
"""Checks of the third NEO constraint in the modified Looped mdlARC copy: MDLARC_NEO_CODE=once (see common.py there).

Under it every demonstration pair is first run alone through the whole stack, the normalised final state of its end token is the
pair's code, and the target pair reads that one vector at every layer. Run from anywhere on a GPU:

    MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once <venv>/bin/python mdlarc_neo_code_check.py <repo>/src <out.pt>

With random weights and three tiny tasks it checks
  0. the index lists of the two passes: the programmer pass holds exactly the demonstration tokens, one segment a pair; the executor
     pass holds START, one end token a pair, the target input and the target output, and its lookup reads exactly those end tokens
  1. three implementations give the same logits at every token outside the demonstrations: the dense forward (two passes over every
     token, end-token rows replaced by the codes), the packed forward in the same two-pass form, and the packed forward that runs
     the demonstration tokens alone and then the remaining tokens
  2. the codes: one a pair, the same in all three implementations; a pair's code does not move when another pair or the target input
     is edited, and moves when a cell of its own pair is edited
  3. the loss sends a gradient into the codes, so the first pass is trained through the second
  4. greedy decoding through the split cache gives, at every position with a clear best token, the token the packed forward puts first
  5. batched packed input (the three tasks in one batch) gives the logits of the single-task runs
  6. the whole model compiled as one graph agrees with the dense reference and gives every parameter a finite gradient
  7. three prompts of different lengths decoded in one batch (left padding) give the tokens of the single decodes
The logits of check 1 are saved to <out.pt>; they must differ from the layerwise mode's file, the sign that the mode does something.
"""
import random
import sys

import torch

sys.path.insert(0, sys.argv[1])
import tinytransformer as tt  # noqa: E402
import common  # noqa: E402
from common import CODE, CROSS_KEYS, DEMO_READS, END_PAIR_TOKEN_ID, GROUP_SEQUENCE_FORMAT, START_TOKEN_ID, compute_positions_3d, encode_context  # noqa: E402
K = getattr(common, "CROSS_TAIL", 1)                        # tokens at the end of a pair whose final states are its code


def code_places(ends):
    """positions of the code tokens of every pair, given the positions of the pairs' end tokens."""
    starts = [1] + [e + 1 for e in ends[:-1]]
    return [list(range(max(a, b - K + 1), b + 1)) for a, b in zip(starts, ends)]
from evaluate import batched_greedy_generate  # noqa: E402
from target_demo_attention import build_code_once_plan  # noqa: E402
from tinytransformer import TinyTransformer, TinyTransformerConfig  # noqa: E402

assert torch.cuda.is_available()
assert (CODE, CROSS_KEYS, DEMO_READS) == ("once", "end", "pair"), "run under MDLARC_NEO_CODE=once with end and pair"
print("sequence format", GROUP_SEQUENCE_FORMAT, "| code tokens a pair", K)
NOISE = 0.08                                                # bf16 kernels on different batch layouts round differently
rng = random.Random(0)
grid = lambda h, w: [[rng.randrange(10) for _ in range(w)] for _ in range(h)]  # noqa: E731
tasks = [
    ([{"input": [[1, 2], [3, 4]], "output": [[2, 1], [4, 3]]}, {"input": [[3, 5, 5]], "output": [[5, 5, 3]]}, {"input": [[7], [8]], "output": [[7], [8]]}],
     {"input": [[5, 6, 1]], "output": [[1, 6, 5]]}),
    ([{"input": [[9]], "output": [[9, 9]]}, {"input": [[2, 2]], "output": [[2, 2, 2, 2]]}],
     {"input": [[4, 1]], "output": [[4, 1, 4, 1]]}),
    ([{"input": grid(9, 8), "output": grid(9, 8)}, {"input": grid(7, 10), "output": grid(7, 10)}, {"input": grid(10, 10), "output": grid(6, 6)}, {"input": grid(5, 9), "output": grid(8, 4)}],
     {"input": grid(9, 9), "output": grid(9, 9)}),
]

# 0. the index lists
for demos, target in tasks:
    tokens, sep = encode_context(demos, target)
    plan = build_code_once_plan(tokens, torch.tensor([0, len(tokens)], dtype=torch.int32), torch.tensor([sep + 1]))
    ends = (tokens[: sep + 1] == END_PAIR_TOKEN_ID).nonzero().flatten().tolist()
    assert len(ends) == len(demos) and int(tokens[0]) == START_TOKEN_ID
    assert plan["demo_rows"].tolist() == list(range(1, ends[-1] + 1)), "the programmer pass must hold exactly the demonstration tokens"
    starts = [1] + [e + 1 for e in ends[:-1]]
    assert plan["pair_cu"].tolist() == [0] + [e for e in ends], "one varlen segment a demonstration pair"
    places = [i for pair in code_places(ends) for i in pair]
    assert [int(plan["demo_rows"][i]) for i in plan["code_in_demo"]] == places, "the code is read at the last K tokens of each pair"
    kept = [0] + places + list(range(ends[-1] + 1, len(tokens)))
    assert plan["exec_rows"].tolist() == kept, "the executor pass must hold START, the code tokens, the target input and output"
    assert [kept[i] for i in plan["code_in_exec"]] == places and plan["code_in_exec"].tolist() == list(range(1, len(places) + 1))
    assert int(plan["exec_sep"][0]) == sep - (ends[-1] - len(places)) and int(plan["exec_max"]) == len(kept)
    cross = plan["exec_layout"]["split_target_demo_layout"]["cross"]
    assert cross["k"].tolist() == plan["code_in_exec"].tolist(), "the executor's lookup must read exactly the pinned code tokens"
    assert sorted(cross["q"].tolist()) == [0] + list(range(len(places) + 1, len(kept))), "every token outside the demonstrations uses the lookup"
    assert starts == [1 + s for s in plan["pair_cu"].tolist()[:-1]]
print("0. index lists of the programmer pass and the executor pass are right")

torch.manual_seed(0)
model = TinyTransformer(TinyTransformerConfig(d_model=96, n_heads=4, d_ff=192, n_layers=4, num_examples=2, num_task_embedding_latents=3,
                                              task_embeddings=False, FA=2, dropout=0, embedding_dropout=0, attention_dropout=0, n_predict=4,
                                              attention_pattern="pair_group", split_target_demo_attention=True,
                                              loop_iterations=3, loop_start_layer=1, loop_end_layer=3)).cuda().bfloat16().eval()
with torch.no_grad():                                       # the gate of the demo lookup starts closed; open it so the lookup matters
    for p in model.parameters():
        if p.dim() >= 1:
            p.add_(torch.randn_like(p) * 0.05)

recorded = []
original_codes_from = model._codes_from


def recording_codes_from(states):
    codes = original_codes_from(states)
    if codes.requires_grad:
        codes.retain_grad()
    recorded.append(codes)
    return codes


model._codes_from = recording_codes_from


def inputs(demos, target):
    tokens, sep = encode_context(demos, target)
    pos = compute_positions_3d(tokens[None]).cuda()
    padded = dict(input_ids=tokens[None].cuda(), example_ids=torch.tensor([0], device="cuda"), sep_indices=torch.tensor([sep], device="cuda", dtype=torch.int32), positions_3d=pos)
    packed = dict(padded, input_ids=tokens.cuda(), positions_3d=pos[0], cu_seqlens=torch.tensor([0, len(tokens)], device="cuda", dtype=torch.int32), max_seqlen=len(tokens))
    return tokens, sep, padded, packed


def run(kind, demos, target):
    """logits [tokens, vocab] and the codes [pairs, d] of one task under one implementation."""
    tokens, sep, padded, packed = inputs(demos, target)
    recorded.clear()
    with torch.no_grad():
        if kind == "dense":
            logits = model(**padded)["logits"][0]
        else:
            tt.CODE_PASSES = kind
            logits = model(**packed)["logits"]
    assert len(recorded) == 1, f"{kind}: the codes must be computed exactly once a forward, found {len(recorded)}"
    return logits.float(), recorded[0].float()


saved = {}
singles = {}
for n, (demos, target) in enumerate(tasks):
    tokens, sep, _, _ = inputs(demos, target)
    ends = (tokens[: sep + 1] == END_PAIR_TOKEN_ID).nonzero().flatten().tolist()
    outside = torch.tensor([0] + list(range(ends[-1] + 1, len(tokens))))    # START, the target input, the target output
    out = {kind: run(kind, demos, target) for kind in ("dense", "full", "split")}
    for kind in ("full", "split"):
        d_logits = float((out[kind][0][outside] - out["dense"][0][outside]).abs().max())
        d_codes = float((out[kind][1] - out["dense"][1]).abs().max())
        assert out[kind][1].shape == (sum(len(pair) for pair in code_places(ends)), 96)
        assert d_logits < NOISE and d_codes < NOISE, f"task {n}: {kind} differs from the dense reference: logits {d_logits:.4f}, codes {d_codes:.4f}"
        print(f"1. task {n}: packed {kind:5s} vs dense: logits outside the demonstrations differ by at most {d_logits:.4f}, codes by {d_codes:.4f}")
    dropped = torch.tensor([i for i in range(1, ends[-1] + 1) if not any(i in pair for pair in code_places(ends))])
    assert dropped.numel() == 0 or float(out["split"][0][dropped].abs().max()) == 0.0, "the split form returns zeros at the dropped demonstration tokens"
    first = len(code_places(ends)[0])                       # the codes of the first pair come first
    saved[n] = out["dense"][0][outside].cpu()

    # 2. a pair's code depends on that pair alone
    base = out["split"][1]
    edited = [dict(d, input=[list(r) for r in d["input"]]) for d in demos]
    edited[0]["input"][0][0] = (edited[0]["input"][0][0] + 3) % 10
    moved = run("split", edited, target)[1]
    assert float((moved[:first] - base[:first]).abs().max()) > 0.01, "an edit inside a pair must move that pair's code"
    assert float((moved[first:] - base[first:]).abs().max()) < NOISE, "an edit inside one pair must not move another pair's code"
    other_target = dict(target, input=[[(c + 5) % 10 for c in r] for r in target["input"]])
    same = run("split", demos, other_target)
    assert float((same[1] - base).abs().max()) < NOISE, "the target input must not move any code"
    assert float((same[0][outside] - out["split"][0][outside]).abs().max()) > 0.01, "the target input must move the target logits"
    moved_dense = run("dense", edited, target)[1]
    assert float((moved_dense[first:] - out["dense"][1][first:]).abs().max()) < NOISE and float((moved_dense[:first] - out["dense"][1][:first]).abs().max()) > 0.01
    print(f"2. task {n}: a code moves with its own pair ({float((moved[:first] - base[:first]).abs().max()):.3f}), not with another pair "
          f"({float((moved[first:] - base[first:]).abs().max()):.4f}) or the target input ({float((same[1] - base).abs().max()):.4f})")

    # 3. the loss trains the first pass through the codes
    for kind in ("full", "split"):
        _, _, _, packed = inputs(demos, target)
        tt.CODE_PASSES = kind
        recorded.clear()
        model.zero_grad(set_to_none=True)
        loss = model(**packed)["loss"]
        loss.backward()
        grad = recorded[0].grad
        assert grad is not None and float(grad.float().abs().sum()) > 0, f"{kind}: no gradient reaches the codes"
        embed_grad = model.token_embedding.weight.grad
        assert embed_grad is not None and bool(torch.isfinite(embed_grad.float()).all())
    print(f"3. task {n}: the loss sends a gradient into the codes in both packed forms")

    # 4. decoding reads what the forward reads
    tt.CODE_PASSES = "split"
    prompt = tokens[: sep + 1].tolist()
    generated = batched_greedy_generate(model, [prompt], [0], torch.device("cuda"), max_new_tokens=12)[0]
    new = generated[len(prompt):]
    # A random model may write <start> or <end_pair>; what follows such a token is not a well-formed target output (the position
    # counters restart), so the comparison stops at the first one: its prediction still counts, the tokens after it do not.
    cut = next((i for i, t in enumerate(new) if t in (START_TOKEN_ID, END_PAIR_TOKEN_ID)), len(new) - 1)
    new = new[: cut + 1]
    full = torch.tensor(prompt + new[:cut], dtype=torch.long)       # the inputs that the predictions 0 .. cut need
    fpos = compute_positions_3d(full[None]).cuda()
    again = dict(input_ids=full.cuda(), example_ids=torch.tensor([0], device="cuda"), sep_indices=torch.tensor([sep], device="cuda", dtype=torch.int32),
                 positions_3d=fpos[0], cu_seqlens=torch.tensor([0, len(full)], device="cuda", dtype=torch.int32), max_seqlen=len(full))
    with torch.no_grad():
        logits = model(**again)["logits"].float()
    first = logits[len(prompt) - 1: len(full)].argmax(-1).tolist()
    top2 = logits[len(prompt) - 1: len(full)].topk(2, dim=-1).values
    clear = [i for i, g in enumerate((top2[:, 0] - top2[:, 1]).tolist()) if g >= 0.06]
    assert all(new[i] == first[i] for i in clear), "the split-cache decode and the packed forward disagree at a position with a clear best token"
    print(f"4. task {n}: decoded {len(new)} tokens; {len(clear)} positions have a clear best token and all agree with the packed forward")
    singles[n] = (prompt, new, set(clear))

# 5. the three tasks in one packed batch
parts = [inputs(demos, target) for demos, target in tasks]
lengths = [len(p[0]) for p in parts]
batch = dict(input_ids=torch.cat([p[0] for p in parts]).cuda(), example_ids=torch.tensor([0, 0, 0], device="cuda"),
             sep_indices=torch.tensor([p[1] for p in parts], device="cuda", dtype=torch.int32),
             positions_3d=torch.cat([p[3]["positions_3d"] for p in parts]),
             cu_seqlens=torch.tensor([0, lengths[0], lengths[0] + lengths[1], sum(lengths)], device="cuda", dtype=torch.int32), max_seqlen=max(lengths))
for kind in ("full", "split"):
    tt.CODE_PASSES = kind
    recorded.clear()
    with torch.no_grad():
        logits = model(**batch)["logits"].float()
    assert recorded[0].shape[0] == sum(len(pair) for p in parts for pair in code_places((p[0][: p[1] + 1] == END_PAIR_TOKEN_ID).nonzero().flatten().tolist()))
    offset = 0
    for n, p in enumerate(parts):
        ends = (p[0][: p[1] + 1] == END_PAIR_TOKEN_ID).nonzero().flatten().tolist()
        outside = torch.tensor([0] + list(range(ends[-1] + 1, lengths[n])))
        diff = float((logits[offset: offset + lengths[n]][outside].cpu() - saved[n]).abs().max())
        assert diff < NOISE, f"{kind}: task {n} in a batch differs from the same task alone by {diff:.4f}"
        offset += lengths[n]
    print(f"5. packed {kind}: the three tasks in one batch give the logits of the single runs")

# 7. prompts of different lengths decoded in one batch (left padding in the prompt pass) give the single-prompt decodes
together = batched_greedy_generate(model, [singles[n][0] for n in singles], [0] * len(singles), torch.device("cuda"), max_new_tokens=12)
for n, generated in enumerate(together):
    prompt, alone, clear = singles[n]
    new = generated[len(prompt):]
    differ = [i for i, (a, b) in enumerate(zip(new, alone)) if a != b]              # alone stops at the first <start> or <end_pair>
    assert not differ or differ[0] not in clear, f"task {n}: the batched decode leaves the single decode at position {differ[0]}, which has a clear best token"
    print(f"7. task {n}: decoded in a batch of three prompts, " + ("the same tokens as alone" if not differ else f"same up to a tie at position {differ[0]}"))

# 6. the whole model compiled as one graph, the way training runs it (compile_scope: model), in the split form.
#    aot_eager runs the traced graph with the ordinary kernels: it must reproduce the eager forward, which shows the trace has the
#    same logic. inductor generates its own half-precision kernels: its logits are reported and held to a loose bound, far below
#    the difference a wrong index list makes (above 1 in the mode comparison).
from train import _enable_compile_scalar_capture  # noqa: E402
_enable_compile_scalar_capture()
model._codes_from = original_codes_from
tt.CODE_PASSES = "split"
for backend, bound in (("aot_eager", 1e-3), ("inductor", 0.25)):
    compiled = torch.compile(model, backend=backend)
    for n, (demos, target) in enumerate(tasks + tasks[:1]):                  # the first task again: a second call of the same shapes
        tokens, sep, _, packed = inputs(demos, target)
        ends = (tokens[: sep + 1] == END_PAIR_TOKEN_ID).nonzero().flatten().tolist()
        outside = torch.tensor([0] + list(range(ends[-1] + 1, len(tokens))))
        with torch.no_grad():
            eager = model(**packed)["logits"].float()[outside].cpu()
        model.zero_grad(set_to_none=True)
        out = compiled(**packed)
        logits = out["logits"].detach().float()[outside].cpu()
        diff, dense_diff = float((logits - eager).abs().max()), float((logits - saved[n % len(tasks)]).abs().max())
        assert diff < bound, f"{backend}: compiled split forward differs from the eager one by {diff:.4f} on task {n}"
        out["loss"].backward()
        assert all(q.grad is not None and bool(torch.isfinite(q.grad).all()) for q in model.parameters() if q.requires_grad), "a parameter has no finite gradient"
        print(f"6. {backend}, task {n % len(tasks)}: compiled split forward vs eager {diff:.4f}, vs the dense reference {dense_diff:.4f}; every parameter has a finite gradient")
    batch_out = compiled(**batch)
    assert bool(torch.isfinite(batch_out["loss"]))
    print(f"6. {backend}: compiled split forward runs on the three-task batch, loss", round(float(batch_out["loss"]), 4))
    del compiled
    torch._dynamo.reset()
torch.save({"mode": "code once", "logits": saved}, sys.argv[2])
print("checks passed under MDLARC_NEO_CODE=once")
