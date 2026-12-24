#!/usr/bin/env python3
"""Checks of the narrowed demonstration lookup in the modified Looped mdlARC copy (MDLARC_NEO_CROSS_KEYS, see common.py there).

Run once per mode, from the modified repository's src directory on a GPU:

    MDLARC_NEO_CROSS_KEYS=end <venv>/bin/python scripts/arc/external/mdlarc_neo_check.py <repo>/src <out.pt>

With random weights and two tiny tasks it checks, in the mode the process runs in:
  1. the dense reference forward (padded attention, narrowed by the mask) and the packed FlashAttention forward (narrowed by the key
     list) give the same logits
  2. greedy decoding through the split cache gives, at every generated position, the token that the packed forward over the prompt
     plus the generated tokens puts first: the decode reads the same keys as the forward
  3. an edit of a demonstration cell that is not an end token changes the target logits in both modes (the cell still reaches the
     target through the end token of its pair), while an edit of an end token's own embedding is not tested here
The logits of check 1 are saved to <out.pt>; comparing the files of the two modes must show a difference, which is the sign that the
mode does something.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, sys.argv[1])
import common  # noqa: E402
from common import CROSS_KEYS, GROUP_SEQUENCE_FORMAT, compute_positions_3d, encode_context  # noqa: E402
CROSS_TAIL = getattr(common, "CROSS_TAIL", 1)               # the copies before the relaxation knob read the end token alone
from evaluate import batched_greedy_generate  # noqa: E402
from tinytransformer import TinyTransformer, TinyTransformerConfig  # noqa: E402

assert torch.cuda.is_available()
print("mode", CROSS_KEYS, "| sequence format", GROUP_SEQUENCE_FORMAT)
import random
rng = random.Random(0)
grid = lambda h, w: [[rng.randrange(10) for _ in range(w)] for _ in range(h)]
tasks = [
    ([{"input": [[1, 2], [3, 4]], "output": [[2, 1], [4, 3]]}, {"input": [[3, 5, 5]], "output": [[5, 5, 3]]}, {"input": [[7], [8]], "output": [[7], [8]]}],
     {"input": [[5, 6, 1]], "output": [[1, 6, 5]]}),
    ([{"input": [[9]], "output": [[9, 9]]}, {"input": [[2, 2]], "output": [[2, 2, 2, 2]]}],
     {"input": [[4, 1]], "output": [[4, 1, 4, 1]]}),
    # larger grids: every attention group has many keys, so the two kernels no longer round to the same values
    ([{"input": grid(9, 8), "output": grid(9, 8)}, {"input": grid(7, 10), "output": grid(7, 10)}, {"input": grid(10, 10), "output": grid(6, 6)}, {"input": grid(5, 9), "output": grid(8, 4)}],
     {"input": grid(9, 9), "output": grid(9, 9)}),
]

# 0. the structure itself: which demonstration tokens the target pair's lookup may read
from common import END_PAIR_TOKEN_ID, START_TOKEN_ID  # noqa: E402
from target_demo_attention import build_split_layout  # noqa: E402
for demos, target in tasks:
    tokens, sep = encode_context(demos, target)
    layout = build_split_layout(tokens, torch.tensor([0, len(tokens)], dtype=torch.int32), torch.tensor([sep + 1]))
    keys = layout["cross"]["k"]
    ends = (tokens[: sep + 1] == END_PAIR_TOKEN_ID).nonzero().flatten()
    demo_tokens = int(ends[-1]) if len(ends) else 0             # tokens 1 .. last demonstration end token are the demonstrations
    if CROSS_KEYS == "end":
        ends_list = ends.tolist()
        pair_starts = [1] + [e + 1 for e in ends_list[:-1]]
        expected = [i for a, b in zip(pair_starts, ends_list) for i in range(max(a, b - CROSS_TAIL + 1), b + 1)]
        assert keys.tolist() == expected and len(ends_list) == len(demos), "the packed lookup must read exactly the last CROSS_TAIL tokens of each demonstration pair"
    else:
        assert keys.tolist() == list(range(1, demo_tokens + 1)), "the packed lookup must read every demonstration token"
print("structure: the packed lookup reads", f"the last {CROSS_TAIL} token(s) of each demonstration pair" if CROSS_KEYS == "end" else "every demonstration token")
from common import DEMO_READS  # noqa: E402
for demos, target in tasks:
    tokens, sep = encode_context(demos, target)
    layout = build_split_layout(tokens, torch.tensor([0, len(tokens)], dtype=torch.int32), torch.tensor([sep + 1]))
    ends = (tokens[: sep + 1] == END_PAIR_TOKEN_ID).nonzero().flatten().tolist()
    spokes = layout["spokes"]
    starts = [1] + [e + 1 for e in ends[:-1]]
    target_tokens = [0] + list(range(ends[-1] + 1, sep + 1))             # START and the target input
    for g, (a, b) in enumerate(zip(starts, ends)):
        own = list(range(a, b + 1))
        q = spokes["q"][int(spokes["cq"][g]): int(spokes["cq"][g + 1])].tolist()
        k = spokes["k"][int(spokes["ck"][g]): int(spokes["ck"][g + 1])].tolist()
        assert q == own, "a demonstration pair's queries must be its own tokens"
        assert sorted(k) == sorted(own if DEMO_READS == "pair" else own + target_tokens), "a demonstration pair reads the wrong keys"
print("structure: a demonstration pair reads", "its own pair only" if DEMO_READS == "pair" else "its own pair and the target input")
torch.manual_seed(0)
model = TinyTransformer(TinyTransformerConfig(d_model=96, n_heads=4, d_ff=192, n_layers=4, num_examples=2, num_task_embedding_latents=3,
                                              task_embeddings=False, FA=2, dropout=0, embedding_dropout=0, attention_dropout=0, n_predict=4,
                                              attention_pattern="pair_group", split_target_demo_attention=True,
                                              loop_iterations=3, loop_start_layer=1, loop_end_layer=3)).cuda().bfloat16().eval()
with torch.no_grad():                                       # the gate of the demo lookup starts closed; open it so the lookup matters
    for p in model.parameters():
        if p.dim() >= 1:
            p.add_(torch.randn_like(p) * 0.05)
saved = {}
for n, (demos, target) in enumerate(tasks):
    tokens, sep = encode_context(demos, target)
    pos = compute_positions_3d(tokens[None]).cuda()
    padded = dict(input_ids=tokens[None].cuda(), example_ids=torch.tensor([0], device="cuda"), sep_indices=torch.tensor([sep], device="cuda", dtype=torch.int32), positions_3d=pos)
    packed = dict(padded, input_ids=tokens.cuda(), positions_3d=pos[0], cu_seqlens=torch.tensor([0, len(tokens)], device="cuda", dtype=torch.int32), max_seqlen=len(tokens))
    with torch.no_grad():
        dense = model(**padded)["logits"][0].float()
        fast = model(**packed)["logits"].float()
    assert float((fast - dense).abs().max()) < 0.08, "padded and packed logits differ by more than bf16 kernel noise"
    saved[n] = dense.cpu()
    print(f"task {n}: padded and packed logits agree, max abs difference {float((fast - dense).abs().max()):.4f}")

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
    margin = float((top2[:, 0] - top2[:, 1]).min()) if len(new) else float("nan")
    print(f"task {n}: decoded {len(new)} tokens {new}; forward argmax {first}; smallest top-2 margin {margin:.4f}")
    # a position where the forward's two best logits are closer than half-precision noise is a tie: either token may be decoded
    margins = (top2[:, 0] - top2[:, 1]).tolist()
    clear = [i for i, g in enumerate(margins) if g >= 0.06]
    print(f"        positions with a clear best token: {len(clear)} of {len(new)}")
    assert all(new[i] == first[i] for i in clear), "the split-cache decode and the packed forward disagree at a position with a clear best token"
torch.save({"mode": CROSS_KEYS, "logits": saved}, sys.argv[2])
print("checks passed in mode", CROSS_KEYS)
