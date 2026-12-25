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
Under MDLARC_NEO_PROGRAM_WRITE=executed the same holds, 3. with the runs on the pairs being given the codes written so far, and before all that, in
full precision on the CPU with padded SDPA in place of the varlen kernel (`cpu` as a second argument stops there):
 14. the four forms, the prompt pass of decoding among them, write the program that a plain loop over single pairs writes, which shares no index
     list, kept key or kernel with the model and asks the model's own dense forward, on the question `the pair after itself`, what is missing
 15. with nothing missing a later code depends on the pair's input alone, not on the output's content or size; the first code depends on both
 16. a program is the same whatever the other pairs, the test input and the test output are, the last two to the last digit
 17. in training the runs on the pairs are without dropout and pass no gradient; every parameter gets one, the same with autocast's cache
 18. under MDLARC_NEO_PROGRAM_LEFT=random as many tokens are shown, from the pair's own output, others at every step
 19. a model cast to half precision, as evaluation does, writes to the last digit the programs that training's arithmetic writes, through the packed
     forward and the prompt pass of decoding, and is the cast model again afterwards
 20. a vector that lies on the mean of the vectors gives a bounded gradient
and in 9. the compiled model takes batches of other shapes without compiling again
Under MDLARC_NEO_PROGRAM_CODES=n above 1 the same holds, "code t" being the n codes of iteration t, and besides
 21. iteration t is given the sum of its own n codes, each through the matrix of its slot, worked out here by a plain loop; at the same seed slot 1, the
     blank and the codebook start as with one code an iteration, and what an iteration reads starts at the same size
 22. another vector at one slot of one iteration moves what that iteration reads and nothing else, and no state before that iteration; two slots
     that change codes read otherwise
 23. in a program put together from two readings (spliced_programs.py) the n codes of the operation's iteration 1 stand in iteration 1
Under MDLARC_NEO_ARGUMENT=colour the same holds, and 24. works out by a plain loop which of the ten colours or none every place names and adds that colour's own embedding to the code; besides
 25. a place made to name none hands over its code alone, one made to name another colour moves what its own iteration reads and nothing else, and the answer
For every form but `executed`, before all that, in full precision on the CPU with SDPA in place of the varlen kernel (`cpu` as a second argument stops there):
 24. what the executor reads is what a plain loop over single pairs gives; dense, packed in two passes, packed and split, and a padded batch give the same
     logits; decoding a padded batch token by token, with evaluate.py's own step, gives the logits of the full pass at every token
"""
import contextlib
import copy
import random
import sys

import torch
import torch.nn.functional as F

CPU_ONLY = "cpu" in sys.argv[2:]
torch.set_num_threads(min(torch.get_num_threads(), 8))
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.055)         # it runs beside a training
sys.path[:0] = [sys.argv[1], "/home/minjun_dev/toy-NEO/src"]
import common  # noqa: E402
import tinytransformer as tt  # noqa: E402
from common import BOOK_ENTRIES, BOOK_SIZE, END_PAIR_TOKEN_ID, GROUP_SEQUENCE_FORMAT, PROGRAM, PROGRAM_FEED, PROGRAM_LENGTH, PROGRAM_READ, PROGRAM_WRITE, START_TOKEN_ID, compute_positions_3d, encode_context  # noqa: E402
from components.codes import VQ  # noqa: E402
from evaluate import batched_greedy_generate  # noqa: E402
from neo_program import Program  # noqa: E402
from tinytransformer import TinyTransformer, TinyTransformerConfig  # noqa: E402

assert (torch.cuda.is_available() or CPU_ONLY) and PROGRAM in ("vectors", "codes")
WITH_BOOK = PROGRAM == "codes"
SLOTS = getattr(common, "PROGRAM_CODES", 1)                 # codes an iteration
ARGUMENT = getattr(common, "ARGUMENT", "off") != "off"      # a colour or none beside every code
MORE = dict(slots=SLOTS) if SLOTS > 1 else {}
EXECUTED = PROGRAM_WRITE == "executed"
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
SETTING = dict(d_model=96, n_heads=4, d_ff=192, n_layers=4, num_examples=2, num_task_embedding_latents=3, task_embeddings=False, FA=2, dropout=0,
               embedding_dropout=0, attention_dropout=0, n_predict=4, attention_pattern="pair_group", split_target_demo_attention=True,
               loop_iterations=3, loop_start_layer=1, loop_end_layer=3, loop_exit_weight=0.3)


def ends_of(tokens, sep):
    return (tokens[: sep + 1] == END_PAIR_TOKEN_ID).nonzero().flatten().tolist()


def inputs(demos, target, device="cuda"):
    tokens, sep = encode_context(demos, target)
    pos = compute_positions_3d(tokens[None]).to(device)
    padded = dict(input_ids=tokens[None].to(device), example_ids=torch.tensor([0], device=device), sep_indices=torch.tensor([sep], device=device, dtype=torch.int32), positions_3d=pos)
    packed = dict(padded, input_ids=tokens.to(device), positions_3d=pos[0], cu_seqlens=torch.tensor([0, len(tokens)], device=device, dtype=torch.int32), max_seqlen=len(tokens))
    return tokens, sep, padded, packed


@contextlib.contextmanager
def replaced(owner, name, new):
    """The method `name` of a model or a program is `new(the method, *arguments)` for a while."""
    before = getattr(owner, name)
    setattr(owner, name, lambda *a, **k: new(before, *a, **k))
    try:
        yield
    finally:
        delattr(owner, name)


def check_executed():
    """14 to 18, see the top."""
    slots, loops, wrong = common.PROGRAM_SLOTS, min(common.PROGRAM_WRITE_LOOPS, 3), common.PROGRAM_LEFT == "wrong"

    def fresh(**more):
        torch.manual_seed(1)
        model = TinyTransformer(TinyTransformerConfig(**dict(SETTING, **more)))
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.dim() >= 1 and not name.startswith("program."):
                    p.add_(torch.randn_like(p) * 0.05)
            model.loop_input_scale.fill_(0.3)
            for block in model.blocks:                      # or a token residual left out would not show
                block.token_input_skip_scale.fill_(0.5)
            model.lm_head.weight.mul_(9)                    # so that the executor believes a part of the output tokens
            if wrong:
                model.program.drafted.fill_(3.0)
        model.program.centre.copy_(0.05 * torch.randn(1, BOOK_SIZE))
        return model.eval()

    model = fresh()
    program = model.program
    assert program.shared and program.read.shape == (1, 96, BOOK_SIZE) and program.steps == 3

    def forward(kind, demos, target, grad=False):
        _, _, padded, packed = inputs(demos, target, "cpu")
        tt.CODE_PASSES = "split" if kind == "dense" else kind
        with torch.set_grad_enabled(grad):
            return model(**(padded if kind == "dense" else packed))

    def decoding(model, demos, target):
        """What the prompt pass of decoding writes, padded on the left as a shorter prompt in a batch is."""
        tokens, sep, _, _ = inputs(demos, target, "cpu")
        pos, pad, told = compute_positions_3d(tokens[None])[:, : sep + 1], 3, []
        with torch.no_grad(), replaced(model, "_write_executed_flat", lambda original, *a, **k: told.append(original(*a, **k)) or told[-1]):
            model.forward_generate(F.pad(tokens[None, : sep + 1], (pad, 0), value=END_PAIR_TOKEN_ID), torch.tensor([0]), positions_3d=F.pad(pos, (0, 0, pad, 0)),
                                   attention_mask=F.pad(torch.ones(1, sep + 1, dtype=torch.bool), (pad, 0), value=False))
        return told[0][1]

    def believed(pair, codes):
        """What the executor gives every token of the pair's output after codes 1 and 2 (iterations, output tokens, tokens there are): the early exits
        of the model's dense forward on the question `the pair, after the pair as its one demonstration`, with these codes handed over."""
        tokens, sep, padded, _ = inputs([pair], pair, "cpu")
        got = {}
        model.train()                                       # the early exits exist in training only; there is no dropout in this model
        with torch.no_grad(), replaced(model, "_write_executed_flat", lambda *_, **__: (codes, {})), \
                replaced(model, "_loop_exit_loss", lambda _, states, *__: got.update(e=torch.stack([model.lm_head(s)[0] for s in states]))):
            model(**padded)
        model.eval()
        return got["e"][:, sep: len(tokens) - 1].softmax(-1)

    def layer(block, h, residual, places, reads):
        h = h * block.hidden_state_scale + residual * block.token_input_skip_scale
        q, k, v = block.attention.qkv_proj(block.ln_1(h)).view(len(h), 3, 4, 24).permute(1, 2, 0, 3)
        cos, sin = (table[None] for table in block.attention.rope.tables(places))
        turned = lambda x: x * cos + torch.stack((-x[..., 1::2], x[..., ::2]), -1).flatten(-2) * sin  # noqa: E731
        weight = (turned(q) @ turned(k).transpose(1, 2) / 24 ** 0.5).masked_fill(~reads, float("-inf")).softmax(-1)
        h = h + block.attention.out_proj((weight @ v).transpose(0, 1).reshape(len(h), 96))
        return h + block.ff(block.ln_2(h))

    def last_state(h, residual, places, cut):
        """The programmer over one pair's rows, the last of which writes: the first `cut` rows, the input, read each other, the rest reads all."""
        reads = torch.ones(len(h), len(h), dtype=torch.bool)
        reads[:cut, cut:] = False
        first, second, third, last = model.blocks
        h = before = layer(first, h, residual, places, reads)
        for n in range(loops):
            h = h + (model.loop_input_scale * F.rms_norm(before, (96,)) if n else 0)
            h = layer(third, layer(second, h, residual, places, reads), residual, places, reads)
        return (layer(last, h, residual, places, reads) if loops == 3 else h)[-1]

    def by_hand(pair, drawn):
        """One pair's vectors, codes and numbers of missing tokens. drawn: for the control, which output tokens are drawn at each step."""
        tokens, _, _, _ = inputs([pair], pair, "cpu")
        end = ends_of(tokens, len(tokens))[0]
        ids, places = tokens[1: end + 1], compute_positions_3d(tokens[None])[0][1: end + 1].clone()
        cut = int((ids == common.IO_SEPARATOR_TOKEN_ID).nonzero()[0]) + 1
        places[:, 2] = torch.where(torch.arange(len(ids)) < cut, 1, 2)
        residual = model.token_embedding(ids)
        states = model.input_norm(residual)
        home = torch.stack((places[0, 0], places[0, 1], places[-1, 2]))
        raws, picks, missing, codes = [], [], [], [F.rms_norm(program.blank, (96,))]

        def choose(state):
            raws.append(F.rms_norm(state, (96,)) @ program.read[0])
            vector = F.normalize(raws[-1] - program.centre[0], dim=-1)
            if WITH_BOOK:
                picks.append(int((F.normalize(program.codes, dim=-1) @ vector).argmax()))
                vector = F.normalize(program.codes[picks[-1]], dim=-1)
            codes.append(F.rms_norm(vector @ program.write, (96,)))

        choose(last_state(states, residual, places, cut))
        for t in (1, 2):
            p = believed(pair, torch.stack(codes + codes[:1] * (3 - t))[None])[t - 1]
            right = p.gather(1, ids[cut:, None])[:, 0]
            left = [i for i in right.argsort(stable=True).tolist() if right[i] < 0.5]
            missing.append(len(left))
            left = (left if wrong else drawn[t - 1][: len(left)])[:slots]
            rows = [(states[cut + i] + (program.drafted * model.input_norm(model.token_embedding.weight[p[i].argmax()]) if wrong else 0), residual[cut + i], places[cut + i]) for i in left]
            rows += [(program.nothing, torch.zeros(96), home)] * (slots - len(left)) + [(states[-1], residual[-1], home)]
            choose(last_state(*(torch.cat((given[:cut], torch.stack(extra))) for given, extra in zip((states, residual, places), zip(*rows))), cut))
        return torch.stack(raws), picks, missing

    apart, table = 0.0, []
    for n, (demos, target) in enumerate(TASKS):
        shown = []

        def noting(original, write, *a):
            got = original(write, *a)
            shown.append((write, *got[0], got[1]))
            return got

        with replaced(model, "_left_over", noting):
            split = forward("split", demos, target)
        tokens, sep, _, _ = inputs(demos, target, "cpu")
        forms = {"split": split, "dense": forward("dense", demos, target), "full": forward("full", demos, target), "decoding": decoding(model, demos, target)}
        for p, pair in enumerate(demos):
            write = shown[0][0]
            first_output = int(write["row"][p, 0])
            drawn = [[int(r) - first_output for r in rows[p][open_[p]]] for _, rows, open_, _, _ in shown]
            assert all(len(set(d)) == len(d) == min(slots, int(m[p])) and all(0 <= i < int(write["there"][p].sum()) for i in d) for d, (*_, m) in zip(drawn, shown))       # 18.
            with torch.no_grad():
                raw, picks, missing = by_hand(pair, drawn)
            for kind, out in forms.items():
                assert out["code_left"][p].tolist() == missing and (not WITH_BOOK or out["code_chosen"][p].tolist() == picks), (n, p, kind, out["code_left"][p].tolist(), missing)
                apart = max(apart, float((out["code_raw"][p] - raw).abs().max()))
            table.append((missing, int(write["there"][p].sum())))
        if not wrong:
            assert any(not torch.equal(shown[0][1][p], shown[1][1][p]) for p in range(len(demos))), "the control must draw anew at every step"
        outside = torch.tensor([0] + list(range(ends_of(tokens, sep)[-1] + 1, len(tokens))))
        for kind in ("dense", "full"):
            assert float((forms[kind]["logits"].reshape(-1, 14)[outside] - split["logits"][outside]).abs().max()) < 2e-3
    assert apart < 1e-4, apart
    assert any(0 < m < size for missing, size in table for m in missing) and any(m > slots for missing, _ in table for m in missing) or slots > 81, table
    print(f"14. in full precision all four forms write the program written by hand, vectors within {apart:.1e}; missing after codes 1 and 2, of the output's tokens: "
          + " ".join(f"{a}/{b} of {size}" for (a, b), size in table))

    # 15. nothing missing
    demos, target = TASKS[2]
    raw_of = lambda ds, t=target: forward("split", ds, t)["code_raw"]  # noqa: E731
    changed = lambda output: [dict(demos[0], output=output)] + demos[1:]  # noqa: E731
    size = (len(demos[0]["output"]), len(demos[0]["output"][0]))
    base = raw_of(demos)
    with replaced(model, "_left_over", lambda original, *a: (lambda got: ((got[0][0], torch.zeros_like(got[0][1]), got[0][2]), got[1]))(original(*a))):
        done = raw_of(demos)
        for what, output in (("content", grid(*size)), ("size", grid(3, 5))):
            moved = (raw_of(changed(output)) - done)[0].abs().amax(-1).tolist()
            assert moved[0] > 0.05 and max(moved[1:]) == 0.0, (what, moved)
            print(f"15. nothing missing, another output {what}: vector 1 moves by {moved[0]:.2f}, vectors 2 and 3 by {max(moved[1:]):.1f}")
    moved = (raw_of(changed(grid(*size))) - base)[0].abs().amax(-1).tolist()
    assert min(moved) > 1e-3, moved

    # 16. nothing from elsewhere
    other = dict(target, input=[[(c + 5) % 10 for c in r] for r in target["input"]])
    assert torch.equal(raw_of(demos, dict(target, output=grid(4, 7))), base) and torch.equal(raw_of(demos, other), base)
    beside = max(float((a - b).abs().max()) for a, b in ((raw_of([demos[0], TASKS[0][0][1], demos[2]])[[0, 2]], base[[0, 2]]), (raw_of(demos[1:]), base[1:])))
    assert beside < 1e-5, beside                            # not to the last digit: padding to another length rounds differently
    print(f"16. another test output or input leaves every vector as it is to the last digit, other pairs beside it within {beside:.0e}")

    # 17. training
    model = fresh(dropout=0.5, embedding_dropout=0.5, attention_dropout=0.5).train()
    program = model.program

    def twice(original, *a, **k):
        got = original(*a, **k)
        model.eval()
        calm = original(*a, **k)
        model.train()
        flat = lambda x: [x] if torch.is_tensor(x) else [u for part in x for u in flat(part)]  # noqa: E731
        assert all(torch.equal(u, w) and not u.requires_grad for u, w in zip(flat(got), flat(calm)))
        runs.append(1)
        return got

    runs = []
    with replaced(model, "_run_code", twice), replaced(model, "_start_run", twice):
        forward("split", demos, target)
        one, two = (forward("split", demos, target)["code_raw"] for _ in range(2))
    assert len(runs) == 3 * 3 and float((one - two).abs().max()) > 1e-3, "the programmer itself keeps its dropout"
    model = fresh().train()
    grads = []
    for cache in (True, False):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache):
            out = forward("split", *TASKS[0], grad=True)
        out["loss"].backward()
        dead = [k for k, q in model.named_parameters() if q.requires_grad and (q.grad is None or not bool(torch.isfinite(q.grad).all()) or float(q.grad.abs().sum()) == 0)]
        assert not dead, dead
        grads.append({k: q.grad.clone() for k, q in model.named_parameters() if q.requires_grad})
    assert all(torch.allclose(grads[0][k], grads[1][k], rtol=0.05, atol=1e-4 + 0.05 * float(grads[1][k].abs().max())) for k in grads[0])
    print("17. in training the runs on the pairs are without dropout and gradient; every parameter gets a gradient, the same with autocast's cache")

    # 19. evaluation writes what training wrote
    model = trained = fresh()
    cast = copy.deepcopy(trained).to(dtype=torch.bfloat16)
    cast_weights = {k: v.clone() for k, v in cast.state_dict().items()}
    apart, plain = 0.0, copy.deepcopy(trained).to(dtype=torch.bfloat16)
    plain._full_precision = None
    for demos, target in TASKS:
        got = {}
        for name, model in (("training", trained), ("cast", cast), ("plain", plain)):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=name == "training"):
                got[name] = forward("split", demos, target), decoding(model, demos, target)
        for one, two in zip(got["training"], got["cast"]):
            assert all(torch.equal(one[k], two[k]) for k in ("code_raw", "code_left", "code_chosen") if k in one), "a cast model writes another program than training"
        apart = max(apart, float((got["plain"][0]["code_raw"] - got["training"][0]["code_raw"]).abs().max()))
    assert apart > 0 and all(torch.equal(v, cast_weights[k]) for k, v in cast.state_dict().items()) and cast.lm_head.weight.dtype == torch.bfloat16
    assert cast.to(dtype=torch.float32)._full_precision is None
    print(f"19. a model cast to half precision writes the programs of training to the last digit; by its own rounded weights and states the vectors would move by up to {apart:.3f}")

    # 20. no gradient without bound
    states = torch.randn(3, 96, requires_grad=True)
    program = trained.program
    program.centre.copy_(program.write_step(states[:1], 0)[-1])
    read, *_ = program.write_step(states, 0)
    grad = torch.autograd.grad((read * torch.randn(3, 96)).sum(), states)[0].norm(dim=1)
    ratio = float(grad[0] / grad[1:].max())
    assert bool(torch.isfinite(read).all() and torch.isfinite(grad).all()) and ratio < (1e4 if WITH_BOOK else 1e8), grad
    print(f"20. a vector on the mean: its gradient is {ratio:.0f} times that of the others")


def by_segment(self, queries, keys, values, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p, is_causal):
    """The varlen kernel as one call of torch's own attention a segment."""
    out, q_ends, k_ends = [], cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for a, b, c, d in zip(q_ends[:-1], q_ends[1:], k_ends[:-1], k_ends[1:]):
        mask = torch.arange(d - c)[None] <= torch.arange(b - a)[:, None] + (d - c) - (b - a) if is_causal else None
        q, k, v = (part.transpose(0, 1)[None] for part in (queries[a:b], keys[c:d], values[c:d]))
        out.append(F.scaled_dot_product_attention(q, k, v, attn_mask=mask)[0].transpose(0, 1))
    return torch.cat(out)


def check_exact():
    """24, see the top."""
    import evaluate
    from target_demo_attention import choose_kv_cache_kernel, split_prompt_cache
    torch.manual_seed(11)
    model = TinyTransformer(TinyTransformerConfig(**SETTING))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 1 and not name.startswith("program."):
                p.add_(torch.randn_like(p) * 0.05)
    program, at_once, iterations = model.program, model.program.at_once, 3
    program.centre.copy_(0.05 * torch.randn(program.centre.shape))
    if program.past is not None:
        program.past.data.copy_(torch.randn(96, 96) * 96 ** -0.5)
    model.eval()
    kept, states, names = [], [], []
    part_of = "finish" if PROGRAM_WRITE == "each" else "forward"

    def noted(original, *a, **k):
        kept.append(original(*a, **k))
        states.append(a[0])
        return kept[-1]

    def named_by_loop(state):
        """The colour every place of one pair names, from the final state of its end token, one of eleven cosines at a time."""
        unit = lambda v: v / v.square().mean().sqrt()  # noqa: E731
        colours = [unit(c) for c in model.token_embedding.weight[:10]]
        keys, picks = [c @ program.key for c in colours] + [program.none[0]], []
        for place in range(program.steps):
            asked = unit(state) @ program.ask[place]
            cosines = [float(asked @ k / asked.norm() / k.norm()) for k in keys]
            picks.append(cosines.index(max(cosines)))
        return picks, [colours[p] if p < 10 else torch.zeros(96) for p in picks]

    def by_loop(raw, state=None):
        """What the executor must be given for one pair (1 + iterations, width), and its codes, from its vectors (codes, size), one code at a time."""
        out, picks = [program.blank / program.blank.square().mean().sqrt()], []
        rows = [[] for _ in range(iterations)]
        for place, vector in enumerate(raw - program.centre):
            vector = vector / vector.norm()
            if WITH_BOOK:
                lengths = [float(code @ vector / code.norm()) for code in program.codes]
                picks.append(lengths.index(max(lengths)))
                vector = program.codes[picks[-1]] / program.codes[picks[-1]].norm()
            for t in (range(iterations) if at_once else [place // SLOTS]):
                rows[t].append(vector @ (program.write[place] if at_once else program.write[place % SLOTS] if SLOTS > 1 else program.write))
        assert all(len(r) == (len(raw) if at_once else SLOTS) for r in rows)
        if ARGUMENT:
            for row, colour in zip(rows, named_by_loop(state)[1]):
                row.append(colour)
        return torch.stack(out + [sum(r) / sum(r).square().mean().sqrt() for r in rows]), picks

    sizes, worst = [], dict(program=0.0, forms=0.0, batch=0.0, decode=0.0)
    with torch.no_grad(), replaced(program, part_of, noted):
        full, answers, prompts, alone_picks = [], [], [], []
        for demos, target in TASKS:
            tokens, sep, padded, packed = inputs(demos, target, "cpu")
            reads, picks = [], []
            for pair in demos:                              # each pair as the only demonstration of another question
                kept.clear()
                model(**inputs([pair], TASKS[1][1], "cpu")[2])
                read, _, chosen, raw, *picked = kept[0]
                got, codes = by_loop(raw[0], states[-1][0] if ARGUMENT else None)
                if ARGUMENT:
                    assert picked[0][0].tolist() == named_by_loop(states[-1][0])[0]
                    names.append(picked[0][0].tolist())
                assert not WITH_BOOK or chosen[0].tolist() == codes
                worst["program"] = max(worst["program"], float((read[0] - got).abs().max()))
                reads.append(got); picks.append(codes)
            kept.clear()
            dense = model(**padded)["logits"][0]
            logits = {"dense": dense}
            for form in ("full", "split"):
                tt.CODE_PASSES = form
                logits[form] = model(**packed)["logits"]
            assert len(kept) == 3
            for read, _, chosen, _, *picked in kept:
                assert not ARGUMENT or picked[0].tolist() == names[-len(demos):]
                worst["program"] = max(worst["program"], float((read - torch.stack(reads)).abs().max()))
                assert not WITH_BOOK or chosen.tolist() == picks
            outside = torch.tensor([0] + list(range(ends_of(tokens, sep)[-1] + 1, len(tokens))))
            worst["forms"] = max(worst["forms"], *(float((logits[f] - dense)[outside].abs().max()) for f in ("full", "split")))
            full.append(dense); prompts.append(tokens[: sep + 1].tolist()); answers.append(tokens[sep + 1:]); alone_picks += picks
            sizes.append(len(tokens))
        # a padded batch of the three
        parts = [inputs(demos, target, "cpu") for demos, target in TASKS]
        longest = max(sizes)
        kept.clear()
        out = model(input_ids=torch.stack([F.pad(p[0], (0, longest - len(p[0])), value=END_PAIR_TOKEN_ID) for p in parts]), example_ids=torch.zeros(3, dtype=torch.long),
                    attention_mask=torch.stack([torch.arange(longest) < len(p[0]) for p in parts]), sep_indices=torch.tensor([p[1] for p in parts], dtype=torch.int32),
                    positions_3d=torch.stack([F.pad(p[2]["positions_3d"][0], (0, 0, 0, longest - len(p[0]))) for p in parts]))["logits"]
        assert not WITH_BOOK or kept[0][2].tolist() == alone_picks
        worst["batch"] = max(float((row[: len(one)] - one).abs().max()) for row, one in zip(out, full))
        # and decoding: the true tokens are fed one by one through evaluate.py's prompt pass, cache and step
        many = max(map(len, answers))
        kept.clear()
        prompt = evaluate._prefill_prompts(model, prompts, [0] * 3, torch.device("cpu"), max_new_tokens=many, full_cache=False)
        assert len(kept) == 1 and (not WITH_BOOK or kept[0][2].tolist() == alone_picks) and (not ARGUMENT or kept[0][4].tolist() == names), "the prompt pass must write the programs of the full pass"
        layers, demo_lengths, target_lengths = split_prompt_cache(list(prompt.outputs["past_key_values"]), prompt.prompt_attention_mask, prompt.prompt_demo_mask,
                                                                  decode_slots=many + 1, cross=prompt.prompt_cross_mask)
        cache = (layers, demo_lengths, target_lengths, choose_kv_cache_kernel(torch.device("cpu"), layers[0][0].dtype, 24, 2))
        shared = dict(example_ids=prompt.example_ids, dihedral_ids=prompt.dihedral_ids, conditioning_embeds=prompt.conditioning_embeds, value_embeds=prompt.value_embeds)
        logits, generated, step = prompt.outputs["logits"][:, -1:].clone(), torch.zeros((3, many), dtype=torch.long), torch.zeros(1, dtype=torch.long)
        finished, state, done, compared = torch.zeros(3, dtype=torch.bool), prompt.initial_state.to(torch.int32).clone(), torch.zeros((), dtype=torch.bool), 0
        for i in range(many):
            for n, answer in enumerate(answers):
                if i < len(answer):                         # the logits that choose token i of the answer
                    worst["decode"] = max(worst["decode"], float((logits[n, 0] - full[n][len(prompts[n]) - 1 + i]).abs().max()))
                    compared += 1
            evaluate._split_decode_step(model, torch.tensor([int(a[i]) if i < len(a) else END_PAIR_TOKEN_ID for a in answers]), logits, generated, step, finished, state, cache, shared, done)
        assert compared == sum(map(len, answers)) and len(kept) == 1
    assert max(worst.values()) < 2e-3, worst
    if ARGUMENT:
        print(f"24. the colours named by the {len(names)} pairs, 10 for none: {names}")
    print(f"24. on the CPU in full precision: programs as a plain loop over single pairs writes them within {worst['program']:.0e}; dense, full and split forms within {worst['forms']:.0e}; "
          f"a padded batch within {worst['batch']:.0e} of the tasks alone; {compared} tokens decoded one by one in a padded batch within {worst['decode']:.0e} of the full pass")


if not EXECUTED and common.CROSS_TAIL == 1:
    before = tt.MultiHeadSelfAttention._apply_varlen_flash_attention, tt.MultiHeadSelfAttention._has_selected_varlen_flash_attention, tt.TinyTransformer._has_varlen_flash_attention
    tt.MultiHeadSelfAttention._apply_varlen_flash_attention = by_segment
    tt.MultiHeadSelfAttention._has_selected_varlen_flash_attention = tt.TinyTransformer._has_varlen_flash_attention = lambda self: True
    check_exact()
    tt.MultiHeadSelfAttention._apply_varlen_flash_attention, tt.MultiHeadSelfAttention._has_selected_varlen_flash_attention, tt.TinyTransformer._has_varlen_flash_attention = before
if EXECUTED:
    from target_demo_attention import attention_by_sdpa  # noqa: E402
    kernel, tt.MultiHeadSelfAttention._apply_varlen_flash_attention = tt.MultiHeadSelfAttention._apply_varlen_flash_attention, lambda self, **k: attention_by_sdpa(**k)
    check_executed()
    tt.MultiHeadSelfAttention._apply_varlen_flash_attention = kernel
    # In half precision the forms may round another token among the least believed ones, so from here on every output fits into the slots.
    TASKS[2] = ([dict(d, output=grid(3, 4)) for d in TASKS[2][0]], TASKS[2][1])
    assert common.PROGRAM_SLOTS >= 15
if CPU_ONLY:
    print(f"checks on the CPU passed under MDLARC_NEO_PROGRAM={PROGRAM}, written {PROGRAM_WRITE}")
    sys.exit()

# 1. against the lab's VQ
torch.manual_seed(3)
PLACES = 3 * SLOTS                                          # codes of a program of three iterations
part = Program(96, 3, BOOK_ENTRIES, BOOK_SIZE, **MORE)
part.centre.copy_(0.3 * torch.randn(PLACES, BOOK_SIZE))
lab = VQ(BOOK_ENTRIES, BOOK_SIZE, num_tokens=PLACES, stochastic=False, commitment_grad=True)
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
want = codes[chosen] @ part.write if SLOTS == 1 else torch.stack([sum(codes[chosen[:, t * SLOTS + k]] @ part.write[k] for k in range(SLOTS)) for t in range(3)], 1)
assert torch.allclose(read[:, 1:], F.rms_norm(want, (96,)), atol=1e-5), "the lookup must read exactly the chosen codes"
assert torch.allclose(read[:, 0], F.rms_norm(part.blank, (96,)).expand(40, 96), atol=1e-6)
weight = torch.randn(40, PLACES, BOOK_SIZE)                      # straight through: d(values)/d(vectors) is the identity
assert torch.allclose(torch.autograd.grad((theirs.values * weight).sum(), states, retain_graph=True)[0],
                      torch.autograd.grad((F.normalize(torch.einsum("pw,swc->psc", F.rms_norm(states, (96,)), part.read) - part.centre, dim=-1) * weight).sum(), states)[0], atol=1e-6)
print(f"1. choice, loss and gradients equal the lab VQ's; {len(chosen.unique())} of {BOOK_ENTRIES} codes chosen for 40 pairs")
if SLOTS > 1:                                               # 21. the start
    torch.manual_seed(7); single = Program(384, 6, 512, 32)
    torch.manual_seed(7); several = Program(384, 6, 512, 32, slots=SLOTS)
    assert torch.equal(several.read[::SLOTS], single.read) and torch.equal(several.write[0], single.write) and torch.equal(several.blank, single.blank) and torch.equal(several.codes, single.codes)
    assert several.read.shape == (6 * SLOTS, 384, 32) and several.write.shape == (SLOTS, 32, 384) and several.centre.shape == (6 * SLOTS, 32)
    many = torch.randn(400, 384)
    sizes = []
    for one in (single, several):
        with torch.no_grad():
            got, loss, *_ = one(many)
        sizes.append((float(got[:, 1:].square().mean().sqrt()), float(got[:, 1:].abs().mean()), float(loss)))
    assert all(abs(a - b) < 0.02 * a for a, b in zip(*sizes)), sizes
    print(f"21. at one seed slot 1, the blank and the codebook start as with one code; what an iteration reads has the same size (mean square root, mean size) and the codebook loss the same value: {sizes}")

# 1. the running means and shares
for batches in (1, 4):
    other = Program(96, 3, BOOK_ENTRIES, BOOK_SIZE, **MORE)
    places, picks = torch.randn(PLACES, BOOK_SIZE), torch.zeros(6, PLACES, dtype=torch.long)
    first = other.count(places.expand(6, -1, -1) + 1.0, picks, batches)
    assert torch.allclose(other.centre, places + 1.0, atol=1e-6) and first.shape == (PLACES, BOOK_ENTRIES) and first[:, 0].tolist() == [6] * PLACES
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
if hasattr(corners, "slots"):                               # which codes count as shared with two codes an iteration: made-up counts of 6 iterations, rows iteration 1 slot 1, iteration 1 slot 2, ..
    two = Program(96, 6, 64, 8, slots=2)                    # two rows use all 64 codes, every other one code 0 alone, so code 0 is shared in both slots
    for rows, want in (((0, 3), "shared=64/64 shared_within_slots=2/128 shared_by_slots=64/64"),        # slot 1 of iteration 1 and slot 2 of iteration 2: two different vectors for the executor
                       ((0, 2), "shared=64/64 shared_within_slots=65/65 shared_by_slots=1/64"),         # slot 1 of iterations 1 and 2: the same vector twice
                       ((0, 1), "shared=1/64 shared_within_slots=2/128 shared_by_slots=64/64")):        # both slots of iteration 1
        counts = torch.zeros(12, 64)
        counts[:, 0] = counts[list(rows)] = 5.0
        text = two.report(counts)
        assert " ".join(w for w in text.split() if w.startswith("shared")) == want, (rows, text)
    print("11. a code in use at two iterations counts as shared within the slots only where the same slot writes it")

torch.manual_seed(0)
model = TinyTransformer(TinyTransformerConfig(**SETTING)).cuda()
with torch.no_grad():                                       # the gate of the demo lookup starts closed; open it so the lookup matters
    for name, p in model.named_parameters():
        if p.dim() >= 1 and not name.startswith("program."):
            p.add_(torch.randn_like(p) * 0.05)
PAST = getattr(model.program, "past", None) is not None     # MDLARC_NEO_PROGRAM_PAST=1: iteration t reads code t and, through a matrix that starts at zero, the sum of the codes before it
if PAST:
    assert bool((model.program.past == 0).all())
    model.program.past.data.copy_(torch.randn(96, 96) * 96 ** -0.5)      # filled, so that it matters here
CODES = (PROGRAM_LENGTH or 3) * SLOTS                       # codes a program has, and what the module must have been built with
assert model.program.steps == CODES and model.program.at_once == (3 if PROGRAM_READ == "all" else 0) and model.program.write.dim() == (3 if PROGRAM_READ == "all" or SLOTS > 1 else 2) and getattr(model.program, "slots", 1) == SLOTS
model.program.centre.copy_(0.05 * torch.randn(CODES, BOOK_SIZE)[: len(model.program.centre)])
full = {k: v.clone() for k, v in model.program.state_dict().items()}
model = model.bfloat16().eval()
assert all(v.dtype == full[k].dtype and (v.dtype == torch.float32 or k == "batches_seen") and torch.equal(v, full[k]) for k, v in model.program.state_dict().items())
assert model.token_embedding.weight.dtype == torch.bfloat16
print("2. the program keeps full precision in a model cast to half precision")

LAYERS = len(model.layer_schedule)                          # 1 + 3 * 2 + 1 = 8 applications: iteration 0, 1, 1, 2, 2, 3, 3, 0
WANT = [0, 1, 1, 2, 2, 3, 3, 0]
EACH = PROGRAM_WRITE == "each"
FIRST = LAYERS - 1 if EACH else LAYERS                      # applications in the pass that writes: written step by step, it ends with the loop
RUNS = {}                                                   # which of them run the program on the pairs, and the code each is given
if EXECUTED:                                                # code 1; the run up to the loop, an iteration with code 1 and the exit; code 2; an iteration with code 2 and the exit; code 3
    PASS = LAYERS if common.PROGRAM_WRITE_LOOPS >= 3 else 1 + 2 * common.PROGRAM_WRITE_LOOPS
    RUNS = dict(zip([*range(PASS, PASS + 4), *range(2 * PASS + 4, 2 * PASS + 7)], (0, 1, 1, 0, 2, 2, 0)))
    FIRST = 3 * PASS + len(RUNS)
seen, written, outputs_of, fed = [], [], [], []


def watch(block, original):
    def call(hidden_states, *args, code_pin=None, own_code=None, **kwargs):
        code = kwargs["pair_run"][1] if kwargs.get("pair_run") is not None else None if code_pin is None else code_pin[1]
        seen.append(None if code is None else code.detach().float().cpu())
        fed.append(None if own_code is None else own_code[2].detach().float().cpu())
        out = original(hidden_states, *args, code_pin=code_pin, own_code=own_code, **kwargs)
        outputs_of.append((out[0] if isinstance(out, tuple) else out).detach().float().cpu())
        return out
    return call


plain = [(b.forward, b.forward_with_cache) for b in model.blocks]


def given(read, t):
    """What a layer of iteration t must be handed, worked out here from the program (pairs, 1 + iterations, width)."""
    return F.rms_norm(read[:, t] + read[:, 1:t].sum(1) @ model.program.past.detach().float().cpu(), (96,)) if PAST and t > 1 else read[:, t]


def same(a, b):
    return torch.allclose(a, b, atol=1e-5) if PAST else torch.equal(a, b)


def watching(on):
    for b, (f, g) in zip(model.blocks, plain):
        b.forward, b.forward_with_cache = (watch(b, f), watch(b, g)) if on else (f, g)


part_of = "finish" if EACH or EXECUTED else "forward"                   # the method of the program that hands over what the executor reads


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


def nearest_two(raw):
    """How far apart in cosine the two nearest codes of a vector are, for the vector where they are closest."""
    two = (F.normalize(raw - model.program.centre, dim=-1) @ F.normalize(model.program.codes.float(), dim=-1).t()).topk(2, dim=-1).values
    return float((two[..., 0] - two[..., 1]).detach().min())


if WITH_BOOK:                                               # a vector halfway between two codes may take either after rounding; draw a codebook without one
    fixed = []
    if SLOTS > 1:                                           # many vectors, so many draws; written at the end they do not depend on the codebook, so one pass gives them
        for demos, target in TASKS:
            run("dense", demos, target)
            fixed.append(written[0][3].detach())
    for draw in range(100000 if SLOTS > 1 else 200):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1000 + draw)
            model.program.codes.data.copy_(F.normalize(torch.randn(BOOK_ENTRIES, BOOK_SIZE), dim=-1))
        leads = [nearest_two(raw) for raw in fixed]
        for demos, target in TASKS if not fixed else ():
            run("dense", demos, target)
            leads.append(nearest_two(written[0][3]))
        if min(leads) > (0.03 / SLOTS if SLOTS > 1 else 0.03):       # more vectors, and one of them lies near a middle more often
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
        assert len(seen) == FIRST + LAYERS and all(s is None for i, s in enumerate(seen[:FIRST]) if i not in RUNS), f"{kind}: the pass that writes the program must be given no code"
        assert all(torch.equal(seen[i], read[:, t]) for i, t in RUNS.items()), f"{kind}: a run on the pairs was given a code that is not its iteration's"
        assert all(same(s, given(read, t)) for s, t in zip(seen[FIRST:], WANT)), f"{kind}: a layer was given a code that is not its iteration's"
        assert all(o is None for o in fed[FIRST if EACH else 0:])                        # 13.
        assert not EACH or all(torch.allclose(o, given(read, 0 if PROGRAM_FEED == "blank" else max(t - 1, 0)), atol=1e-5 if PAST else 1e-6) for o, t in zip(fed[:FIRST], WANT)), f"{kind}: a pair does not read its own last code"
        if PROGRAM_READ == "all":                           # 12.
            values = F.normalize(written[0][3] - model.program.centre, dim=-1) if not WITH_BOOK else F.normalize(model.program.codes.float(), dim=-1)[written[0][2]]
            whole = F.rms_norm(sum(values[:, s] @ model.program.write[s] for s in range(CODES)), (96,)).float().cpu()
            assert values.shape[1] == CODES and all(torch.allclose(read[:, t], whole, atol=1e-4) for t in (1, 2, 3)), f"{kind}: an iteration does not read all codes"
        if SLOTS > 1:                                       # 21.
            values = F.normalize(written[0][3] - model.program.centre, dim=-1) if not WITH_BOOK else F.normalize(model.program.codes.float(), dim=-1)[written[0][2]]
            assert values.shape[1] == CODES
            for t in (1, 2, 3):
                whole = sum(values[:, (t - 1) * SLOTS + k] @ model.program.write[k] for k in range(SLOTS))
                assert torch.allclose(read[:, t], F.rms_norm(whole, (96,)).float().cpu(), atol=1e-4), f"{kind}: iteration {t} does not read the sum of its own codes"
        got[kind] = (logits[outside], written[0], out)
    model.train()
    out, _ = run("split", demos, target)                    # in training the early exits add the closing layer after iterations 1 and 2
    read = written[0][0].float().cpu()
    assert len(seen) == FIRST + LAYERS + 2 and all(torch.equal(s, read[:, 0]) for s in seen[-2:]), "the early exits must be given the blank"
    assert out["loop_exit_loss"] is not None
    model.eval()
    if PAST:                                                # the codes before are read, and only from iteration 2 on
        keep = model.program.past.data.clone()
        model.program.past.data.zero_()
        run("split", demos, target)
        assert all(torch.allclose(s, written[0][0].float().cpu()[:, t], atol=1e-5) for s, t in zip(seen[FIRST:], WANT)), "with the matrix at zero an iteration must read its own code alone"
        model.program.past.data.copy_(keep)
        assert min(float((given(read, t) - read[:, t]).abs().max()) for t in (2, 3)) > 0.05 and torch.equal(given(read, 1), read[:, 1])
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
    alone[n] = (got["split"][0], got["split"][1][2], got["split"][2].get("code_colour"))
    print(f"3, 4. task {n}: every layer was given its own code; logits differ from the dense form by at most "
          f"{max(float((got[k][0] - got['dense'][0]).abs().max()) for k in ('full', 'split')):.4f}" + (f"; programs {got['split'][1][2].tolist()}" if WITH_BOOK else ""))

    if ARGUMENT:                                            # 25.
        run("split", demos, target)
        first, picks = written[0][0].clone(), written[0][4].clone()
        assert torch.equal(got["split"][2]["code_colour"], picks)
        colours = F.rms_norm(model.token_embedding.weight[:10].float(), (96,))
        codes = F.normalize(model.program.codes.float(), dim=-1)[written[0][2]] @ model.program.write
        usual = model.program.pick
        for place in range(3):
            for other in (10, int(picks[0, place] + 1) % 10):
                def made(states, colours, place=place, other=other):
                    share, likely, picked = usual(states, colours)
                    share, picked = share.clone(), picked.clone()
                    share[:, place], picked[:, place] = F.one_hot(torch.tensor(other), 11).float().cuda(), other
                    return share, likely, picked
                model.program.pick = made
                _, logits = run("split", demos, target)
                del model.program.pick
                now = written[0][0]
                want = F.rms_norm(codes[:, place] + (colours[other] if other < 10 else 0), (96,))
                assert float((now[:, place + 1] - want).abs().max()) < 1e-5 and all(torch.equal(now[:, t], first[:, t]) for t in range(4) if t != place + 1)
                assert bool((picks[:, place] == other).all()) or float((logits[outside] - got["split"][0]).abs().max()) > 0.01, (place, other)
        print(f"25. task {n}: a place made to name none reads its code alone, one made to name another colour moves its own iteration and the answer")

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
    if SLOTS > 1:                                           # 22.
        run("split", demos, target)
        plain_read, plain_raw = written[0][0].clone(), written[0][3].clone()
        for place in range(CODES):
            t = place // SLOTS + 1
            model.program.read.data[place] *= -1
            run("split", demos, target)
            model.program.read.data[place] *= -1
            moved = (written[0][3] - plain_raw).abs().amax((0, 2)) > 0
            assert moved.tolist() == [p == place for p in range(CODES)], (place, moved)
            read_moved = (written[0][0] - plain_read).abs().amax((0, 2))
            assert read_moved[t] > 0.05 and float(read_moved.sum()) == float(read_moved[t]), (place, read_moved)
            changed = [float((a - b)[torch.tensor([0] + list(range(1 + len(demos), len(a))))].abs().max()) for a, b in zip(outputs_of[FIRST:], clean)]
            assert max(changed[:WANT.index(t)]) == 0.0 and min(changed[WANT.index(t):]) > 0.0, (place, changed)
        before = model.program.write.data.clone()
        model.program.write.data.copy_(before.flip(0))
        run("split", demos, target)
        model.program.write.data.copy_(before)
        assert float((written[0][0] - plain_read)[:, 1:].abs().amax((0, 2)).min()) > 0.05 and torch.equal(written[0][0][:, 0], plain_read[:, 0])
        print(f"22. task {n}: each of the {CODES} vectors moves its own iteration's reading alone, and no state before that iteration; slots that change places read otherwise")
        # 23. iteration 1 reads the last pair's codes of iteration 1, iterations 2 and 3 the other pairs' codes of iterations 1 and 2
        _, _, _, packed = inputs(demos, target)
        tt.CODE_PASSES = "split"
        layout = common.packed_prefix_layout_for_batch(packed["input_ids"].cpu(), packed["cu_seqlens"].cpu(), packed["sep_indices"].cpu(), "pair_group")
        layout["code_once_plan"]["code_place"] = torch.tensor([[0, 0, 1, 2]] * (len(demos) - 1) + [[0, 1, 0, 0]])
        for kept in (seen, written, outputs_of, fed):
            kept.clear()
        with torch.no_grad():
            model(**packed, prefix_layout=layout)
        blank = plain_read[0, 0]
        values = F.normalize(written[0][3] - model.program.centre, dim=-1) if not WITH_BOOK else F.normalize(model.program.codes.float(), dim=-1)[written[0][2]]
        whole = [F.rms_norm(sum(values[:, t * SLOTS + k] @ model.program.write[k] for k in range(SLOTS)), (96,)) for t in range(3)]
        want = {0: blank.expand(len(demos), 96), 1: torch.cat((blank.expand(len(demos) - 1, 96), whole[0][-1:])), **{t: torch.cat((whole[t - 2][:-1], blank[None])) for t in (2, 3)}}
        assert all(torch.allclose(s, want[t].float().cpu(), atol=1e-4) for s, t in zip(seen[FIRST:], WANT)) and len(seen) == FIRST + LAYERS
        print(f"23. task {n}: a program put together from two readings has all {SLOTS} codes of the operation's iteration 1 in iteration 1 and the task's codes one iteration later")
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
        grads = {k: getattr(model.program, k).grad for k in ("read", "write", "blank") + (("past",) if PAST else ()) + (("codes",) if WITH_BOOK else ())}
        assert all(grads[k] is not None and float(grads[k].abs().sum()) > 0 for k in grads if k != "codes"), kind
        if SLOTS > 1:                                       # every slot of every iteration hears from the answer
            assert grads["read"].shape[0] == CODES and bool((grads["read"].abs().sum((1, 2)) > 0).all()) and grads["write"].shape[0] == SLOTS and bool((grads["write"].abs().sum((1, 2)) > 0).all()), kind
        if WITH_BOOK:
            assert grads["codes"] is None or float(grads["codes"].abs().sum()) == 0
            out["code_loss"].backward()
            rows = model.program.codes.grad.abs().sum(1) > 0
            assert rows[out["code_chosen"].unique()].all() and int(rows.sum()) == len(out["code_chosen"].unique()), "only the chosen codes are pulled"
        assert bool(torch.isfinite(model.token_embedding.weight.grad.float()).all())
    model.eval()
    print(f"7. task {n}: the loss is the sum of its parts and reaches the pair's tokens, read, write and blank" + (f", at each of the {CODES} places and {SLOTS} slots" if SLOTS > 1 else "") + (" and the chosen codes" if WITH_BOOK else ""))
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
        assert not ARGUMENT or torch.equal(written[0][4], alone[n][2]), "the prompt pass must name the colours of the forward"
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
    assert all(new[i] == first[i] for i in clear), f"task {n}: the decode and the packed forward disagree at a position with a clear best token"
    single[n] = (prompt, new, set(clear))
    print(f"8. task {n}: {len(clear)} of {len(new)} decoded tokens have a clear best token and all agree with the packed forward")
# An untrained network may end one answer after a token or two, none of them clear; over the three tasks there has to be something to compare.
assert sum(len(clear) for *_, clear in single.values()) >= 8, "hardly any decoded token has a clear best token, so the decode was not checked"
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
named_alone = torch.cat([alone[n][2] for n in alone]) if ARGUMENT else None
for kind in ("full", "split"):
    tt.CODE_PASSES = kind
    with torch.no_grad():
        out = model(**batch)
    assert not WITH_BOOK or torch.equal(out["code_chosen"], chosen_alone)
    assert not ARGUMENT or torch.equal(out["code_colour"], named_alone)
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
        assert not ARGUMENT or torch.equal(out["code_colour"], named_alone)
        worst = against_alone(out["logits"].detach().float().cpu(), bound)
        out["loss"].backward()
        assert all(q.grad is not None and bool(torch.isfinite(q.grad).all()) for q in model.parameters() if q.requires_grad), "a parameter has no finite gradient"
    print(f"9. compiled with {backend}: logits within {worst:.4f}, every parameter has a finite gradient")
    if EXECUTED and backend == "inductor":
        import torch._dynamo.utils as dynamo  # noqa: E402
        layouts = [[0, 1], [2, 1], [0, 2], [1, 0], [2, 0]]
        graphs = []
        for some in layouts:
            sizes = [lengths[n] for n in some]
            out = compiled(input_ids=torch.cat([parts[n][0] for n in some]).cuda(), example_ids=torch.zeros(len(some), dtype=torch.long, device="cuda"),
                           sep_indices=torch.tensor([parts[n][1] for n in some], device="cuda", dtype=torch.int32), positions_3d=torch.cat([parts[n][3]["positions_3d"] for n in some]),
                           cu_seqlens=torch.tensor([0, sizes[0], sum(sizes)], device="cuda", dtype=torch.int32), max_seqlen=max(sizes))
            assert not WITH_BOOK or torch.equal(out["code_chosen"], torch.cat([alone[n][1] for n in some]))
            graphs.append(dynamo.counters["stats"]["unique_graphs"])
        assert graphs[-1] == graphs[-3], graphs
        print(f"9. batches of {len(layouts)} other shapes: graphs compiled so far {graphs}, none for the last two")
    torch._dynamo.reset()
print(f"checks passed under MDLARC_NEO_PROGRAM={PROGRAM}, read {PROGRAM_READ}, written {PROGRAM_WRITE}, fed {PROGRAM_FEED}, {CODES} codes" + (f", {SLOTS} an iteration" if SLOTS > 1 else "") + (", with the codes before" if PAST else ""))
