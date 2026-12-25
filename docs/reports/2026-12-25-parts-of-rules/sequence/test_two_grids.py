"""The switch on, CPU, tiny models with random weights.   usage: test_two_grids.py <src of the changed tree> [codes|vectors] [all|step]
 1 tokens, positions and roles of a worked example, and of 3,000 random sequences against a plain reading grid by grid; left padding; tokens of an unfinished answer
 2 an ordinary pair in a sequence that also has two-grid pairs is read as if it stood alone
 3 dense, packed in two passes and packed split give one answer, one loss and one gradient; the gradient is that of finite differences
 4 what is read: the second grid of a demonstration moves its own pair's program and no other; that of the question moves no program, but the answer; which grid is which matters; no token reads a later answer token
 5 decoding token by token (kept keys and values, unequal prompts in one batch, ordinary and two-grid ones) gives the numbers of the full pass
 6 off: such a pair is refused        7 the practice questions: right, told, joinings kept back        8 the training batch: the batch itself unchanged, steps added, gradients everywhere"""
import json, os, random, subprocess, sys; sys.dont_write_bytecode = True
src = sys.argv[1]; PROGRAM = sys.argv[2] if len(sys.argv) > 2 else "codes"; READ = sys.argv[3] if len(sys.argv) > 3 else "all"; HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.update(MDLARC_NEO_CROSS_KEYS="end", MDLARC_NEO_DEMO_READS="pair", MDLARC_NEO_CODE="once", MDLARC_NEO_PROGRAM=PROGRAM, MDLARC_NEO_PROGRAM_READ=READ, MDLARC_NEO_BOOK_ENTRIES="16", MDLARC_NEO_BOOK_SIZE="8", MDLARC_NEO_TWO_GRIDS="12", MDLARC_GATHER_ACCUMULATE="native", CUDA_VISIBLE_DEVICES="")
sys.path[:0] = [src, HERE]
import torch, numpy as np; torch.set_num_threads(4); torch.compile = lambda fn, **k: fn
torch.Tensor.float = torch.Tensor.double                                             # the network turns positions and codes in single precision; here all of it is double, so that a real difference stands out from rounding
import common, evaluate, tinytransformer as tt, stand_in
from common import BESIDE, END_PAIR_TOKEN_ID as END, IO_SEPARATOR_TOKEN_ID as SEP, NEXT_LINE_TOKEN_ID as NL, START_TOKEN_ID as START, compute_positions_3d, encode_context
from group_attention import role_positions
rng = random.Random(0); grid = lambda h=None, w=None: [[rng.randrange(10) for _ in range(w)] for _ in range(h)] if h else grid(rng.randint(1, 6), rng.randint(1, 6))  # noqa: E731

# 1 ------------------------------------------------------------------------------------------------------------------------------------------------------------------
own, written, answer = [[0, 2, 0], [2, 2, 0], [0, 0, 3]], [[0, 2, 0], [2, 2, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, 0], [0, 0, 3]]
demo, ask = {"beside": own, "input": written, "output": answer}, {"beside": [[4, 0]], "input": [[4, 0]]}; plain = {"input": [[7]], "output": [[8]]}
tokens, sep = encode_context([demo, plain], ask); pos = compute_positions_3d(tokens[None]); role = role_positions(pos, pos[:, sep:sep + 1, 2])[0, :, 2]
names = {START: "START", NL: "/", SEP: "SEP", END: "END"}
print(" ".join(names.get(t, str(t)) for t in tokens.tolist())); print("grid number", pos[0, :, 2].tolist()); print("role       ", role.tolist())
assert sep == len(tokens) - 1 and role.tolist() == [0] + [5] * 12 + [1] * 12 + [2] * 12 + [1] * 2 + [2] * 2 + [7] * 3 + [3] * 3
def plainly(pairs):
    """[(token, x, y, role)] grid by grid, without the model's code."""
    out = [(START, 0, 0, 0)]
    for i, p in enumerate(pairs):
        last = i == len(pairs) - 1
        for key, r, closing in (("beside", 7 if last else 5, SEP), ("input", 3 if last else 1, SEP), ("output", 4 if last else 2, END)):
            for y, row in enumerate(p.get(key) or ()):
                for x, v in enumerate(row): out.append((v, x, y, r))
                out.append((closing if y == len(p[key]) - 1 else NL, len(row), y, r))
    return out
def some_pair(two=None, output=True):
    p = {"input": grid(), **({"output": grid()} if output else {})}
    return {"beside": grid(), **p} if (rng.random() < 0.5 if two is None else two) else p
for n in range(3000):
    pairs = [some_pair() for _ in range(rng.randint(0, 5))] + [some_pair(output=rng.random() < 0.7)]; want = plainly(pairs); tokens, sep = encode_context(pairs[:-1], pairs[-1])
    pad = rng.randint(0, 5); ids = torch.cat((torch.full((pad,), END), tokens)); mask = torch.arange(len(ids)) >= pad; pos = compute_positions_3d(ids[None], mask[None]); assert (pos[0, :pad] == 0).all()
    got = role_positions(pos, pos[:, pad + sep:pad + sep + 1, 2])[0, pad:]
    assert [(t, *p) for t, p in zip(tokens.tolist(), got.tolist())] == want, (n, pairs)
    if "output" in pairs[-1]:                                                       # an answer that is not finished
        cut = rng.randint(sep + 1, len(tokens)); assert torch.equal(compute_positions_3d(tokens[None, :cut]), pos[:, pad:pad + cut])
print("1 positions and roles: 3,000 random sequences as read grid by grid")

# models --------------------------------------------------------------------------------------------------------------------------------------------------------------
def model(seed=1, **more):
    torch.manual_seed(seed)
    m = tt.TinyTransformer(tt.TinyTransformerConfig(**{**dict(d_model=96, n_heads=4, d_ff=192, n_layers=4, num_examples=2, num_task_embedding_latents=3, task_embeddings=False, FA=2, dropout=0, embedding_dropout=0, attention_dropout=0,
        n_predict=4, attention_pattern="pair_group", split_target_demo_attention=True, loop_iterations=3, loop_start_layer=1, loop_end_layer=3, loop_exit_weight=0.3), **more}))
    with torch.no_grad():
        for n, p in m.named_parameters():
            if not n.startswith("program."): p.add_(torch.randn_like(p) * 0.05)
        m.loop_input_scale.fill_(0.3); m.lm_head.weight.mul_(5)
    return m.double().eval()
def packed(questions, device="cpu"):
    seqs = [encode_context(d, t) for d, t in questions]; cu = np.cumsum([0] + [len(t) for t, _ in seqs])
    return dict(input_ids=torch.cat([t for t, _ in seqs]), example_ids=torch.zeros(len(seqs), dtype=torch.long), sep_indices=torch.tensor([s for _, s in seqs], dtype=torch.int32), cu_seqlens=torch.tensor(cu, dtype=torch.int32),
                positions_3d=torch.cat([compute_positions_3d(t[None])[0] for t, _ in seqs]), max_seqlen=max(len(t) for t, _ in seqs))
kernel = lambda m, on: (stand_in.install(tt, m), setattr(m, "_has_varlen_flash_attention", lambda: on))  # noqa: E731
def run(m, questions, form):
    kernel(m, form != "dense"); tt.CODE_PASSES = "split" if form == "dense" else form; r = m(**packed(questions)); tt.CODE_PASSES = "split"; return r
answers = lambda questions: torch.cat([torch.arange(len(t)) >= s for t, s in (encode_context(d, q) for d, q in questions)])  # noqa: E731
Q = [([some_pair(True), some_pair(True)], some_pair(True)), ([some_pair(False), some_pair(True), some_pair(False)], some_pair(True)), ([some_pair(True)], some_pair(False)), ([some_pair(False), some_pair(False)], some_pair(False)), ([], some_pair(True))]
near = lambda a, b, tol=1e-9: torch.testing.assert_close(a, b, rtol=tol, atol=tol)  # noqa: E731
m = model()
# 2
def programs(m, demos):
    seen = []; before = m._write_codes; m._write_codes = lambda e: (seen.append(before(e)) or seen[-1])
    run(m, [(demos, plain)], "split"); del m._write_codes; return seen[0][0]
for two, one in ((some_pair(True), some_pair(False)) for _ in range(5)): near(programs(m, [two, one])[1], programs(m, [one])[0]); near(programs(m, [one, two])[1], programs(m, [two])[0])
print("2 a pair's program is the same alone and beside pairs of the other form")
# 3
forms = {f: run(m, Q, f) for f in ("dense", "full", "split")}; keep = answers(Q); grads = {}
for f, r in forms.items():
    near(r["logits"][keep], forms["dense"]["logits"][keep]); near(r["loss"], forms["dense"]["loss"])
    m.zero_grad(); r["loss"].backward(); grads[f] = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
assert all(torch.isfinite(g).all() for g in grads["split"].values()); [near(grads[f][n], g) for f in ("full", "split") for n, g in grads["dense"].items()]
missing = [n for n, p in m.named_parameters() if p.requires_grad and (n not in grads["split"] or not grads["split"][n].any())]; print("3 dense, full and split agree on logits, loss and", len(grads["split"]), "gradients; parameters without one:", missing)
if PROGRAM == "vectors":                                                             # the codebook's choice is a jump, so only the run without it has a finite difference everywhere
    r = random.Random(1); worst = 0
    for name, p in m.named_parameters():
        if name not in grads["split"]: continue
        i = r.randrange(p.numel()); flat = p.data.view(-1); old = flat[i].item(); step = 1e-5 if p.dtype == torch.float64 else 3e-3; vals = []            # the tree keeps the program itself in single precision
        for s in (step, -step): flat[i] = old + s; vals.append(float(run(m, Q, "split")["loss"].detach()))
        flat[i] = old; slope = (vals[0] - vals[1]) / (2 * step); g = float(grads["split"][name].view(-1)[i]); worst = max(worst, abs(slope - g) / max(1e-3, abs(slope)))
        assert abs(slope - g) <= 1e-4 * max(1, abs(slope)) + 1e-6, (name, slope, g)
    print("  finite differences: one number in each of", len(grads["split"]), "parameters, largest relative difference", f"{worst:.1e}")
# 4
def changed(p, key): q = json.loads(json.dumps(p)); q[key][0][0] = (q[key][0][0] + 1) % 10; return q
demos, q = [some_pair(True), some_pair(False), some_pair(True)], some_pair(True); usual = programs(m, demos); logit = lambda d, t: run(m, [(d, t)], "split")["logits"][answers([(d, t)])]  # noqa: E731
raw = lambda d: run(m, [(d, plain)], "split")["code_raw"]  # noqa: E731
a, b = raw(demos), raw([changed(demos[0], "beside"), *demos[1:]]); assert (a[0] != b[0]).any(); near(a[1:], b[1:], 1e-12)
assert (raw([dict(demos[0], beside=demos[0]["input"], input=demos[0]["beside"])]) != raw([demos[0]])).any()
kernel(m, True); assert torch.equal(run(m, [(demos, q)], "split")["code_raw"], run(m, [(demos, changed(q, "beside"))], "split")["code_raw"])
base = logit(demos, q); moved = (logit(demos, changed(q, "beside")) - base).abs().max(-1).values; assert (moved > 1e-6).all(), moved
ordinary = logit(demos, {k: v for k, v in q.items() if k != "beside"}); assert (ordinary - base).abs().max() > 1e-3
assert (logit(demos, dict(q, beside=q["input"], input=q["beside"])) - base).abs().max() > 1e-3
longer = dict(q, output=grid(4, 4)); later = changed(longer, "output"); later = json.loads(json.dumps(longer)); later["output"][3][3] = (later["output"][3][3] + 1) % 10
near(logit(demos, longer)[:-2], logit(demos, later)[:-2], 1e-12)
print("4 what is read is what should be")
# 5
prompts = [encode_context(d, {k: v for k, v in t.items() if k != "output"})[0].tolist() for d, t in Q] + [encode_context(*[(d, {k: v for k, v in t.items() if k != "output"}) for d, t in [([some_pair(True) for _ in range(3)], some_pair(True))]][0])[0].tolist()]
full_of = lambda m, s: (lambda t, sep: m(input_ids=t, example_ids=torch.zeros(1, dtype=torch.long), sep_indices=torch.tensor([sep], dtype=torch.int32), cu_seqlens=torch.tensor([0, len(t)], dtype=torch.int32), positions_3d=compute_positions_3d(t[None])[0], max_seqlen=len(t))["logits"])(torch.tensor(s), max(i for i, x in enumerate(s) if x == SEP))  # noqa: E731
steps_checked = 0
for native in (False, True):
    kernel(m, native); told = []; before = m.forward_generate
    m.forward_generate = lambda *a, **k: (told.append(before(*a, **k)) or told[-1])
    kept = [];  original = evaluate._split_decode_step
    def noted(model, next_token, logits, generated, *rest): kept.append(logits.clone()); original(model, next_token, logits, generated, *rest)
    evaluate._split_decode_step = noted
    out = evaluate.batched_greedy_generate(m, prompts, [(0, 0)] * len(prompts), torch.device("cpu"), max_new_tokens=25, temperature=0.0, decode_cache="split"); evaluate._split_decode_step = original; del m.forward_generate
    kernel(m, True)
    for row, (prompt, got) in enumerate(zip(prompts, out)):
        new = got[len(prompt):] if got[: len(prompt)] == prompt else got; assert new, "nothing written"
        text = prompt + new
        # random weights write any token, START and a separator too. Decoding gives every written token the answer's role whatever it is, so the full pass is given that as well
        state, p = torch.tensor([[0, 0, int(compute_positions_3d(torch.tensor([prompt]))[0, -1, 2]) + 1]], dtype=torch.int32), []
        for t in new: state, at = evaluate._grid_update(state, torch.tensor([t]), START, SEP, END, NL); at[0, 2] = int(compute_positions_3d(torch.tensor([prompt]))[0, -1, 2]) + 1; p.append(at[0])
        positions = torch.cat((compute_positions_3d(torch.tensor([prompt]))[0], torch.stack(p).to(torch.int32)))
        r = m(input_ids=torch.tensor(text), example_ids=torch.zeros(1, dtype=torch.long), sep_indices=torch.tensor([len(prompt) - 1], dtype=torch.int32), cu_seqlens=torch.tensor([0, len(text)], dtype=torch.int32), positions_3d=positions, max_seqlen=len(text))["logits"]
        for i, t in enumerate(new):
            assert int(r[len(prompt) - 1 + i].argmax()) == t, (row, i)
            near(kept[i][row, -1], r[len(prompt) - 1 + i], 1e-8); steps_checked += 1
print("5 decoding token by token:", len(prompts), "prompts, both prompt passes,", steps_checked, "steps, the logits of the full pass; an answer:", out[0][len(prompts[0]):][:12] if out[0][: len(prompts[0])] == prompts[0] else out[0][:12])
# 6
code = "import sys; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1]); import common\ntry: common.encode_context([], {'beside': [[1]], 'input': [[2]]})\nexcept ValueError as e: print('6 off:', e)"
print(subprocess.run([sys.executable, "-B", "-c", code, src], env={k: v for k, v in os.environ.items() if k != "MDLARC_NEO_TWO_GRIDS"}, capture_output=True, text=True).stdout.strip()); 
# 7
import two_grids as T, collections, time
s = T.steps(); t0 = time.time(); n = 3000; count, same_pairs, tok = collections.Counter(), 0, []
for seed in range(n):
    q = s.draw_numbers(seed); i = q["second"]; count[T.SECOND[i][0]] += 1; count["shown", len(q["shown"])] += 1
    assert len({s.bank.task[g] for g, _ in (*q["shown"], q["asked"])}) == len(q["shown"]) + 1 and not any(T.apart(s.selections[k], T.SECOND[i]) for _, k in (*q["shown"], q["asked"]))
    for at in (*q["shown"], q["asked"]):
        p = s.pair(at, i); x, w, y = (np.array(p[k]) for k in ("beside", "input", "output")); shown = w != np.bincount(x.ravel(), minlength=10).argmax(); assert x.shape == w.shape and (w[shown] == x[shown]).all()
        act = T.SECOND[i]
        if act[0] == "crop": r, c = np.flatnonzero(shown.any(1)), np.flatnonzero(shown.any(0)); assert np.array_equal(y, x[r[0]:r[-1] + 1, c[0]:c[-1] + 1])
        else: assert np.array_equal(y, np.where(shown, act[1] if act[0] == "paint" else np.bincount(x.ravel(), minlength=10).argmax(), x))
        tok.append([g.size + g.shape[0] for g in (x, w, y)])
    count["selections differ"] += len({k for _, k in (*q["shown"], q["asked"])}) > 1
for seed in range(200): q = s.draw_numbers(seed, True); assert T.apart(s.selections[q["asked"][1]], T.SECOND[q["second"]])
print("7", n, "practice questions right:", dict(count), "| tokens a pair, beside/input/output", np.mean(tok, 0).round(1).tolist(), "|", len(s.selections), "selections,", sum(T.apart(k, a) for k in s.selections for a in T.SECOND), "of", len(s.selections) * len(T.SECOND), "joinings kept back |", round(1000 * (time.time() - t0) / n, 1), "ms each")
# 8
class Data(common.ARCExampleDataset): pass
from pathlib import Path
ds = Data(Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_s42/assets/challenges.json"), splits=("train",), attention_pattern="pair_group", training_demo_schedule="half_or_more", augmentation_sampling_mode="context_palette", seed=42)
short = sorted(ds.examples, key=lambda e: e.seq_len)[:400:50]; turn = lambda e: (torch.tensor([*random.Random(e.task_id).sample(range(10), 10), 10, 11, 12, 13]), random.Random(e.task_id).randrange(8))  # noqa: E731
A = common.collate_examples(short, ds, augment_selector=turn); ds.two_grids = 12; B = common.collate_examples(short, ds, augment_selector=turn); k, m_ = len(short), int(A["cu_seqlens"][-1])
assert len(B["cu_seqlens"]) - 1 == 2 * k and torch.equal(A["input_ids"], B["input_ids"][:m_]) and torch.equal(A["positions_3d"], B["positions_3d"][:m_]) and torch.equal(A["sep_indices"], B["sep_indices"][:k])
for j in range(k, 2 * k):
    a, b = B["cu_seqlens"][j:j + 2].tolist(); ids, p, sep = B["input_ids"][a:b], B["positions_3d"][a:b], int(B["sep_indices"][j]); demos_ = int((ids[: sep + 1] == END).sum())
    assert torch.equal(p, compute_positions_3d(ids[None])[0]) and int((ids == SEP).sum()) == 2 * (demos_ + 1) and ids[sep] == SEP and int((ids[sep + 1:] == SEP).sum()) == 0 and len({*p[p[:, 2] >= BESIDE][:, 2].tolist()}) == demos_ + 1
    raw_q = T.sequence(ds, short[j - k], turn(short[j - k])[1], turn(short[j - k])[0])[0]; assert torch.equal(raw_q, ids)
m = model(2); m.train(); kernel(m, True); r = m(**{x: B[x] for x in ("input_ids", "example_ids", "dihedral_ids", "sep_indices", "positions_3d", "cu_seqlens", "max_seqlen", "prefix_layout")}); r["loss"].backward()
free = m(**{x: B[x] for x in ("input_ids", "example_ids", "dihedral_ids", "sep_indices", "positions_3d", "cu_seqlens", "max_seqlen")}); near(r["loss"], free["loss"], 1e-6 if PROGRAM == "codes" else 1e-3)
bad = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]; assert not bad, bad
print("8 a batch of", k, "ordinary sequences and", k, "steps:", m_, "+", int(B["cu_seqlens"][-1]) - m_, "tokens, the ordinary ones unchanged; loss", round(float(r["loss"].detach()), 3), "and all gradients finite")
print("ALL PASSED", PROGRAM, READ)
