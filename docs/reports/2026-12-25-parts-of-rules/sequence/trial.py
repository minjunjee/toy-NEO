"""usage: trial.py <form> <steps> <out.json> [compile]   A trained checkpoint goes on training on the practice steps alone, real attention kernel, GPU 2, at most 5 GiB. Every form sees the same questions.
forms: written = the written grid is the input, the task's own input stands beside it; own = the other way round; joined = both in ONE grid, own left, a column of colour 5, written right (an ordinary pair);
marked = the task's own input with the chosen cells in a colour that the question does not show otherwise (an ordinary pair); alone = the written grid and nothing else (an ordinary pair; what can be guessed without the second grid)
Asked at the end: new questions on grids of 40 training tasks whose grids are not in this training, joinings of choice and act that were practised, and joinings that never were. Right = every token of the answer."""
import json, os, random, sys, time; sys.dont_write_bytecode = True
form, steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; comp = "compile" in sys.argv; HERE = os.path.dirname(os.path.abspath(__file__)); E = "/data/minjun_dev/toy-NEO/arc/external"
os.environ.update(json.load(open(E + "/mdl_work/neo_on_arc_base_spliced_off_s42/specs/neo/neo_on_arc_base_spliced_off_s42.environment.json")), CUDA_VISIBLE_DEVICES="GPU-37da427c-e23c-7d0f-9283-075083ce9ac9", MDLARC_NEO_BANK="0", MDLARC_NEO_TWO_GRIDS="12")
sys.path[:0] = [HERE + "/b/src", HERE]
import numpy as np, torch; torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(5.0 / (torch.cuda.get_device_properties(0).total_memory / 2**30)); torch.backends.cuda.matmul.allow_tf32 = True
import build, tinytransformer as tt, two_grids
from common import apply_dihedral_transform as turn, compute_positions_3d, encode_context, END_PAIR_TOKEN_ID as END
two_grids.CELLS_A_SEQUENCE = 700; A_STEP = 6
held = lambda task: random.Random("trial " + task).random() < 0.1                          # grids of these tasks are only asked at the end
learn, ask = two_grids.Steps(task_ok=lambda t: not held(t)), two_grids.Steps(task_ok=held)
def question(source, seed, kept=False):
    """(demonstrations, target, second step, does the choice cover several colours) in one turn and one colouring; the same for every form."""
    rng = random.Random(f"view {seed} {kept}")
    for again in range(1000):
        q = source.draw_numbers(seed * 1000 + again, kept); trio = [source.grids(at, q["second"]) for at in (*q["shown"], q["asked"])]
        free = [c for c in range(10) if all((g != c).all() for t in trio for g in t)]
        if free and max(max(g.shape) for t in trio for g in t) <= 14: break
    else: raise RuntimeError("no question")
    way, colour, mark = rng.randrange(8), np.array(rng.sample(range(10), 10)), rng.choice(free); pairs, several = [], False
    for own, written, answer in trio:
        ground = np.bincount(own.ravel(), minlength=10).argmax(); taken = written != ground; several = len(np.unique(own[taken])) > 1
        marked = np.where(taken, mark, own); own, written, answer, marked = (np.array(turn(colour[g].tolist(), way)) for g in (own, written, answer, marked))
        pairs.append({"written": dict(beside=own, input=written), "own": dict(beside=written, input=own), "alone": dict(input=written), "marked": dict(input=marked),
                      "joined": dict(input=np.concatenate((own, np.full((len(own), 1), 5), written), 1))}[form] | dict(output=answer))
    pairs = [{k: v.tolist() for k, v in p.items()} for p in pairs]; return pairs[:-1], pairs[-1], two_grids.SECOND[q["second"]][0], several
def packed(questions):
    seqs = [encode_context(d, t) for d, t, *_ in questions]; cu = np.cumsum([0] + [len(t) for t, _ in seqs]); c = lambda x: x.cuda(non_blocking=True)  # noqa: E731
    return dict(input_ids=c(torch.cat([t for t, _ in seqs])), example_ids=c(torch.zeros(len(seqs), dtype=torch.long)), sep_indices=c(torch.tensor([s for _, s in seqs], dtype=torch.int32)), cu_seqlens=c(torch.tensor(cu, dtype=torch.int32)),
                positions_3d=c(torch.cat([compute_positions_3d(t[None])[0] for t, _ in seqs])), max_seqlen=max(len(t) for t, _ in seqs)), seqs, cu
c = torch.load("/data/minjun_dev/toy-NEO/runs_mdlarc/neo-on-arc-base-spliced-off-s42-d384-e330/pretrain/tiny.pt", map_location="cpu", weights_only=False)
torch.manual_seed(0); m = tt.TinyTransformer(build.build_checkpoint_config(c)); build._load_model_state(m, c, c["embedding_task_ids"]); m.cuda(); del c
plain = m; amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
def examine(many):
    m = plain; m.eval(); got = {}
    for name, kept in (("practised joinings", False), ("joinings never practised", True)):
        rows = []
        for a in range(0, many, 20):
            qs = [question(ask, 10**7 + s, kept) for s in range(a, min(a + 20, many))]; b, seqs, cu = packed(qs)
            with torch.no_grad(), amp(): best = m(**b)["logits"].argmax(-1).cpu()
            for (d, t, act, several), (ids, sep), l in zip(qs, seqs, cu): rows.append((act, several, bool((best[l + sep:l + len(ids) - 1] == ids[sep + 1:]).all())))
        got[name] = {k: [sum(r[2] for r in rows if f(r)), sum(1 for r in rows if f(r))] for k, f in dict(all=lambda r: True, erase=lambda r: r[0] == "erase", paint=lambda r: r[0] == "paint", crop=lambda r: r[0] == "crop",
                     crop_one_colour=lambda r: r[0] == "crop" and not r[1], crop_several=lambda r: r[0] == "crop" and r[1]).items()}
    m.train(); return got
log = dict(form=form, steps=steps, compiled=comp, questions_a_step=A_STEP, lr=2e-4, before=examine(400)); print(json.dumps(log["before"]), flush=True)
if comp:
    import train
    from types import SimpleNamespace
    spec = json.load(open(E + "/mdl_work/neo_on_arc_base_spliced_off_s42/specs/neo/neo_on_arc_base_spliced_off_s42.json"))["defaults"]
    built = train.compile_training_model(m, SimpleNamespace(**spec)); built = built if isinstance(built, tuple) else (built,); print("compiled with", built[1:], flush=True)
    m = built[0]                                                                     # training goes through the compiled model, the exams through the plain one (same weights)
opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=0.01, fused=True); m.train(); t0 = time.time(); tokens = losses = 0; log["curve"] = []
for i in range(steps):
    for g in opt.param_groups: g["lr"] = 2e-4 * min(1, (i + 1) / 100) * min(1, (steps - i) / (0.3 * steps))
    b, seqs, cu = packed([question(learn, i * A_STEP + j) for j in range(A_STEP)]); tokens += int(cu[-1])
    with amp(): r = m(**b)
    r["loss"].backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True); losses += r["output_loss"].detach()
    if (i + 1) % 100 == 0:
        x = float(losses) / 100; losses = 0; assert np.isfinite(x)
        log["curve"].append(round(x, 4)); print(i + 1, round(x, 4), round(time.time() - t0), "s", round(torch.cuda.max_memory_reserved() / 2**30, 2), "GiB", flush=True)
    if not comp and (i + 1) in (50, 100, 200) and i + 1 < steps: log[f"after {i + 1}"] = examine(400); print(json.dumps(log[f"after {i + 1}"]), flush=True)
    if time.time() - t0 > 1500: log["stopped at"] = i + 1; break
log.update(seconds=round(time.time() - t0), tokens_a_question=round(tokens / ((i + 1) * A_STEP), 1), peak_GiB=round(torch.cuda.max_memory_reserved() / 2**30, 2), after=examine(1000)); print(json.dumps(log["after"])); json.dump(log, open(out, "w"), indent=1)
