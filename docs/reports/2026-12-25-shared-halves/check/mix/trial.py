"""trial.py <A|B|C> <steps> <out name>     goes on from the finished bank model with halves only; the exam's halves are asked at EVERY-th parts of the way; the weights are kept in out/<name>.pt
Two choices to one act to one 'between'. Every question in a random view and random colours. Same batches of tokens, steps and learning rate for all arms."""
import multiprocessing as mp, random
from net import *
from arms import Arm
import bank_practice as BP
arm, STEPS, NAME = sys.argv[1], int(sys.argv[2]), sys.argv[3]; BUDGET, LR, WORKERS = int(os.environ.get("BUDGET", 11000)), float(os.environ.get("LR", 2e-4)), 4; POINTS = int(os.environ.get("POINTS", 6)); BENCH = os.environ.get("BENCH"); T0 = time.time()
D = Arm(HERE + "/made/train.npz", arm); print("arm", arm, "classes of choices", len(D._cc), "of acts", len(D._cb), "entries", sum(map(len, D.after.values())), round(time.time() - T0), "s", flush=True)
OLD = BP.practice(); SIMPLE = [int(i) for i in OLD.simple]; SHARE = float(os.environ.get("OLD_SHARE", 1 / 3)); NG = len(OLD.bank.grids)
def old_question(seed):
    """an operation the finished model knew: one of the 22 kinds, drawn as in its training, or a turn or an exchange on pictures of different tasks"""
    r = random.Random("old " + seed)
    if r.random() < 0.75: q = OLD.draw(r.randrange(2**31)); return [OLD.pair(g, q["op"]) for g in q["shown"]], OLD.pair(q["asked"], q["op"])
    turns = [i for i in SIMPLE if OLD.bank.ops[i][0] == "turn"]; ex = [i for i in SIMPLE if OLD.bank.ops[i][0] == "exchange"]
    for _ in range(4000):
        op = r.choice(turns if r.random() < 0.5 else ex); w = OLD.bank.where[op]; many = r.choice((1, 2, 3)); got, tasks = [], set()
        for g in r.choices(w, k=20):
            if OLD.task[g] in tasks: continue
            got.append(int(g)); tasks.add(OLD.task[g])
            if len(got) == many + 1: break
        if len(got) < many + 1: continue
        T = OLD.bank.table[got]; fits = (T[:-1] == T[:-1, op][:, None]).all(0)
        if not ((T[-1][fits] == T[-1, op]) | (T[-1][fits] == 0)).all(): continue
        p = [OLD.pair(g, op) for g in got]
        if sum(len(g) * len(g[0]) for q in p for g in q.values()) <= 1500: return p[:-1], p[-1]
    raise RuntimeError
def batch(i):
    """batch i of the arm: always the same questions"""
    qs, n, k, waste = [], 0, 0, 0; count = {}
    while True:
        seed = f"shared halves {arm} {i} {k}"; k += 1; r = random.Random("which " + seed)
        if r.random() < SHARE: q = dict(form="old"); shown, asked = old_question(seed)
        else: q, shown, asked = D.question(seed)
        r = random.Random("view " + seed); colours = torch.arange(15); colours[:10] = torch.tensor(r.sample(range(10), 10))
        s = ask(shown, asked, r.randrange(8), colours)
        if n + len(s["tokens"]) > BUDGET: break
        qs.append(s); n += len(s["tokens"]); count[q["form"]] = count.get(q["form"], 0) + 1
    b = pack(qs); return b, count, n
BEGIN = 0
if os.path.exists(f"{HERE}/out/{NAME}.state"): BEGIN = torch.load(f"{HERE}/out/{NAME}.state", map_location="cpu", weights_only=False)["step"]      # a multiple of 2,000, so worker k still makes the batches k, k + 4, ..
def worker(k, q):
    torch.set_num_threads(1)
    for i in range(k + BEGIN, STEPS, WORKERS): b, c, n = batch(i); q.put(pickle.dumps((b, c, n), protocol=4))
if __name__ == "__main__":
    ctx = mp.get_context("fork"); qs = [ctx.Queue(maxsize=6) for _ in range(WORKERS)]; ps = [ctx.Process(target=worker, args=(k, q), daemon=True) for k, q in enumerate(qs)]; [p.start() for p in ps]
    X = pickle.load(open(HERE + "/made/exam.pkl", "rb"))["alone"]; m, ck = load(START); ex = Exam(m); PARTS = {"A": "A", "B": "B", "C": "ABR"}[arm]
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01, fused=True); m.train(); log = dict(arm=arm, steps=STEPS, budget=BUDGET, lr=LR, loss=[], curve=[]); t0 = time.time(); spent = 0; seen = {}; tokens = 0; losses = 0; when = {round(STEPS * (k + 1) / POINTS) for k in range(POINTS)}
    def lr_at(i): return LR * min(1, (i + 1) / 60) * min(1, max(0.02, (1 - i / STEPS) / 0.3))
    STATE = f"{HERE}/out/{NAME}.state"; begin = 0
    if os.path.exists(STATE): z = torch.load(STATE, map_location="cuda", weights_only=False); m.load_state_dict(z["m"]); opt.load_state_dict(z["o"]); log, seen, tokens, begin = z["log"], z["seen"], z["tokens"], z["step"]; t0 -= z["took"]; print("goes on from step", begin, flush=True)
    for i in range(begin, STEPS):
        for g in opt.param_groups: g["lr"] = lr_at(i)
        b, c, n = pickle.loads(qs[i % WORKERS].get()); tokens += n
        for k, v in c.items(): seen[k] = seen.get(k, 0) + v
        with amp(): r = m(**gpu(b))
        r["loss"].backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True); losses = losses + r["output_loss"].detach()
        if (i + 1) % 50 == 0:
            x = float(losses) / 50; losses = 0; assert np.isfinite(x); log["loss"].append([i + 1, round(x, 4), round(time.time() - t0 - spent)])
            if (i + 1) % 250 == 0 or BENCH: print(*log["loss"][-1], "s", round(torch.cuda.max_memory_reserved() / 2**30, 2), "GiB", seen, tokens, "tokens", flush=True)
        if i + 1 in when and not BENCH:
            t1 = time.time(); m.eval(); h = halves_alone(ex, X, PARTS); m.train(); v = {a: {f: rate(*z) for f, z in q.items()} for a, q in h.items()}; log["curve"].append(dict(step=i + 1, questions=dict(seen), seconds=round(time.time() - t0 - spent), exam=v)); spent += time.time() - t1; print("step", i + 1, json.dumps(v), "exam took", round(time.time() - t1), "s", flush=True); json.dump(log, open(f"{HERE}/out/{NAME}.json", "w"))
        if (i + 1) % 2000 == 0 and i + 1 < STEPS and not BENCH: torch.save(dict(m=m.state_dict(), o=opt.state_dict(), log=log, seen=seen, tokens=tokens, step=i + 1, took=time.time() - t0 - spent), STATE + ".new"); os.replace(STATE + ".new", STATE)
    log.update(seconds=round(time.time() - t0), training_seconds=round(time.time() - t0 - spent), questions=seen, tokens=tokens, peak_GiB=round(torch.cuda.max_memory_reserved() / 2**30, 2)); print("done", log["seconds"], "s, training", log["training_seconds"], "s", log["peak_GiB"], "GiB")
    if not BENCH: json.dump(log, open(f"{HERE}/out/{NAME}.json", "w")); ck.update(model_state={k: v.detach().cpu() for k, v in m.state_dict().items()}, epoch=330); [ck.pop(k, None) for k in list(ck) if "optimizer" in k or "scheduler" in k]; torch.save(ck, f"{HERE}/out/{NAME}.pt")
