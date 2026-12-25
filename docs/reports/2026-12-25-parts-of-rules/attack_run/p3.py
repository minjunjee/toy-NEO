"""pilot.py <list|one> <steps> <out.json>   A short trial: the finished practised model goes on training on rules joined from parts of real rules, GPU 2, at most 5.4 GiB.
list = a rule is two steps with the drawn choice between them. Questions: the choice alone (x -> drawing; shown: pairs of two OTHER rules with the same choice), the act alone (x beside the drawing -> y; shown:
       pairs of two other rules with the same act), what stands between (x beside y -> drawing; shown: one such pair of an unrelated rule)
one  = the same rules and grids in one piece, x -> y; shown: three pairs of the rule itself, or a pair of each of four other rules, two with its choice and two with its act
Both get the same number of tokens a step. Kept back: 15% of the joinings (by the names of the parts), 5 choices and 5 acts altogether, a fifth of the inputs. Right = every token of the answer, teacher forced."""
import collections, faulthandler, json, os, pickle, random, sys, time; sys.dont_write_bytecode = True
arm, steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; HERE = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/design"; E = "/data/minjun_dev/toy-NEO/arc/external"; RUN = "neo_on_arc_base_spliced_off_bank_all6_s42"; CPU = "cpu" in sys.argv
os.environ.update(json.load(open(f"{E}/mdl_work/{RUN}/specs/neo/{RUN}.environment.json")), CUDA_VISIBLE_DEVICES="GPU-37da427c-e23c-7d0f-9283-075083ce9ac9", MDLARC_NEO_BANK="0", MDLARC_NEO_SPLICED="0", MDLARC_NEO_TWO_GRIDS="12")
sys.path[:0] = [HERE + "/../sequence/b/src"]
import numpy as np, torch; torch.set_num_threads(4)
import common; common.VOCAB_SIZE = 15; EMPTY = 14; common._value_to_token_id = lambda v: v if 0 <= v < 10 or v == EMPTY else 1 / 0
from common import apply_dihedral_transform as turn, compute_positions_3d, encode_context
MIX = tuple(map(int, os.environ.get("MIX", "2,2,1").split(","))); BUDGET, CELLS, EXAM = 4800, 120, int(os.environ.get("EXAM", 150)); T0 = time.time()

K = pickle.load(open(HERE + "/made/pilot.pkl", "rb")); size = lambda g: len(g) * len(g[0]); ROWS = [r for r in K["rows"] if size(r[2]) <= CELLS and size(r[4]) <= CELLS]
KIND = {f["front"]: f["kind"] for f in K["fronts"]}; HOME = {**{f["front"]: f["task"] for f in K["fronts"]}, **{b["back"]: b["task"] for b in K["backs"]}}
by = collections.defaultdict(list); [by[r[0], r[1]].append(r) for r in ROWS]; pick = random.Random("pilot kept back v1")
of = [collections.defaultdict(set), collections.defaultdict(set)]; [(of[0][f].add(b), of[1][b].add(f)) for f, b in by]
NEW = [set(pick.sample(sorted(p for p in of[s] if len(of[s][p]) >= 6), 5)) for s in (0, 1)]
held = lambda k: random.Random(f"{k[0]} {k[1]} kept back v1").random() < 0.15
group = lambda k: "both parts new" if k[0] in NEW[0] and k[1] in NEW[1] else "new choice" if k[0] in NEW[0] else "new act" if k[1] in NEW[1] else "pairing never met" if held(k) else "practised"
exam_input = lambda r: random.Random(f"{r[5]} exam v1").random() < 0.2
JOIN = collections.defaultdict(list); [JOIN[group(k)].append(k) for k in sorted(by)]
known = set(JOIN["practised"])
COUNT = dict(rows=len(ROWS), joinings={g: len(v) for g, v in JOIN.items()}, new=[sorted(map(str, n)) for n in NEW], choices=len({k[0] for k in known}), acts=len({k[1] for k in known}), partners=[float(np.median([sum(k[s] == p for k in known) for p in {k[s] for k in known}])) for s in (0, 1)])

def shown(rng, k, side, many, no=(), training=True):
    """Pairs of `many` other rules that share part `side` of rule k, grids of the program that does NOT hold the part first, pairs that another part explains as well last."""
    p = k[side]; rules = [q for q in by if q[side] == p and q[1 - side] != k[1 - side] and (q in known or not training and (p in NEW[side]) and q[1 - side] not in NEW[1 - side])]; rng.shuffle(rules); got = []
    for q in rules:
        rows = [r for r in by[q] if r[5] not in no and not (training and exam_input(r))]
        if rows: got.append(min(rows, key=lambda r: (r[6], r[5][0] == HOME[p], rng.random())))
        if len(got) == many: return got
    return None

def view(rng):
    way, colour = rng.randrange(8), [*rng.sample(range(10), 10)]; see = lambda g: [list(q) for q in turn([[EMPTY if c in (-1, EMPTY) else colour[c] for c in q] for q in g], way)]; return see
def pair(form, r, see): x, w, y = (see(g) for g in r[2:5]); return dict(input=x, output=w) if form == "choice" else dict(beside=x, input=w, output=y) if form == "act" else dict(beside=x, input=y, output=w) if form == "between" else dict(input=x, output=y)
def ask(form, demos, r, see, forms=None, **about): t, s = encode_context([pair(f, d, see) for f, d in zip(forms or [form] * len(demos), demos)], pair(form, r, see)); return dict(about, tokens=t, sep=s, places=compute_positions_3d(t[None])[0], pairs=len(demos))

def practice(seed):
    rng = random.Random(f"practice {arm} {seed}"); see = view(rng)
    while True:
        k = rng.choice(JOIN["practised"]); rows = [r for r in by[k] if not exam_input(r)]
        if not rows: continue
        r = rng.choice(rows)
        if arm in ("one", "told"):
            if rng.random() < 0.5:
                if len(rows) < 4: continue
                return ask("whole", rng.sample([q for q in rows if q is not r], 3), r, see)
            a, b = shown(rng, k, 0, 2, {r[5]}), shown(rng, k, 1, 2, {r[5]})
            if a and b and arm == "told": return ask("whole", a + b, r, see, forms=("choice", "choice", "act", "act"))
            if a and b: d = a + b; rng.shuffle(d); return ask("whole", d, r, see)
            continue
        form = rng.choices(("choice", "act", "between"), MIX)[0]
        if form == "between":
            q = rng.choice(JOIN["practised"]); d = [r2 for r2 in by[q] if not exam_input(r2)]
            if q[0] == k[0] or q[1] == k[1] or not d: continue
            return ask(form, [rng.choice(d)], r, see)
        d = shown(rng, k, form == "act", 2, {r[5]})
        if d: return ask(form, d, r, see)

TF = ("choice", "choice", "act", "act")
def exam(many, what=arm):
    out = []
    for g in ("practised", "pairing never met", "new choice", "new act"):
        rng = random.Random(f"exam {g}"); n = tries = 0
        while n < many and tries < 40 * many:
            tries += 1; rng = random.Random(f"exam {g} {tries}"); k = JOIN[g][tries % len(JOIN[g])]; rows = [r for r in by[k] if exam_input(r)]
            if not rows: continue
            r = rng.choice(rows); own = [q for q in by[k] if q is not r]; see = view(rng)
            if len(own) < 3: continue
            own = rng.sample(own, 3); a, b = (shown(rng, k, s, 2, {r[5]}, False) for s in (0, 1)); wrong = sorted(q for q in known if KIND[q[0]] == KIND[k[0]] and q[0] != k[0] and q[1] != k[1])
            if not (a and b and wrong): continue
            q = rng.choice(wrong); wa, wb = (shown(rng, q, s, 2, {r[5]}, False) for s in (0, 1))
            if not (wa and wb): continue
            at = dict(group=g, item=(g, n), rule=k, rival=r[6]); n += 1
            if what == "told": out += [ask("whole", d, r, see, forms=f, name=m, **at) for m, d, f in (("own pairs", own, None), ("other rules", a + b, TF), ("other rules, wrong choice", wa + b, TF), ("other rules, wrong act", a + wb, TF))]
            elif what == "one": out += [ask("whole", d, r, see, name=m, **at) for m, d in (("own pairs", own), ("other rules", a + b), ("other rules, wrong choice", wa + b), ("other rules, wrong act", a + wb))]
            else:
                d = rng.choice(JOIN["practised"]); d = by[d][:1]
                out += [ask(f, d2, r, see, name=m, **at) for m, f, d2 in (("choice", "choice", a), ("act", "act", b), ("choice, wrong program", "choice", wa), ("act, wrong program", "act", wb), ("choice from own pairs", "choice", own), ("act from own pairs", "act", own), ("between, asked pair", "between", d))]
                out += [ask("between", d, o, see, name=f"between {i}", **at) for i, o in enumerate(own)]
                out += [ask(f, [o], r, see, name=f"between {f} from pair {i}", **at) for i, o in enumerate(own) for f in ("choice", "act")]
    return out

if __name__ == "__main__" and CPU:
    print(json.dumps(COUNT)); t = time.time(); q = [practice(i) for i in range(400)]; print("practice ms each", round((time.time() - t) * 1000 / 400, 1), "tokens", np.mean([len(x["tokens"]) for x in q]), max(len(x["tokens"]) for x in q))
    t = time.time(); x = exam(EXAM); print("exam", len(x), "questions", sum(len(a["tokens"]) for a in x), "tokens", round(time.time() - t), "s", collections.Counter((a["group"], a["name"]) for a in x)); print(q[0]["tokens"].tolist()); sys.exit()

import build, tinytransformer as tt; assert tt.VOCAB_SIZE == 15
torch.cuda.set_per_process_memory_fraction(5.4 / (torch.cuda.get_device_properties(0).total_memory / 2**30)); torch.backends.cuda.matmul.allow_tf32 = True
c = torch.load(f"/data/minjun_dev/toy-NEO/runs_mdlarc/{RUN.replace('_', '-')}-d384-e330/pretrain/tiny.pt", map_location="cpu", weights_only=False); c["config"]["vocab_size"] = 15; st = c["model_state"]
for n in [n for n, v in st.items() if v.dim() == 2 and v.size(0) == 14 and ("token_embedding" in n or "lm_head" in n)]: v = st[n]; st[n] = torch.cat((v, v[:10].mean(0, keepdim=True)))
torch.manual_seed(0); m = tt.TinyTransformer(build.build_checkpoint_config(c)); m.load_state_dict(st); m.cuda(); del c; amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
def packed(qs):
    cu = np.cumsum([0] + [len(q["tokens"]) for q in qs]); g = lambda x: x.cuda(non_blocking=True)  # noqa: E731
    return dict(input_ids=g(torch.cat([q["tokens"] for q in qs])), example_ids=g(torch.zeros(len(qs), dtype=torch.long)), sep_indices=g(torch.tensor([q["sep"] for q in qs], dtype=torch.int32)), cu_seqlens=g(torch.tensor(cu, dtype=torch.int32)), positions_3d=g(torch.cat([q["places"] for q in qs])), max_seqlen=int(max(np.diff(cu)))), cu

def examine(many, what):
    m.eval(); qs = sorted(exam(many, what), key=lambda q: len(q["tokens"])); take = [[]]; programmer = m._programmer_codes; chosen = []
    def noted(*a, **k): got = programmer(*a, **k); chosen.append(got[1]["code_chosen"].cpu().numpy()); return got
    for q in qs:
        if sum(len(x["tokens"]) for x in take[-1]) + len(q["tokens"]) > 40000: take.append([])
        take[-1].append(q)
    m._programmer_codes = noted
    for t in take:
        b, cu = packed(t); chosen.clear()
        with torch.no_grad(), amp(): best = m(**b)["logits"].argmax(-1).cpu()
        code = chosen[0].reshape(sum(q["pairs"] for q in t), -1); at = 0
        for q, l in zip(t, cu): q["ok"] = bool((best[l + q["sep"]:l + len(q["tokens"]) - 1] == q["tokens"][q["sep"] + 1:]).all()); q["codes"] = code[at: at + q["pairs"]].tolist(); at += q["pairs"]
    m._programmer_codes = programmer; m.train(); item = collections.defaultdict(dict); [item[q["item"]].__setitem__(q["name"], q) for q in qs]; told = {}
    for g in dict.fromkeys(q["group"] for q in qs):
        I = [v for (h, _), v in sorted(item.items()) if h == g]; ok = lambda v, *n: all(v[x]["ok"] for x in n)  # noqa: E731
        A = {n: [ok(v, n) for v in I] for n in I[0] if not n.startswith("between ")}
        if what == "list":
            mid = ("between 0", "between 1", "between 2"); A |= {"between, own pairs, each": [v[n]["ok"] for v in I for n in mid], "both steps in a row, other rules": [ok(v, "choice", "act") for v in I],
                "both steps in a row, own pairs, the drawings given": [ok(v, "choice from own pairs", "act from own pairs") for v in I], "own pairs end to end, everything right": [ok(v, *mid, "choice from own pairs", "act from own pairs") for v in I],
                "own pairs, one pair read right from its marks to the answer": [any(ok(v, f"between {i}", f"between choice from pair {i}", f"between act from pair {i}") for i in range(3)) for v in I], "own pairs, both steps from the first pair alone, marks given": [ok(v, "between choice from pair 0", "between act from pair 0") for v in I]}
        plain = [not v[next(iter(v))]["rival"] for v in I]; told[g] = {n: [sum(x), len(x)] for n, x in A.items()} | {"where no other part fits: " + n: [sum(a for a, p in zip(x, plain) if p), sum(plain)] for n, x in A.items() if len(x) == len(I)}
        same = lambda a, b: float(np.mean([p == q for p, q in zip(a, b)])); whole = lambda a, b: float(a == b)  # noqa: E731
        two = dict(choice=("choice", 0, "choice", 1), act=("act", 0, "act", 1), other_choice=("choice", 0, "choice, wrong program", 0), other_act=("act", 0, "act, wrong program", 0)) if what == "list" else dict(choice=("other rules", 0, "other rules", 1), act=("other rules", 2, "other rules", 3), nothing_shared=("other rules", 0, "other rules", 3), own=("own pairs", 0, "own pairs", 1))
        told[g]["same code at a place, all six the same, two pairs with the same .."] = {n: [round(float(np.mean([f(v[a]["codes"][i], v[b]["codes"][j]) for v in I])), 3) for f in (same, whole)] for n, (a, i, b, j) in two.items()}
        told[g]["each"] = [dict(rule=v[next(iter(v))]["rule"], ok={n: q["ok"] for n, q in v.items()}) for v in I]
        told[g]["rules"] = len({v[next(iter(v))]["rule"] for v in I})
    return told

if os.environ.get("LOAD"): m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(os.environ["LOAD"], map_location="cuda").items()}); told = examine(EXAM, arm); json.dump(told, open(out, "w")); print("loaded", out, round(time.time() - T0), "s"); sys.exit()
log = dict(arm=arm, mix=MIX, steps=steps, budget=BUDGET, lr=2e-4, **COUNT); print(json.dumps(COUNT), round(time.time() - T0), "s", flush=True)
if arm == "one" and False: log["before"] = examine(min(100, EXAM), "one"); print("before", json.dumps(log["before"]), round(time.time() - T0), "s", flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=0.01, fused=True); m.train(); t0 = time.time(); LIMIT = float(os.environ.get("LIMIT", 1330)); seed = tokens = asked = losses = 0; log["curve"] = []; waiting = None
for i in range(steps):
    done = max((i + 1) / steps, (time.time() - t0) / LIMIT)
    if done > 1.0001: break
    for g in opt.param_groups: g["lr"] = 2e-4 * min(1, (i + 1) / 60) * min(1, max(0.02, (1 - done) / 0.35))
    qs = [waiting] if waiting else []
    while True:
        waiting = practice(seed); seed += 1
        if len(waiting["tokens"]) > BUDGET: continue
        if sum(len(q["tokens"]) for q in qs) + len(waiting["tokens"]) > BUDGET: break
        qs.append(waiting)
    b, cu = packed(qs); tokens += int(cu[-1]); asked += len(qs)
    with amp(): r = m(**b)
    r["loss"].backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True); losses = losses + r["output_loss"].detach()
    if (i + 1) % 50 == 0:
        x = float(losses) / 50; losses = 0; assert np.isfinite(x); log["curve"].append([i + 1, round(x, 4), round(time.time() - t0)]); print(*log["curve"][-1], "s", round(torch.cuda.max_memory_reserved() / 2**30, 2), "GiB", asked, "questions", flush=True)
log.update(steps_done=i + 1, seconds=round(time.time() - t0), questions=asked, tokens=tokens); torch.save({k: v.half() for k, v in m.state_dict().items()}, out.replace(".json", ".pt")); opt = None; torch.cuda.empty_cache()
log["after"] = examine(EXAM, arm); log.update(peak_GiB=round(torch.cuda.max_memory_reserved() / 2**30, 2), all_seconds=round(time.time() - T0)); print("after", json.dumps(log["after"], indent=1), log["all_seconds"], "s", log["peak_GiB"], "GiB"); json.dump(log, open(out, "w"), indent=1)
