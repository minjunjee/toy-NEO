"""Rows 1 to 11 and 19 of PLAN.md on parts_test.json (pictures never trained on), for a list model and for a one-go model alike.
measure_parts.py <checkpoint> <out.json> [questions a group, 700] [questions whose own pairs are read with every reading tried, 250] [group ..]        GPU: CUDA_VISIBLE_DEVICES, at most GIB GiB (5.4)
Marks are written cell by cell as 'empty' or the picture's own colour, nothing else; every answer is the model's most likely one, whole, one view, no vote.
own pairs: the program is read from all three pairs or from one of them, each reading is run on the three shown pairs, the one that reproduces most is kept. The same for the list and for one go."""
import collections, json, os, random, sys, time; sys.dont_write_bytecode = True
ck, OUT = sys.argv[1:3]; MANY, OWN = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((3, 700), (4, 250))); H = os.path.dirname(os.path.abspath(__file__)); E = "/data/minjun_dev/toy-NEO/arc/external"; RUN = os.environ.get("RUN", "neo_on_arc_base_spliced_off_bank_all6_s42"); T0 = time.time()
env = json.load(open(f"{E}/mdl_work/{RUN}/specs/neo/{RUN}.environment.json")); env.setdefault("MDLARC_NEO_PARTS", "list"); env.setdefault("MDLARC_NEO_PARTS_SHARE", "0.14"); env.setdefault("MDLARC_NEO_TWO_GRIDS", "24"); os.environ.update(env); sys.path[:0] = [os.environ.get("SRC", H + "/tree/src")]
import numpy as np, torch; torch.set_num_threads(4)
import build, common, tinytransformer as tt
from common import EMPTY_TOKEN_ID as EMPTY, NEXT_LINE_TOKEN_ID as NL, compute_positions_3d, encode_context
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GIB", 5.4)) / (torch.cuda.get_device_properties(0).total_memory / 2**30)); torch.backends.cuda.matmul.allow_tf32 = True
c = torch.load(ck, map_location="cpu", weights_only=False)
if "model_state" not in c: base = torch.load(f"/data/minjun_dev/toy-NEO/runs_mdlarc/{RUN.replace('_', '-')}-d384-e330/pretrain/tiny.pt", map_location="cpu", weights_only=False); c = dict(base, model_state={k: v.float() if v.is_floating_point() else v for k, v in c.items()})
c["config"]["vocab_size"] = 15; st = c["model_state"]
for k in [k for k, v in st.items() if v.dim() == 2 and v.size(0) == 14 and ("token_embedding" in k or "lm_head" in k)]: st[k] = torch.cat((st[k], st[k][:10].mean(0, keepdim=True)))       # a run without the token: its rows on marks mean nothing
m = tt.TinyTransformer(build.build_checkpoint_config(c)); m.load_state_dict(st); m.cuda().eval(); del c, st; amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
T = json.load(open(os.environ.get("TEST", H + "/made/parts_test.json"))); G = lambda g: [[EMPTY if v == "." else int(v) for v in r] for r in g]  # noqa: E731
done = [0, 0]
def ask(demos, pair): t, s = encode_context(demos, pair); return dict(tokens=t, sep=s, places=compute_positions_3d(t[None])[0])
def batches(qs):
    t = [[]]
    for q in sorted(qs, key=lambda q: len(q["tokens"])):
        if sum(len(x["tokens"]) for x in t[-1]) + len(q["tokens"]) > 40000: t.append([])
        t[-1].append(q)
    return [x for x in t if x]
def forward(qs):
    cu = np.cumsum([0] + [len(q["tokens"]) for q in qs]); g = lambda x: x.cuda(non_blocking=True); done[0] += 1; done[1] += int(cu[-1])  # noqa: E731
    with torch.no_grad(), amp(): return m(input_ids=g(torch.cat([q["tokens"] for q in qs])), example_ids=g(torch.zeros(len(qs), dtype=torch.long)), sep_indices=g(torch.tensor([q["sep"] for q in qs], dtype=torch.int32)), cu_seqlens=g(torch.tensor(cu, dtype=torch.int32)), positions_3d=g(torch.cat([q["places"] for q in qs])), max_seqlen=int(max(np.diff(cu))))["logits"], cu
def right(todo):
    """todo: (shown pairs, full pair) -> is the most likely answer the true one"""
    qs = [dict(ask(*t), at=i) for i, t in enumerate(todo)]; out = [None] * len(todo)
    for t in batches(qs):
        z, cu = forward(t); best = z.argmax(-1).cpu()
        for q, l in zip(t, cu): out[q["at"]] = bool((best[l + q["sep"]: l + len(q["tokens"]) - 1] == q["tokens"][q["sep"] + 1:]).all())
    return out
def marks(todo):
    """todo: (shown pairs, pair without the marking, the picture) -> the marking, greedy, found by repeating the pass until nothing changes"""
    qs = []
    for i, (demos, pair, x) in enumerate(todo):
        q = dict(ask(demos, dict(pair, output=[[EMPTY] * len(x[0]) for _ in x])), at=i); a = q["tokens"][q["sep"] + 1:]; q["cell"] = a == EMPTY; own = torch.zeros_like(a); own[q["cell"]] = torch.tensor([v for r in x for v in r]); q["own"] = own; qs.append(q)
    left = qs
    for _ in range(200):
        again = []
        for t in batches(left):
            z, cu = forward(t)
            for q, l in zip(t, cu):
                s = z[l + q["sep"]: l + len(q["tokens"]) - 1].float(); own = q["own"].cuda(); a = q["tokens"][q["sep"] + 1:]; new = torch.where(q["cell"], torch.where(s.gather(1, own[:, None])[:, 0] > s[:, EMPTY], own, torch.full_like(own, EMPTY)).cpu(), a)
                if not torch.equal(new, a): q["tokens"] = torch.cat((q["tokens"][: q["sep"] + 1], new)); again.append(q)
        left = again
        if not left: break
    out = [None] * len(todo)
    for q in qs: x = todo[q["at"]][2]; v = q["tokens"][q["sep"] + 1:][q["cell"]].tolist(); w = len(x[0]); out[q["at"]] = [v[i: i + w] for i in range(0, len(v), w)]
    return out
C = lambda x, w: dict(input=x, output=w); A = lambda x, w, y: dict(beside=x, input=w, output=y); B = lambda x, w, y: dict(beside=x, input=y, output=w); W = lambda x, w, y: dict(input=x, output=y); bare = lambda p: {k: v for k, v in p.items() if k != "output"}  # noqa: E731
R = {}; rng = np.random.default_rng(0)
def rate(v, rules):                                                                       # share and interval, drawn again over rules
    names = sorted(set(map(str, rules))); by = [np.array([float(x) for x, r in zip(v, rules) if str(r) == n]) for n in names]
    if not by: return None
    got = [np.concatenate([by[i] for i in rng.integers(len(by), size=len(by))]).mean() for _ in range(2000)]; return [int(sum(v)), len(v), round(100 * float(np.mean(v)), 1), [round(100 * float(np.quantile(got, q)), 1) for q in (.025, .975)], len(by)]
for g in sys.argv[5:] or dict.fromkeys(q["group"] for q in T["questions"]):
    Q = [q for q in T["questions"] if q["group"] == g]; Q = random.Random(f"measure {g}").sample(Q, min(MANY, len(Q))); t = [{k: [list(map(G, r)) for r in v] if k not in ("asked", "unrelated") else list(map(G, v)) for k, v in q["triples"].items()} for q in Q]; mk = [{k: [list(map(G, r)) for r in v] for k, v in q["marks"].items() if k != "wrong_choice_on_asked"} for q in Q]; n = range(len(Q)); ok = {}
    x = [q["asked"][0] for q in t]; true = [q["asked"][1] for q in t]
    by_choice = [[C(*p) for p in k["choice"]] for k in mk]; by_act = [[A(*p) for p in q["act"]] for q in t]; bad_choice = [[C(*p) for p in k["wrong_choice"]] for k in mk]; bad_act = [[A(*p) for p in q["wrong_act"]] for q in t]
    w = marks([(by_choice[i], dict(input=x[i]), x[i]) for i in n]); v = marks([(bad_choice[i], dict(input=x[i]), x[i]) for i in n]); other = [G(q["marks"]["wrong_choice_on_asked"]) for q in Q]
    ok["1 choice alone"] = [a == b for a, b in zip(w, true)]; ok["choice, wrong program: the true marks all the same"] = [a == b for a, b in zip(v, true)]; ok["choice, wrong program: that choice's marks"] = [a == b for a, b in zip(v, other)]
    ok["2 act alone on true marks"] = right([(by_act[i], A(*t[i]["asked"])) for i in n]); ok["3 both in a row, shown by other rules"] = right([(by_act[i], A(x[i], w[i], t[i]["asked"][2])) for i in n])
    ok["6 both in a row, wrong choice"] = right([(by_act[i], A(x[i], v[i], t[i]["asked"][2])) for i in n]); ok["6 both in a row, wrong act"] = right([(bad_act[i], A(x[i], w[i], t[i]["asked"][2])) for i in n])
    told = lambda c_, a_: right([(c_[i][:2] + a_[i][:2], W(*t[i]["asked"])) for i in n])  # noqa: E731
    ok["one go, told by other rules"] = told(by_choice, by_act); ok["one go, told, wrong choice"] = told(bad_choice, by_act); ok["one go, told, wrong act"] = told(by_choice, bad_act)
    b = marks([([B(*t[i]["unrelated"])], bare(B(*p)), p[0]) for i in n for p in t[i]["own"]]); each = [[q == p[1] for q, p in zip(b[3 * i: 3 * i + 3], t[i]["own"])] for i in n]
    flat = lambda key: ([e for i in n for e, f in zip(each[i], Q[i][key]) if f], [Q[i]["choice"] * 1000 + Q[i]["act"] for i in n for f in Q[i][key] if f])  # noqa: E731
    rules = [q["choice"] * 1000 + q["act"] for q in Q]; res = {k: rate(v_, rules) for k, v_ in ok.items()}; res["2b between, every own pair"] = rate([e for r in each for e in r], [r for r in rules for _ in range(3)]); res["2b between, own pairs with one marking possible"] = rate(*flat("no_other_marks")); res["2b between, own pairs with one marking before the same act"] = rate(*flat("no_other_choice"))
    for k, f in (("1 choice alone", "choice_settled"), ("2 act alone on true marks", "act_settled")): s = [i for i in n if Q[i][f]]; res[k + ", settled by what is shown"] = rate([ok[k][i] for i in s], [rules[i] for i in s])
    s = [i for i in n if Q[i]["choice_settled"] and Q[i]["act_settled"]]; [res.__setitem__(k + ", settled", rate([ok[k][i] for i in s], [rules[i] for i in s])) for k in ("3 both in a row, shown by other rules", "one go, told by other rules")]
    s = [i for i in n if not Q[i]["act_only_paints"]]; res["2 act alone, acts that do more than paint the marked cells"] = rate([ok["2 act alone on true marks"][i] for i in s], [rules[i] for i in s]); res["3 the same acts"] = rate([ok["3 both in a row, shown by other rules"][i] for i in s], [rules[i] for i in s])
    print(g, "questions", len(Q), round(time.time() - T0), "s", done, flush=True); some = list(n)[:OWN]; T3 = lambda i, j_: t[i]["asked"] if j_ == 3 else t[i]["own"][j_]; pick = lambda v_: max(range(4), key=lambda q: (v_[q], -q)); keys = [(i, r, j_) for i in some for r in range(4) for j_ in range(4)]  # noqa: E731
    read = {i: [[p[0], b[3 * i + j_], p[2]] for j_, p in enumerate(t[i]["own"])] for i in some}; of = lambda v_, r: v_ if r == 0 else [v_[r - 1]]  # noqa: E731
    w = marks([([C(*p[:2]) for p in of(read[i], r)], dict(input=T3(i, j_)[0]), T3(i, j_)[0]) for i, r, j_ in keys]); two = dict(zip(keys, right([([A(*p) for p in of(read[i], r)], A(T3(i, j_)[0], q, T3(i, j_)[2])) for (i, r, j_), q in zip(keys, w)])))
    one = dict(zip(keys, right([([W(*p) for p in of(t[i]["own"], r)], W(*T3(i, j_))) for i, r, j_ in keys]))); best = {}
    for name, S in (("5 own pairs, list", two), ("one go, own pairs", one)):
        score = [[sum(S[i, r, j_] for j_ in range(3)) for r in range(4)] for i in some]; kept = [S[i, pick(v_), 3] for i, v_ in zip(some, score)]; best[name] = kept; res[name + ", the kept reading"] = rate(kept, [rules[i] for i in some]); res[name + ", all three pairs read at once"] = rate([S[i, 0, 3] for i in some], [rules[i] for i in some])
        res[name + ", right by shown pairs reproduced"] = {q: [sum(k for k, v_ in zip(kept, score) if max(v_) == q), sum(max(v_) == q for v_ in score)] for q in range(4)}
    d = [float(a) - float(b_) for a, b_ in zip(best["5 own pairs, list"], best["one go, own pairs"])]; res["19 own pairs, list minus one go in the same model"] = rate(d, [rules[i] for i in some])
    R[g] = res; print(json.dumps(res, indent=1), round(time.time() - T0), "s", done, round(torch.cuda.max_memory_reserved() / 2**30, 2), "GiB", flush=True); json.dump(dict(checkpoint=ck, seconds=round(time.time() - T0), rows=R), open(OUT, "w"), indent=1)
