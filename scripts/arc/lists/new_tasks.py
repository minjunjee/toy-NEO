"""Can a run solve tasks it never learned with the codes it already has? Nothing is trained: every weight and every code stays as it is.
run.sh <run> <GPU> new_tasks.py [set] [tasks] [sweeps] [steps] [--out folder]          writes new_tasks-<set>-<run>.json, and what was found for every task beside it as new_tasks-<set>-<run>-tasks.json
  set      barc         tasks that language models wrote out of ideas of ARC-AGI-1 training tasks, from the END of the order of mdl_barc_assets.py, so that no run had them: 4 pairs shown, the smallest of 12, and the 8 others asked
           evaluation   the ARC-AGI-1 evaluation tasks: all demonstrations shown, the tests asked. Refused for a run that had their demonstrations in training
           A pair that a task from training has too, turned, mirrored or in other colours: such a BARC task is left out, such an evaluation task is counted apart as a twin
  tasks    how many (400)          sweeps   times that the search over all codes goes through the six places (2)          steps   gradient steps for the free vectors (150; 0 leaves them out)
Up to 19 GiB with free vectors, 6 without. Time: some 25,000 programs a task are asked on one or two small pairs. Ask 20 tasks first, into another folder, and look at "seconds a task"

The ways to answer. All of them see the same demonstrations and are asked the same grids, upright and in the task's own colours, by the forced check (as written in 99 to 100 of 100, check.py):
  read         the network reads the demonstrations itself, as in training: the programs of all of them side by side
  read, one    the program of ONE demonstration, the one that makes the other demonstrations most likely
  known        one whole program that a pair of a task from training writes. Every such program is tried
  joined       codes 1 to 4 of a known task and codes 5 and 6 of another. From the best program so far every known front and every known back is tried, then the best quarter of them once more from the two best
  any codes    any six codes of the codebook. From the best so far one place after the other is changed to each of the codes; the next sweeps go on from the three best with the 96 codes that did best at the place
  vectors      six free vectors where the codes stood, by gradient steps through the frozen network, from the best program so far and from the best that was read
  another's    the program that `any codes` found for the next task of the list: what an answer owes to the grid alone
From `known` to `vectors` every way also keeps what the ways before it found, and takes the program under which the demonstrations are most likely. `joined` and `any codes` only search on for tasks
of which no program so far gives every demonstration: a known program that explains a task is not replaced by a new one. The asked grids are read once, at the end, to count.

What the ways tell apart. `any codes` over `read`: the codes could say it, the programmer does not find it. `vectors` over `any codes`: six codes of this codebook are too few or too coarse. What `vectors` does not
solve either: the executor does not have it, only learning can bring it. `joined` and `any codes` over `known`: the task was solved by putting codes together as no known task is written.
Training shows every task turned, mirrored and in other colours, so a known rule with another colour may have been written there. Each task solved by codes put together is therefore asked once more with
every known program, turned and mirrored in all eight ways and with the colours it adds renamed to those that the known task adds. If one of them solves it, it is counted as a known rule in other dress."""
from trained import *
from split import as_pairs, tup
import contextlib

SHOWN, ASKED, PROBE, LONGEST, FEW = 4, 8, 400, 3600, 4           # pairs shown and asked of a BARC task; tokens of the demonstrations that sort the many programs; of a whole question; pairs read of a known task
CUT, KEEP, BEAM, SHORT, TOGETHER = 4, 40, 3, 96, 8                # where a front ends; programs asked on every demonstration; programs changed further; codes a place keeps after the first sweep; tasks searched at once
WAYS = ("read", "read, one", "known", "joined", "any codes", "vectors", "another's")
size = lambda p: tokens(p[0]) + tokens(p[1])                      # noqa: E731
of = lambda g: {v for row in g for v in row}                      # noqa: E731    the colours of a grid
dicts = lambda pairs: [{"input": x, "output": y} for x, y in pairs]  # noqa: E731


# --- the tasks ------------------------------------------------------------------------------------------------------------------------------------------------

def looks(pair):
    """the pair up to turns, mirrors and the names of its colours, both grids changed together"""
    out = []
    for k in range(8):
        name = {}; out.append(tuple(tuple(tuple(name.setdefault(v, len(name)) for v in row) for row in np.rot90(np.array(g)[:, ::-1] if k > 3 else np.array(g), k % 4).tolist()) for g in pair))
    return min(out)


def added(pairs):
    """the colours that an output has and its input has not"""
    return tuple(sorted({v for x, y in pairs for v in of(y) - of(x)}))


def dress(pairs, k, names):
    """the pairs turned by k quarters, from 4 on mirrored first, and their colours renamed"""
    turn = lambda g: tup(np.rot90(np.array(g)[:, ::-1] if k > 3 else np.array(g), k % 4).tolist())  # noqa: E731
    return [tuple(turn([[names[v] for v in row] for row in g]) for g in p) for p in pairs]


def renamed(these, to):
    """every colour's new name: the first of `these` becomes the first of `to` and so on, and no two colours get one name"""
    names = {c: c for c in range(10)}
    for c, a in zip(these, to): other = next(o for o, n in names.items() if n == a); names[other], names[c] = names[c], a
    return names


def known_tasks(e, assets):
    """{task from training: its pairs}. With RE-ARC the 400 training tasks are not in the run's task file; their own pairs stand for them"""
    return {**e.own, **{t: [*v["train"], *(p for p in v.get("test", []) if "output" in p)] for t, v in json.loads((assets / "challenges.json").read_text()).items()}}


def barc(many, taken=(), path=DATA / "arc/barc/data_100k.jsonl"):
    """[{"task", "shown", "asked"}] from the end of the order in which mdl_barc_assets.py takes tasks: the two runs with BARC had the first 2,721 and the first 10,000 of some 11,560.
    Left out: a task with a pair that is `taken`, and one whose answers are mostly the same grid or of one colour"""
    from mdl_barc_assets import good
    kept, out = [], []
    with path.open() as f:
        for line in f:
            try: pairs = json.loads(line)["examples"]
            except (json.JSONDecodeError, KeyError): continue
            if len(pairs) >= 5 and all(len(p) == 2 and good(p[0]) and good(p[1]) for p in pairs[:5]): kept.append(pairs)
    for j in np.random.default_rng(0).permutation(len(kept))[::-1][: max(len(kept) - 10000, 0) or len(kept)]:
        pairs = list(dict.fromkeys((tup(p[0]), tup(p[1])) for p in kept[int(j)] if len(p) == 2 and good(p[0]) and good(p[1]))); first = sorted(pairs[: SHOWN + ASKED], key=size); shown = first[:SHOWN]; asked = [p for p in pairs[: SHOWN + ASKED] if p not in shown]
        if len(asked) != ASKED or sum(map(size, shown)) + max(map(size, asked)) > LONGEST or all(x == y for x, y in shown): continue
        if 2 * len({y for _, y in first}) <= len(first) or 2 * sum(len(of(y)) == 1 for _, y in first) >= len(first) or any(looks(p) in taken for p in first): continue
        out.append({"task": f"barc{int(j):05d}", "shown": shown, "asked": asked})
        if len(out) == many: break
    return out


def evaluation(many, assets, taken, folder=DATA / "arc/ARC-AGI/data/evaluation"):
    tasks = {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))}
    if seen := set(tasks) & set(json.loads((assets / "challenges.json").read_text())): raise SystemExit(f"this run had the demonstrations of {len(seen)} of these tasks in training; what it does with them says nothing about new tasks")
    order = sorted(tasks, key=lambda t: zlib.crc32(t.encode())); Q = [{"task": t, "shown": sorted(as_pairs(tasks[t]["train"]), key=size), "asked": as_pairs(tasks[t]["test"])} for t in order[:many]]
    for q in Q: q["twin"] = sorted({taken[k] for p in q["shown"] if (k := looks(p)) in taken})
    return Q


def known_programs(e, C):
    """{program: the tasks from training whose pairs write it}, a few pairs a task"""
    pairs = [(t, p) for t, ps in sorted(C.items()) for p in ps[:FEW]]; out = {}
    for (t, _), c in zip(pairs, e.programs_of([p for _, p in pairs])): out.setdefault(tuple(map(int, c)), set()).add(t)
    return out


# --- the search -----------------------------------------------------------------------------------------------------------------------------------------------

class Exam:
    """q["pool"]: {program: (demonstrations right, their log likelihood)}; q["best"][way]: the program a way ends with"""

    def __init__(self, e, known):
        self.e, self.known, every = e, known, np.array(list(known)); self.every, self.fronts, self.backs = every, np.unique(every[:, :CUT], axis=0), np.unique(every[:, CUT:], axis=0); self.asked, self.entries = 0, len(e.codes)

    def put(self, items):
        """[(x, y, programs)], programs (K, 6) codes or (K, 6, size) vectors, each handed over by one pair of single cells -> [(right, log likelihood of y)], K each"""
        e, qs = self.e, []; out = [(np.zeros(len(p), bool), np.zeros(len(p))) for _, _, p in items]
        for i, (x, y, programs) in enumerate(items):
            v = e.torch.as_tensor(np.asarray(programs)); read = e.reads(v if v.is_floating_point() else e.codes[v]); one = e.question(None, x, y, programs[0]); qs += [dict(one, program=read[k: k + 1], key=(i, k)) for k in range(len(programs))]
        for q, ok, _ in e.answers(qs): i, k = q["key"]; out[i][0][k], out[i][1][k] = ok, q["lp"]
        self.asked += len(qs); return out

    def likely(self, Q, offers):
        """for every task the log likelihood of its smallest demonstration under each program offered to it, and of the next one under the best quarter; the others are put behind"""
        out = [lp.copy() for _, lp in self.put([(*q["probe"][0], p) for q, p in zip(Q, offers)])]; two = [i for i, q in enumerate(Q) if len(q["probe"]) > 1]; far = [np.argsort(-out[i], kind="stable")[: max(KEEP, len(out[i]) // 4)] for i in two]
        for i, on, (_, lp) in zip(two, far, self.put([(*Q[i]["probe"][1], offers[i][on]) for i, on in zip(two, far)])): rest = np.ones(len(out[i]), bool); rest[on] = False; out[i][on] += lp; out[i][rest] = out[i][rest] - 1e6
        return out

    def judge(self, Q, offers):
        """asks the programs on every demonstration; they enter the pool"""
        offers = [[p for p in dict.fromkeys(tuple(map(int, p)) for p in ps) if p not in q["pool"]] for q, ps in zip(Q, offers)]; jobs = [(q, x, y, ps) for q, ps in zip(Q, offers) if ps for x, y in q["shown"]]; sums = {}
        for (q, _, _, ps), (ok, lp) in zip(jobs, self.put([j[1:] for j in jobs])): a = sums.setdefault(id(q), [q, ps, 0, 0.]); a[2] = a[2] + ok; a[3] = a[3] + lp
        for q, ps, ok, lp in sums.values(): q["pool"].update({p: (int(o), float(v)) for p, o, v in zip(ps, ok, lp)})

    def best(self, q, many=1): return sorted(q["pool"], key=lambda p: (-q["pool"][p][0], -q["pool"][p][1]) if q["pool"][p][0] == len(q["shown"]) else (0, -q["pool"][p][1]))[:many]          # programs that give every demonstration first, then the likeliest

    def top(self, ps, lp, many): return [tuple(map(int, ps[k])) for k in np.argsort(-lp, kind="stable")[:many]]

    def whole(self, Q):
        self.judge(Q, [self.top(self.every, lp, KEEP) for lp in self.likely(Q, [self.every] * len(Q))])

    def joined(self, Q):
        F, B = [self.fronts] * len(Q), [self.backs] * len(Q); few = lambda parts, lp: parts[np.argsort(-lp, kind="stable")[: max(KEEP, len(parts) // 4)]]  # noqa: E731
        for wide in (1, 2):
            offers = [np.concatenate([part for p in self.best(q, wide) for part in (np.hstack([np.tile(p[:CUT], (len(b), 1)), b]), np.hstack([f, np.tile(p[CUT:], (len(f), 1))]))]) for q, f, b in zip(Q, F, B)]
            lps = self.likely(Q, offers); self.judge(Q, [self.top(ps, lp, KEEP) for ps, lp in zip(offers, lps)])
            if wide == 1: B, F = [few(b, lp[: len(b)]) for b, lp in zip(B, lps)], [few(f, lp[-len(f):]) for f, lp in zip(F, lps)]       # the second round goes on with the quarter of the backs and of the fronts that did best

    def any_codes(self, Q, sweeps):
        steps = self.e.steps; try_at = [[np.arange(self.entries)] * steps for _ in Q]
        for sweep in range(sweeps):
            beam, good = [self.best(q, BEAM if sweep else 1) for q in Q], [[] for _ in Q]
            for place in reversed(range(steps)):                                                    # the last places name colours in every run so far, and a wrong colour hides whether the rest is right
                offers = []
                for i, ps in enumerate(beam): codes = np.unique(np.concatenate([try_at[i][place], [p[place] for p in ps]])); new = np.repeat(np.array(ps), len(codes), 0); new[:, place] = np.tile(codes, len(ps)); offers.append(np.unique(new, axis=0))
                for i, (ps, lp) in enumerate(zip(offers, self.likely(Q, offers))):
                    beam[i] = self.top(ps, lp, BEAM); good[i] += self.top(ps, lp, KEEP // steps + 1)
                    if not sweep: try_at[i][place] = np.array(list(dict.fromkeys(int(ps[k][place]) for k in np.argsort(-lp, kind="stable")))[:SHORT])
            self.judge(Q, good)

    def in_other_dress(self, q, adds, right):
        """the known tasks whose program solves q turned, mirrored or recoloured. adds: {task: the colours it adds}; right: how many of the asked grids have to be right"""
        mine, groups = added(q["shown"]), {}
        for p, ts in self.known.items():
            for a in {adds[t] for t in ts}:
                for to in (itertools.permutations(a) if len(a) == len(mine) <= 2 else [mine]): groups.setdefault(to, set()).add(p)
        open_ = [(k, renamed(mine, to), sorted(ps)) for to, ps in groups.items() for k in range(8)]
        for n in range(len(q["shown"])):                                                             # one demonstration after the other, only with the programs that gave all before
            got = self.put([(*dress(q["shown"][n: n + 1], k, names)[0], np.array(ps)) for k, names, ps in open_]); open_ = [(k, names, left) for (k, names, ps), (ok, _) in zip(open_, got) if (left := [p for p, o in zip(ps, ok) if o])]
        jobs = [(k, names, ps, g) for k, names, ps in open_ for g in q["asked"]]; count = {}
        for (k, names, ps, _), (ok, _) in zip(jobs, self.put([(*dress([g], k, names)[0], np.array(ps)) for k, names, ps, g in jobs])):
            for p, o in zip(ps, ok): count[k, tuple(names.items()), p] = count.get((k, tuple(names.items()), p), 0) + bool(o)
        return sorted({t for (_, _, p), n in count.items() if n >= right for t in self.known[p]})

    def fit(self, Q, starts, steps, rate=0.05, most=8000):
        """starts[i]: (S, 6, size) for task i -> [(vectors (S, 6, size), the log likelihood of all demonstrations under each)] after gradient steps on that likelihood; the network itself does not change"""
        e, torch = self.e, self.e.torch; device = next(e.model.parameters()).device; unit = torch.nn.functional.normalize
        free = [torch.tensor(np.asarray(s), dtype=torch.float32, device=device, requires_grad=True) for s in starts]; how = torch.optim.Adam(free, rate); width = e.width; write, blank = e.write.to(device), e.blank.to(device)
        asked = [dict(e.question(None, x, y, np.zeros(e.steps, int)), at=(i, s)) for i, q in enumerate(Q) for x, y in q["shown"] for s in range(len(starts[i]))]; lists = e.batches(asked, most); seen = [np.full(len(s), -np.inf) for s in starts]; kept = [np.asarray(s, np.float32).copy() for s in starts]

        def reads(v):                                                                                # Network.reads for one program, on the device and with its gradient
            v = unit(v, dim=-1); rows = (torch.einsum("sc,scw->w", v, write)[None].expand(e.at_once, -1) if e.at_once else torch.einsum("tkc,kcw->tw", v.unflatten(0, (-1, e.slots)), write) if e.slots > 1 else v @ write)
            return torch.nn.functional.rms_norm(torch.cat([blank.expand(1, -1), rows]), (width,))[None]
        with through(e) as likelihoods:
            for step in range(steps + 1):
                how.param_groups[0]["lr"] = rate * min(1., 2 * (1 - step / (steps + 1))); how.zero_grad(set_to_none=True); now = [np.zeros(len(s)) for s in starts]
                for batch in lists:
                    lp = likelihoods(batch, [reads(free[q["at"][0]][q["at"][1]]) for q in batch])
                    if step < steps: (-lp.sum()).backward()
                    for q, v in zip(batch, lp.tolist()): now[q["at"][0]][q["at"][1]] += v
                for i, v in enumerate(now):
                    better = v > seen[i]; kept[i][better] = unit(free[i].detach(), dim=-1).float().cpu().numpy()[better]; seen[i] = np.maximum(seen[i], v)
                if step < steps: how.step()
        return list(zip(kept, seen))


@contextlib.contextmanager
def through(e):
    """the frozen network with gradients: a function (questions, their programs) -> the log likelihood of every answer"""
    torch, model, was = e.torch, e.model, (e.model._compute_training_metric_counts, e.run, e.model._programmer_codes, mdl_model.forward); need = {p: p.requires_grad for p in model.parameters()}; kept = {}

    def likelihood(logits, targets, valid, sequence_ids=None, num_sequences=None):
        lp = torch.log_softmax(logits[valid].float(), -1).gather(1, targets[valid][:, None])[:, 0]; kept["lp"] = torch.zeros(num_sequences, device=lp.device).index_add(0, sequence_ids[valid], lp)

    def forward(model, batch, autocast=True, **asked):                                               # mdl_model.forward without its no_grad
        ends = torch.tensor([0, *itertools.accumulate(len(q["tokens"]) for q in batch)], dtype=torch.int32)
        with torch.enable_grad(), torch.autocast("cuda", torch.bfloat16, enabled=autocast):
            return model(input_ids=torch.cat([q["tokens"] for q in batch]).cuda(), example_ids=torch.zeros(len(batch), dtype=torch.long).cuda(), sep_indices=torch.tensor([q["sep"] for q in batch], dtype=torch.int32).cuda(),
                         positions_3d=torch.cat([q["places"] for q in batch]).cuda(), cu_seqlens=ends.cuda(), max_seqlen=max(len(q["tokens"]) for q in batch), compute_mtp_loss=False, **asked)

    def ask(batch, programs): model._programmer_codes = lambda *a, **k: (torch.cat(programs), {}); (e.packed if hasattr(e, "packed") and getattr(e.common, "CODE", "") == "once" else forward)(model, batch, e.gpu, compute_training_metrics=True); return kept.pop("lp")
    try:
        for p in need: p.requires_grad_(False)
        model._compute_training_metric_counts, mdl_model.forward = likelihood, forward; yield ask
    finally:
        model._compute_training_metric_counts, e.run, model._programmer_codes, mdl_model.forward = was
        for p, v in need.items(): p.requires_grad_(v)


# --- the exam -----------------------------------------------------------------------------------------------------------------------------------------------

def ask(x, Q, sweeps, steps, say=lambda *_: None):
    """fills q["right"][way], one yes or no an asked grid, and q["believed"][way]: does the way's program give every demonstration?"""
    e = x.e; flat = [(i, p) for i, q in enumerate(Q) for p in q["shown"]]; own = e.programs_of(dicts([p for _, p in flat]))
    for i, q in enumerate(Q):
        q.update(pool={}, best={}, right={}, believed={}, own=own[[k for k, (j, _) in enumerate(flat) if j == i]], probe=[p for n, p in enumerate(q["shown"][:2]) if not n or sum(map(size, q["shown"][: n + 1])) <= PROBE])
    for q in Q: q["right"]["read"] = [None] * len(q["asked"])
    for a, ok, _ in e.answers([e.question(dicts(q["shown"]), g, y, key=(i, j)) for i, q in enumerate(Q) for j, (g, y) in enumerate(q["asked"])]): Q[a["key"][0]]["right"]["read"][a["key"][1]] = bool(ok)
    single = iter(x.put([(g, y, q["own"]) for q in Q for g, y in q["shown"]]))
    for q in Q: lp = np.array([next(single)[1] for _ in q["shown"]]); np.fill_diagonal(lp, 0.); q["best"]["read, one"] = tuple(map(int, q["own"][lp.sum(0).argmax()])) if len(lp) > 1 else tuple(map(int, q["own"][0]))
    x.judge(Q, [[q["best"]["read, one"]] for q in Q]); say("read")
    for k in range(0, len(Q), TOGETHER):
        part = Q[k: k + TOGETHER]
        for q in part: q["kept"], q["pool"] = q["pool"], {}
        for way, go in (("known", x.whole), ("joined", x.joined), ("any codes", functools.partial(x.any_codes, sweeps=sweeps))):
            if open_ := [q for q in part if q["pool"].get(q["best"].get("so far"), (0,))[0] < len(q["shown"])]: go(open_)
            for q in part: q["best"][way] = q["best"]["so far"] = x.best(q)[0]
        for q in part: q["pool"] = {**q["kept"], **q.pop("pool")}; del q["kept"], q["best"]["so far"]
        say(f"searched {min(k + TOGETHER, len(Q))} of {len(Q)}")
    if steps:
        code = lambda p: e.codes[list(p)].numpy()                                                    # noqa: E731
        for part in e_batches(Q, 40000):
            for q, (v, lp) in zip(part, x.fit(part, [np.stack([code(q["best"]["any codes"]), code(q["best"]["read, one"])]) for q in part], steps)): q["best"]["vectors"], q["fitted"] = v[lp.argmax()], float(lp.max())
            say("vectors")
    for q, other in zip(Q, Q[1:] + Q[:1]): q["best"]["another's"] = other["best"]["any codes"]
    jobs = [(q, way, g, y) for q in Q for way in WAYS[1:] if way in q["best"] for g, y in q["asked"]]
    for (q, way, *_), (ok, _) in zip(jobs, x.put([(g, y, np.asarray(q["best"][way])[None]) for q, way, g, y in jobs])): q["right"].setdefault(way, []).append(bool(ok[0]))
    for q in Q: q["believed"] = {way: q["pool"][q["best"][way]][0] == len(q["shown"]) for way in ("read, one", "known", "joined", "any codes")}
    if steps:
        shown = [(q, g, y) for q in Q for g, y in q["shown"]]; ok = [r[0][0] for r in x.put([(g, y, np.asarray(q["best"]["vectors"])[None]) for q, g, y in shown])]
        for q in Q: q["believed"]["vectors"] = all(o for o, (p, *_) in zip(ok, shown) if p is q)
    return Q


def e_batches(Q, most):
    """tasks fitted together: their demonstrations, twice, for the two starts"""
    out, n = [[]], 0
    for q in Q:
        m = 2 * sum(map(size, q["shown"]))
        if out[-1] and n + m > most: out.append([]); n = 0
        out[-1].append(q); n += m
    return out


def enough(q, whole_task):
    """how many of the asked grids have to be right for a task to count as solved: all (evaluation), or half (barc, as elsewhere in this folder)"""
    return len(q["asked"]) if whole_task else (len(q["asked"]) + 1) // 2


def put_together(q, whole_task):
    """the way that solved q with codes put together as no known program is; None when a known program solves it or no such way does"""
    solved = lambda way: sum(q["right"].get(way, [])) >= enough(q, whole_task)                        # noqa: E731
    return None if solved("known") else next((w for w in ("joined", "any codes") if solved(w)), None)


def report(Q, known, whole_task):
    solved = lambda q, way: bool(q["right"].get(way)) and sum(q["right"][way]) >= enough(q, whole_task)  # noqa: E731
    owners = lambda p, part: sorted({t for k, ts in known.items() if k[part] == p[part] for t in ts})  # noqa: E731
    twins, Q = [q for q in Q if q.get("twin")], [q for q in Q if not q.get("twin")]; out = {"tasks": len(Q), "known programs": len(known), "ways": {}}
    if twins: out["twins of a known task, counted here only"] = {q["task"]: {"of": q["twin"], "solved by": [way for way in WAYS if way in q["right"] and solved(q, way)]} for q in twins}
    for way in WAYS:
        if way in Q[0]["right"]:
            sure = [q for q in Q if q["believed"].get(way)]
            out["ways"][way] = dict(share({(q["task"], j): r for q in Q for j, r in enumerate(q["right"][way])}), solved=sum(solved(q, way) for q in Q), **({"gives every demonstration": len(sure), "and is solved": sum(solved(q, way) for q in sure)} if way in Q[0]["believed"] else {}))
    out["solved by any way with codes"] = sum(any(solved(q, w) for w in ("read", "read, one", "known", "joined", "any codes")) for q in Q); new = []
    for q in Q:
        if way := put_together(q, whole_task):
            p = q["best"][way]; near = min(known, key=lambda k: sum(a != b for a, b in zip(k, p)))
            new.append({"task": q["task"], "way": way, "program": p, "a known rule in other dress": q.get("dress", [])[:12], "read too": solved(q, "read"), "gives every demonstration": q["believed"][way], "tasks with its codes 1 to 4": owners(p, slice(0, CUT))[:12], "tasks with its codes 5 and 6": owners(p, slice(CUT, None))[:12], "codes that differ from the nearest known program": sum(a != b for a, b in zip(near, p))})
    out["solved by codes put together, by no known program"] = {"tasks": len(new), "of these a known rule in other dress": sum(bool(n["a known rule in other dress"]) for n in new), "not solved by reading": sum(not n["read too"] for n in new), "which": new}
    return out


def main():
    a = arguments(__doc__, set=("barc", "barc or evaluation"), tasks=(400, "how many"), sweeps=(2, "over the six places"), steps=(150, "gradient steps for the free vectors")); t0 = time.time(); assets = WORK / a.run / "assets"
    import torch; free, need = torch.cuda.mem_get_info()[0] / 2 ** 30, 21 if a.steps else 8
    if free < need: raise SystemExit(f"{free:.0f} GiB are free on this GPU and this needs {need}, so that a run beside it does not break off" + ("; with 0 gradient steps it needs 8" if a.steps else ""))
    e = Run(a.run, memory=0.2 if a.steps else 0.06)
    if not e.book: raise SystemExit("this run has no codebook")
    C = known_tasks(e, assets); taken = {looks((p["input"], p["output"])): t for t, ps in C.items() for p in ps}; Q = evaluation(a.tasks, assets, taken) if a.set == "evaluation" else barc(a.tasks, taken); known = known_programs(e, C); x = Exam(e, known); say = lambda what: print(f"{time.time() - t0:6.0f} s  {what}", flush=True)  # noqa: E731
    say(f"{len(Q)} tasks; {len(known)} programs of tasks from training, {len(x.fronts)} fronts, {len(x.backs)} backs"); t1 = time.time(); ask(x, Q, a.sweeps, a.steps, say); whole_task = a.set == "evaluation"; adds = {t: added(as_pairs(ps[:FEW])) for t, ps in C.items()}
    for q in Q:
        if put_together(q, whole_task): q["dress"] = x.in_other_dress(q, adds, enough(q, whole_task))
    say("other dress"); out = {"run": e.tag, "set": a.set, "sweeps": a.sweeps, "steps": a.steps, **report(Q, known, whole_task), "programs asked": x.asked, "seconds": round(time.time() - t0), "seconds a task": round((time.time() - t1) / len(Q), 1), "GiB": round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1)}
    (a.out / f"new_tasks-{a.set}-{e.tag}.json").write_text(json.dumps(out, indent=1)); plain = lambda p: np.round(np.asarray(p), 3).tolist() if np.asarray(p).ndim > 1 else list(map(int, p))  # noqa: E731
    (a.out / f"new_tasks-{a.set}-{e.tag}-tasks.json").write_text(json.dumps([{"task": q["task"], "own": q["own"].tolist(), "best": {w: plain(p) for w, p in q["best"].items() if w != "another's"}, "likelihood": {w: q["pool"][q["best"][w]][1] for w in ("read, one", "known", "joined", "any codes")} | ({"vectors": q["fitted"]} if a.steps else {}), "believed": q["believed"], "right": q["right"]} for q in Q]))
    print(json.dumps({k: v for k, v in out.items() if k != "solved by codes put together, by no known program"} | {"put together": {k: v for k, v in out["solved by codes put together, by no known program"].items() if k != "which"}}, indent=1))


if __name__ == "__main__": main()
