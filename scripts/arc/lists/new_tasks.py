"""Can a run solve tasks it never learned with the codes it already has? Nothing is trained: every weight and every code stays as it is.
run.sh <run> <GPU> new_tasks.py [set] [tasks] [sweeps] [steps] [--out folder]          writes new_tasks-<set>-<run>.json, and what was found for every task beside it as new_tasks-<set>-<run>-tasks.json
  set      Three sets made of what the run did learn:
           recoloured   a training task that always puts in one new colour, and puts in the colour of another task instead. The codes of runs that read one code an iteration are known to do this (colour_codes): with
                        `told` most of them have to be solved, or this script does not measure what it says. A run that reads all six codes at once did it in 57% of the questions halfway through its training, so a low
                        number there says nothing against the script. All are known rules in other dress, so none counts as put together
           joined       rules no training task has, the front of one training task's solution and the back of another's (joined_rules.py): which cells, and what is done with them. Only rules whose two tasks the run
                        does with one program each, so both parts are learned and only the two together solve the task. 4 pairs shown, 8 asked. Rules of two parts that two or more training tasks have each are counted
                        apart from the others: what only one task needs may stand in no code of its own
           trained      training tasks the run did learn, asked as if they were new: their own programs are taken out of the list of known ones, and 4 grids it never met are shown, 8 others asked. How much of
                        what is there does the search find again? What it misses here it misses elsewhere too
           Two sets of tasks as they come:
           evaluation   the ARC-AGI-1 evaluation tasks: all demonstrations shown, the tests asked. Refused for a run that had their demonstrations in training
           barc         tasks that language models wrote out of ideas of ARC-AGI-1 training tasks, from the END of the order of mdl_barc_assets.py, so that no run had them: 4 pairs shown, the smallest of 12, 8 asked
           A pair that a task from training has too, turned, mirrored or in other colours: such a BARC task is left out, such an evaluation task is counted apart as a twin
  tasks    how many (400)          steps   gradient steps for the free vectors (150; 0 leaves them out)
  sweeps   times that the search over all codes goes through the six places (2). 0 leaves out `joined` and `any codes` too: only reading, known programs and `told`, some 4,000 programs a task instead of up to 60,000
Up to 19 GiB with free vectors, 6 without. The programs are asked on one or two small pairs. Ask 20 tasks first, into another folder, and look at "seconds a task".
The same command after a stop goes on where the search stood: until the end, what it found stands in an .unfinished file beside the results. An exam that is finished is passed by when it is asked again with no
more tasks, sweeps or steps, so a loop of several can be started again as it is; move its file away to ask once more

The ways to answer. All of them see the same demonstrations and are asked the same grids, upright and in the task's own colours, by the forced check (as written in 99 to 100 of 100, check.py):
  read         the network reads the demonstrations itself, as in training: the programs of all of them side by side
  read, turned the same with the whole task turned and mirrored in all eight ways; the way up that solves most of it counts. More than any answer could use, so what it does not solve reading does not solve
  read, one    the program of ONE demonstration, the one that makes the other demonstrations most likely
  known        one whole program that a pair of a task from training writes. Every such program is tried
  joined       the first codes of a known task and the last codes of another, cut after four, three or two codes. From the best program so far every known front and every known back is tried, then the best
               quarter of them once more from the two best
  told         sets joined and recoloured: the search is told the two tasks. A program of the one and a program of the other, each place from the one or the other, in all ways. If this fails, no search over joined codes can help
  any codes    any six codes of the codebook. From the best so far one place after the other is changed to each of the codes; the next sweeps go on from the three best with the 96 codes that did best at the place
  best codes   of everything above but `told`, the one program under which the demonstrations are most likely: what the free vectors have to beat
  vectors      six free vectors where the codes stood, by gradient steps through the frozen network, from the best program that was searched and from the best that was read (set trained: only from the first). Where
               they give every demonstration and no codes do, the search over the codes goes on once more, from the codes nearest to them where these are likelier than what it had; what it finds counts under `any codes`
  another's    the program that the search found for the next task of the list: what an answer owes to the grid alone
From `known` to `any codes` every way also keeps what the searches before it found, and takes the program under which the demonstrations are most likely. `joined` and `any codes` only search on for tasks
of which no program so far gives every demonstration: a known program that explains a task is not replaced by a new one. The asked grids are read once, at the end, to count.

What the ways tell apart, task by task. Searched, but not read in any direction: the codes could say it, the programmer does not find it. By vectors, but not by the best codes: six codes of this codebook are too
few or too coarse. Vectors give every demonstration and miss the test: the demonstrations did not settle the rule. Not even the vectors give the demonstrations: the network may not have it, and that may be said
only if the same search finds enough again in the set trained. `joined`, `told` and `any codes` over `known`: solved by putting codes together as no known task is written.
Training shows every task turned, mirrored and in other colours, so a known rule with other colours may have been written there. Each task solved by codes put together is therefore asked once more with
every known program, turned and mirrored in all eight ways and with its colours renamed to those of the known task that play the same part: the ground, the colours that are painted over, those that are
painted, and those that only stand there in every pair. If one of them solves it, it is counted as a known rule in other dress."""
from trained import *
from split import as_pairs, tup
import contextlib, gzip, pickle

SHOWN, ASKED, PROBE, LONGEST, FEW = 4, 8, 400, 3600, 4           # pairs shown and asked of a BARC task; tokens of the demonstrations that sort the many programs; of a whole question; pairs read of a known task
CUTS, KEEP, BEAM, SHORT, TOGETHER = (4, 3, 2), 40, 3, 96, 8       # after how many codes a front may end; programs asked on every demonstration; programs changed further; codes a place keeps after the first sweep; tasks searched at once
WAYS = ("read", "read, turned", "read, one", "known", "joined", "told", "any codes", "best codes", "vectors", "another's")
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


def parts(pairs):
    """what a rule does to colours in every pair: {"sizes": have the two grids of a pair one size?, "ground": [the commonest colour of the inputs], and of the others "over": painted over, "on": painted,
    "both", "there": in every input and left alone}. Where a grid changes its size nobody sees what was painted; there a colour that goes out counts as painted over, one that comes in as painted"""
    inside = collections.Counter(v for x, _ in pairs for row in x for v in row); ground = min(inside, key=lambda c: (-inside[c], c)); same = all(len(x) == len(y) and len(x[0]) == len(y[0]) for x, y in pairs)
    turns = [{(u, v) for a, b in zip(x, y) for u, v in zip(a, b) if u != v} if same else {(u, None) for u in of(x) - of(y)} | {(None, v) for v in of(y) - of(x)} for x, y in pairs]
    out = {"sizes": same, "ground": [ground], "over": [], "on": [], "both": [], "there": []}
    for c in sorted(set(range(10)) - {ground}):
        over, on = all(any(u == c for u, _ in t) for t in turns), all(any(v == c for _, v in t) for t in turns)
        if over or on or all(c in of(x) for x, _ in pairs): out["both" if over and on else "over" if over else "on" if on else "there"].append(c)
    return out


def namings(mine, theirs, most=24):
    """the ways to give a task's colours the names of those to which another rule does the same, and the names they have. A kind of which the two have not equally many keeps its names; [] when one rule changes sizes and the other does not"""
    if mine["sizes"] != theirs["sizes"]: return []
    kinds = [k for k in ("ground", "over", "on", "both", "there") if 0 < len(mine[k]) == len(theirs[k])]; these = [c for k in kinds for c in mine[k]]
    ways = itertools.islice(itertools.product(*(itertools.permutations(theirs[k]) if len(theirs[k]) < 4 else [theirs[k]] for k in kinds)), most)
    return list(dict.fromkeys([tuple(range(10)), *(tuple(renamed(these, [c for part in way for c in part]).values()) for way in ways)]))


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
    """{task from training: its pairs}. With RE-ARC the 400 training tasks are not in the run's task file; their own pairs stand for them. BARC tasks are left out, so that a run with them searches the same list"""
    return {**e.own, **{t: [*v["train"], *(p for p in v.get("test", []) if "output" in p)] for t, v in json.loads((assets / "challenges.json").read_text()).items() if not t.startswith("barc")}}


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


def trained(e, many):
    """training tasks on grids the run never met, four of them shown"""
    out = []
    for t in sorted(e.tasks, key=lambda t: zlib.crc32(t.encode())):
        pairs = as_pairs(e.unseen[t][: SHOWN + ASKED])
        if len(pairs) == SHOWN + ASKED and sum(map(size, pairs[:SHOWN])) + max(map(size, pairs[SHOWN:])) <= LONGEST: out.append({"task": t, "shown": sorted(pairs[:SHOWN], key=size), "asked": pairs[SHOWN:], "learned": True})
    return out[:many]


def recoloured(x, C, many):
    """rules that put in one new colour, given the colour of another such task. Both tasks are done by the run with one program each"""
    puts = {}
    for t in x.e.tasks:
        pairs = as_pairs(x.e.unseen[t][: SHOWN + ASKED]); new = [of(y) - of(g) for g, y in pairs]
        if t in C and len(pairs) == SHOWN + ASKED and len(new[0]) == 1 and all(v == new[0] for v in new) and sum(map(size, pairs[:SHOWN])) + max(map(size, pairs[SHOWN:])) <= LONGEST: puts[t] = min(new[0]), pairs
    does, out = able(x, puts), []
    for t in sorted(does, key=lambda t: zlib.crc32(t.encode())):
        c, pairs = puts[t]; others = [(o, puts[o][0]) for o in sorted(does, key=lambda o: zlib.crc32(f"{t} {o}".encode())) if puts[o][0] != c and not any(puts[o][0] in of(g) for g, _ in pairs)]
        if others: o, to = others[0]; pairs = [(g, tuple(tuple(to if v == c else v for v in row) for row in y)) for g, y in pairs]; out.append({"task": f"{t} in {to}", "parents": (t, o), "shown": sorted(pairs[:SHOWN], key=size), "asked": pairs[SHOWN:]})
    print(f"{len(puts)} tasks put in one new colour; the run does {len(does)} of them with one program", flush=True)
    return out[:many]


def able(x, tasks, share_right=.5):
    """those of these training tasks that the run does with one fixed program: one that it wrote for a pair of the task is right on half of eight grids it never met"""
    mine = {t: np.array(ps) for t in tasks if (ps := [p for p, ts in x.known.items() if t in ts])}; asked = [(t, g, y) for t in sorted(mine) for g, y in as_pairs(x.e.unseen[t][:ASKED])]; count = {}
    for (t, *_), (ok, _) in zip(asked, x.put([(g, y, mine[t]) for t, g, y in asked])): count[t] = count.get(t, 0) + ok
    return {t for t, n in count.items() if n.max() >= share_right * ASKED}


def joined_rules(x, many, path=Path(__file__).with_name("joined_rules.json.gz"), share_right=.5):
    """the rules of joined_rules.py whose two tasks the run does with one program each"""
    rules = json.loads(gzip.decompress(path.read_bytes())); mine = {t for r in rules for t in (r["front of"], r["back of"])}; does = able(x, mine, share_right); both = [r for r in rules if {r["front of"], r["back of"]} <= does]; grid = lambda g: tuple(tuple(map(int, row)) for row in g)  # noqa: E731
    several = lambda r: {"several": min(r["tasks with the front"], r["tasks with the back"]) > 1} if "tasks with the front" in r else {}  # noqa: E731       # does more than one task from training have each of its parts?
    print(f"{len(rules)} joined rules; the run does {len(does)} of their {len(mine)} tasks with one program, both tasks of {len(both)} rules, {sum(several(r).get('several', False) for r in both)} of them of two parts that several tasks have", flush=True)
    return [{"task": r["task"], "parents": (r["front of"], r["back of"]), **several(r), **{k: [tuple(map(grid, p)) for p in r[k]] for k in ("shown", "asked")}} for r in both[:many]]


def known_programs(e, C):
    """{program: the tasks from training whose pairs write it}, a few pairs a task"""
    pairs = [(t, p) for t, ps in sorted(C.items()) for p in ps[:FEW]]; out = {}
    for (t, _), c in zip(pairs, e.programs_of([p for _, p in pairs])): out.setdefault(tuple(map(int, c)), set()).add(t)
    return out


# --- the search -----------------------------------------------------------------------------------------------------------------------------------------------

class Exam:
    """q["pool"]: {program: (demonstrations right, their log likelihood)}; q["best"][way]: the program a way ends with"""

    def __init__(self, e, known):
        self.e, self.known, every = e, known, np.array(list(known)); self.every, self.halves = every, {c: (np.unique(every[:, :c], axis=0), np.unique(every[:, c:], axis=0)) for c in CUTS}; self.asked, self.entries = 0, len(e.codes)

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

    def open(self, Q): return [q for q in Q if not q["pool"] or q["pool"][self.best(q)[0]][0] < len(q["shown"])]              # no program so far gives every demonstration

    def told(self, Q):
        masks = np.array(list(itertools.product((False, True), repeat=self.e.steps))[1:-1]); mine = [[np.array([p for p, ts in self.known.items() if t in ts]) for t in q["parents"]] for q in Q]
        offers = [np.unique(np.concatenate([np.where(masks, a, b) for a in front for b in back]), axis=0) for front, back in mine]
        self.judge(Q, [self.top(ps, lp, KEEP) for ps, lp in zip(offers, self.likely(Q, offers))])

    def joined(self, Q):
        for cut in CUTS:
            if left := self.open(Q): self.joined_after(cut, left)

    def joined_after(self, cut, Q):
        F, B = ([half] * len(Q) for half in self.halves[cut]); few = lambda parts, lp: parts[np.argsort(-lp, kind="stable")[: max(KEEP, len(parts) // 4)]]  # noqa: E731
        for wide in (1, 2):
            offers = [np.concatenate([part for p in self.best(q, wide) for part in (np.hstack([np.tile(p[:cut], (len(b), 1)), b]), np.hstack([f, np.tile(p[cut:], (len(f), 1))]))]) for q, f, b in zip(Q, F, B)]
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

    def near(self, Q, many=8):
        """goes on from the codes nearest to the free vectors: these six, these with one place changed to another near code, then one sweep over all codes"""
        offers = []
        for q in Q:
            v = np.asarray(q["best"]["vectors"], np.float32); close = np.argsort(-(v @ self.e.codes.numpy().T), axis=1)[:, :many]; new = np.tile(close[:, 0], (self.e.steps * many, 1))
            for n, (place, k) in enumerate(itertools.product(range(self.e.steps), range(many))): new[n, place] = close[place, k]
            offers.append(new)
        self.judge(Q, offers); self.any_codes(Q, 1)

    def in_other_dress(self, q, does, right):
        """the known tasks whose program solves q turned, mirrored or in other colours. does: {known task: its parts()}; right: how many of the asked grids have to be right"""
        mine, groups = parts(q["shown"]), {}
        for p, ts in self.known.items():
            for t in ts:
                for names in namings(mine, does[t]): groups.setdefault(names, set()).add(p)
        open_ = [(k, dict(enumerate(names)), sorted(ps)) for names, ps in groups.items() for k in range(8)]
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

def ask(x, Q, sweeps, steps, say=lambda *_: None, kept=None):
    """fills q["right"][way], one yes or no an asked grid, and q["believed"][way]: does the way's program give every demonstration? kept: a file for what the search found, so that a stopped exam goes on there"""
    e = x.e; flat = [(i, p) for i, q in enumerate(Q) for p in q["shown"]]; own = e.programs_of(dicts([p for _, p in flat]))
    for i, q in enumerate(Q):
        q.update(pool={}, best={}, right={}, believed={}, likelihood={}, own=own[[k for k, (j, _) in enumerate(flat) if j == i]], probe=[p for n, p in enumerate(q["shown"][:2]) if not n or sum(map(size, q["shown"][: n + 1])) <= PROBE])

    def settle(part, way):
        for q in part: q["best"][way] = p = x.best(q)[0]; q["believed"][way], q["likelihood"][way] = q["pool"][p][0] == len(q["shown"]), q["pool"][p][1]
    for n in range(0, len(Q), 32):                                                                  # reading, in all eight directions
        views = [(q, k, dress(q["shown"], k, range(10)), dress(q["asked"], k, range(10))) for q in Q[n: n + 32] for k in range(8)]; got = {}
        for a, ok, _ in e.answers([e.question(dicts(shown), g, y, key=(v, j)) for v, (*_, shown, asked) in enumerate(views) for j, (g, y) in enumerate(asked)]): got[a["key"]] = bool(ok)
        for v, (q, k, *_) in enumerate(views):
            right = [got[v, j] for j in range(len(q["asked"]))]
            if not k: q["right"]["read"] = right
            if not k or sum(right) > sum(q["right"]["read, turned"]): q["right"]["read, turned"] = right
    single = iter(x.put([(g, y, q["own"]) for q in Q for g, y in q["shown"]])); one = []
    for q in Q: lp = np.array([next(single)[1] for _ in q["shown"]]); np.fill_diagonal(lp, 0.); one.append([tuple(map(int, q["own"][lp.sum(0).argmax() if len(lp) > 1 else 0]))])
    x.judge(Q, one); settle(Q, "read, one"); say("read"); parts_ = ("pool", "best", "believed", "likelihood"); done = pickle.loads(kept.read_bytes()) if kept and kept.exists() else {}
    for k in range(0, len(Q), TOGETHER):
        part = Q[k: k + TOGETHER]
        if all(q["task"] in done for q in part):
            for q in part: q.update(zip(parts_, done[q["task"]]))
            continue
        for q in part: q["kept"], q["pool"] = q["pool"], {}
        if made := [q for q in part if "parents" in q]:
            x.told(made); settle(made, "told")
            for q in made: q["pool"] = {}
        for way, go in (("known", x.whole), ("joined", x.joined), ("any codes", functools.partial(x.any_codes, sweeps=sweeps)))[: 3 if sweeps else 1]:
            if left := x.open(part): go(left)
            settle(part, way)
        for q in part: q["pool"] = {**q.pop("kept"), **q["pool"]}
        settle(part, "best codes"); say(f"searched {min(k + TOGETHER, len(Q))} of {len(Q)}")
        if kept: done.update({q["task"]: [dict(q[f]) for f in parts_] for q in part}); new = kept.with_suffix(".new"); new.write_bytes(pickle.dumps(done)); new.replace(kept)
    last = "any codes" if sweeps else "known"
    if steps:
        code = lambda p: e.codes[list(p)].numpy(); starts = lambda q: (last,) if q.get("learned") else (last, "read, one")  # noqa: E731
        for part in e_batches(Q, 40000):
            for q, (v, lp) in zip(part, x.fit(part, [np.stack([code(q["best"][way]) for way in starts(q)]) for q in part], steps)): q["best"]["vectors"], q["likelihood"]["vectors"] = v[lp.argmax()], float(lp.max())
            say("vectors")
        shown = [(q, g, y) for q in Q for g, y in q["shown"]]; ok = [r[0][0] for r in x.put([(g, y, np.asarray(q["best"]["vectors"])[None]) for q, g, y in shown])]
        for q in Q: q["believed"]["vectors"] = all(o for o, (p, *_) in zip(ok, shown) if p is q)
        missed = [q for q in Q if sweeps and q["believed"]["vectors"] and not q["believed"]["any codes" if q.get("learned") else "best codes"]]     # does the codebook lack it, or did the search miss it?
        for k in range(0, len(missed), TOGETHER):
            for q in (part := missed[k: k + TOGETHER]):
                if q.get("learned"): q["pool"].pop(q["best"]["read, one"], None)                     # what it read off a task it learned is no find
            x.near(part); found = [q for q in part if not x.open([q])]; settle(found, "any codes"); settle(found, "best codes")
            for q in found: q["found from the vectors"] = True
        say(f"once more from the vectors of {len(missed)}")
    for q, other in zip(Q, Q[1:] + Q[:1]): q["best"]["another's"] = other["best"][last]
    jobs = [(q, way, g, y) for q in Q for way in WAYS if way in q["best"] for g, y in q["asked"]]
    for (q, way, *_), (ok, _) in zip(jobs, x.put([(g, y, np.asarray(q["best"][way])[None]) for q, way, g, y in jobs])): q["right"].setdefault(way, []).append(bool(ok[0]))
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
    """how many of the asked grids have to be right for a task to count as solved: all (evaluation), or half (every other set, as elsewhere in this folder)"""
    return len(q["asked"]) if whole_task else (len(q["asked"]) + 1) // 2


def finished(file, a):
    """was this exam asked to its end before, with as many tasks, sweeps and steps?"""
    old = json.loads(file.read_text()) if file.exists() else {}
    return all(old.get(k, -1) >= v for k, v in (("asked for", a.tasks), ("sweeps", a.sweeps), ("steps", a.steps)))


def put_together(q, whole_task):
    """the ways that solved q with codes put together as no known program is, and whose program gives every demonstration; none when a known program solves it"""
    solved = lambda way: sum(q["right"].get(way, [])) >= enough(q, whole_task)                        # noqa: E731
    return [] if solved("known") else [w for w in ("joined", "told", "any codes") if w in q["right"] and solved(w) and q["believed"][w]]


def report(Q, known, whole_task):
    solved = lambda q, way: way in q["right"] and sum(q["right"][way]) >= enough(q, whole_task)       # noqa: E731
    owners = lambda p, part: {t for k, ts in known.items() if k[part] == p[part] for t in ts}         # noqa: E731
    twins, Q = [q for q in Q if q.get("twin")], [q for q in Q if not q.get("twin")]; out = {"tasks": len(Q), "known programs": len(known), "ways": {}}; ways = [w for w in WAYS if w in Q[0]["right"]]
    if twins: out["twins of a known task, counted here only"] = {q["task"]: {"of": q["twin"], "solved by": [way for way in ways if solved(q, way)]} for q in twins}
    for way in ways:
        sure = [q for q in Q if q["believed"].get(way)]
        out["ways"][way] = dict(share({(q["task"], j): r for q in Q for j, r in enumerate(q["right"][way])}), solved=sum(solved(q, way) for q in Q), **({"gives every demonstration": len(sure), "and is solved": sum(solved(q, way) for q in sure)} if way in Q[0]["believed"] else {}))
    by = lambda *ws: {q["task"] for q in Q if any(solved(q, w) for w in ws)}; read, found, codes, free = by("read", "read, turned", "read, one"), by("known", "joined", "any codes"), by("best codes"), by("vectors")  # noqa: E731
    out["task by task"] = {"read": len(read), "searched, not read": len(found - read), "read, not searched": len(read - found), "neither": len(Q) - len(read | found)}
    if Q[0].get("learned"): out["of the tasks that one program read off one pair solves, the search solves"] = [len(by("read, one") & by("any codes")), len(by("read, one"))]
    if "vectors" in ways:
        mine = by("any codes") if Q[0].get("learned") else codes; rest = [q for q in Q if q["task"] not in read | found | free]
        out["task by task"] |= {"vectors, not the best codes": len(free - mine), "the best codes, not vectors": len(mine - free), "codes found only from the vectors": sum(q.get("found from the vectors", False) for q in Q),
                                "nothing, but vectors give every demonstration": sum(q["believed"]["vectors"] for q in rest), "nothing, and vectors do not even give the demonstrations": sum(not q["believed"]["vectors"] for q in rest)}
    new = []
    for q in Q:
        if ws := put_together(q, whole_task):
            p = q["best"][ws[0]]; near = min(known, key=lambda k: sum(a != b for a, b in zip(k, p))); cut = next((c for c in CUTS if owners(p, slice(0, c)) and owners(p, slice(c, None))), None)
            new.append({"task": q["task"], "ways": ws, "program": p, "a known rule in other dress": q.get("dress", [])[:12], "read too": q["task"] in read, "codes that differ from the nearest known program": sum(a != b for a, b in zip(near, p)),
                        **({"made of": q["parents"]} if "parents" in q else {}), **({"first codes": cut, "stand in": sorted(owners(p, slice(0, cut)))[:12], "the others in": sorted(owners(p, slice(cut, None)))[:12]} if cut else {})})
    pure = [n for n in new if not n["a known rule in other dress"]]
    by_way = lambda ns: {w: sum(w in n["ways"] for n in ns) for w in ("joined", "told", "any codes") if w in ways}; solving = lambda w, ns: {n["task"] for n in ns if w in n["ways"]}  # noqa: E731
    out["solved by codes put together, by no known program"] = {"tasks": len(new), "of these a known rule in other dress": len(new) - len(pure), "PUT TOGETHER": len(pure), "by way": by_way(pure), "not read in any direction": sum(not n["read too"] for n in pure), "which": new}
    if any("several" in q for q in Q):
        for name, yes in (("rules of two parts that several tasks have", True), ("rules with a part that only one task has", False)):
            ts = [q["task"] for q in Q if q.get("several", False) == yes]
            if ts: out[name] = {"tasks": len(ts), "solved by a known program": len(by("known") & set(ts)), **{f"put together, {w}": share({(t, 0): t in solving(w, pure) for t in ts}) for w in ("told", "any codes") if w in ways}}
    return out


def main():
    a = arguments(__doc__, set=("joined", "recoloured, joined, trained, evaluation or barc"), tasks=(400, "how many"), sweeps=(2, "over the six places"), steps=(150, "gradient steps for the free vectors")); t0 = time.time(); assets = WORK / a.run / "assets"
    import torch; free, need = torch.cuda.mem_get_info()[0] / 2 ** 30, 21 if a.steps else 8
    if free < need: raise SystemExit(f"{free:.0f} GiB are free on this GPU and this needs {need}, so that a run beside it does not break off" + ("; with 0 gradient steps it needs 8" if a.steps else ""))
    e = Run(a.run, memory=0.2 if a.steps else 0.06)
    if not e.book: raise SystemExit("this run has no codebook")
    if finished(done := a.out / f"new_tasks-{a.set}-{e.tag}.json", a): return print(f"finished before: {done}")
    C = known_tasks(e, assets); taken = {looks((p["input"], p["output"])): t for t, ps in C.items() for p in ps}; say = lambda what: print(f"{time.time() - t0:6.0f} s  {what}", flush=True)  # noqa: E731
    Q = {"trained": lambda: trained(e, a.tasks), "evaluation": lambda: evaluation(a.tasks, assets, taken), "barc": lambda: barc(a.tasks, taken)}.get(a.set, list)()
    C = {t: ps for t, ps in C.items() if t not in {q["task"] for q in Q}}; known = known_programs(e, C); x = Exam(e, known); Q = joined_rules(x, a.tasks) if a.set == "joined" else recoloured(x, C, a.tasks) if a.set == "recoloured" else Q
    if not Q: raise SystemExit("no such tasks for this run")
    say(f"{len(Q)} tasks; {len(known)} programs of tasks from training"); t1 = time.time(); kept = a.out / f"new_tasks-{a.set}-{e.tag}-{a.tasks}-{a.sweeps}.unfinished"; ask(x, Q, a.sweeps, a.steps, say, kept); whole_task = a.set == "evaluation"; does = {t: parts(as_pairs(ps)) for t, ps in C.items()}
    for q in Q:
        if put_together(q, whole_task): q["dress"] = [q["parents"][0]] if a.set == "recoloured" else x.in_other_dress(q, does, enough(q, whole_task))
    say("other dress"); out = {"run": e.tag, "set": a.set, "asked for": a.tasks, "sweeps": a.sweeps, "steps": a.steps, **report(Q, known, whole_task), "programs asked": x.asked, "seconds": round(time.time() - t0), "seconds a task": round((time.time() - t1) / len(Q), 1), "GiB": round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1)}
    plain = lambda p: np.round(np.asarray(p), 3).tolist() if np.asarray(p).ndim > 1 else list(map(int, p))  # noqa: E731
    (a.out / f"new_tasks-{a.set}-{e.tag}-tasks.json").write_text(json.dumps([{"task": q["task"], "own": q["own"].tolist(), "best": {w: plain(p) for w, p in q["best"].items() if w != "another's"}, **{k: q[k] for k in ("parents", "dress", "likelihood", "believed", "right") if k in q}} for q in Q]))
    done.write_text(json.dumps(out, indent=1)); kept.unlink(missing_ok=True); print(json.dumps({k: v for k, v in out.items() if k != "solved by codes put together, by no known program"} | {"put together": {k: v for k, v in out["solved by codes put together, by no known program"].items() if k != "which"}}, indent=1))


if __name__ == "__main__": main()
