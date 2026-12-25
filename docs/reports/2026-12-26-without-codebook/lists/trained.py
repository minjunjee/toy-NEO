"""A trained run of NEO on ARC as three things: it reads the program off a pair, runs a program on a grid, and writes the grid that comes out. Shared by the scripts of this folder, started by
run.sh <run> <GPU 0-3> <script.py> [arguments], which sets the switches the run was trained with.

    from trained import *
    e = Run("neo_on_arc_base_spliced_off_s42")              its last checkpoint, or the one that CKPT names (CKPT=tiny.epoch100.pt before run.sh)
    e.own[task], e.unseen[task]                             the 400 training tasks: their own pairs, and 16 RE-ARC pairs the run was not trained on (JUDGE = [:8] to accept a list, MEASURE = [8:] to count)
    e.programs_of([pair, ...])                              (pairs, 6) the codes of every pair {"input", "output"}, read alone. One row is one program
    e.apply([(grid, program), ...])                         the grid each program makes of its grid, really decoded token by token; None where it writes no grid. The first call compiles for a minute
    e.chain([(grid, [program, ...]), ...])                  a list of programs, one run of the network for each and a written grid in between: [[grid after 1, grid after 2, ..], ..], shorter after a None
    e.check([(x, y, program), ...])                         forced check, 4 times as fast as writing: (right, log likelihood of y, its tokens). Right: every token is the most likely one given the true ones before it
    e.practised(operation, task)                            the program of a turn or an exchange, commonest code at each place, read on grids of the other half of the tasks
    library(e.tag)                                          the unnamed programs that library.py found and wrote down

A program is the six codes of one pair, or (pairs, 6) for several pairs side by side, such as all demonstrations of a task; without a codebook its vectors (.., 6, size). Whether the network reads them one an
iteration or all at once is the run's own setting and handled here. `ends`, a last item in apply and check, says where the pairs ended, (column, row) each: the network sees that place and nothing
else of them. Without it the programs hang on pairs of one cell; for a task's own program that changes 1 answer in 100 (check.py)."""
import argparse, collections, copy, functools, itertools, json, os, pickle, random, sys, time, zlib
from pathlib import Path
import numpy as np

HERE, DATA = Path(__file__).resolve().parent, Path("/data/minjun_dev/toy-NEO")
SCRIPTS = next(p for p in (HERE.parent, Path.home() / "toy-NEO/scripts/arc") if (p / "mdl_primitives.py").exists())        # the second only while this folder stands outside the repository
REPORTS = p if (p := HERE.parents[2] / "docs/reports/neo-on-arc").is_dir() else HERE / "out"
WORK, RUNS, TREE = DATA / "arc/external/mdl_work", DATA / "runs_mdlarc", DATA / "arc/external/mdlARC_neo_bank/src"        # the runs' own code and checkpoints; TREE: the operations (bank.py, ops.py, kinds.py, bank_practice.py)
sys.path.insert(0, str(SCRIPTS))
import mdl_edit_list, mdl_model, mdl_primitives as P  # noqa: E402
from mdl_edit_list import OPERATIONS, tokens  # noqa: E402

CELL = {"input": [[0]], "output": [[1]]}                                   # stands for a pair that only hands its program over; its grids are never read
LOOK = os.environ.get("LOOK", "codes")
JUDGE, MEASURE, FULL = slice(0, 8), slice(8, 16), 930                      # FULL: tokens of the largest grid
GROUPS = ("exchange", "turn 2,4,5", "turn 1,3,6,7")                        # the last four share their codes in the runs so far
group = lambda o: "exchange" if o[0] == "exchange" else "turn 2,4,5" if o[1] in (2, 4, 5) else "turn 1,3,6,7"  # noqa: E731
end_of = lambda p: (len(p["output"][0]), len(p["output"]) - 1)             # noqa: E731    (column, row) of a pair's end token


def arguments(doc, **more):
    """The command line of a script: <run>, then its own numbers in this order, name=(what it is without one, help), and --out."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("run")
    for name, (usual, what) in more.items(): p.add_argument(name, nargs="?", type=type(usual), default=usual, help=f"{what} ({usual})")
    p.add_argument("--out", type=Path, default=REPORTS, help=f"folder of the results ({REPORTS})")
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True); return a


def share(answers):
    """{(task, ...): right} -> the share, its interval when the tasks are drawn again, questions, tasks"""
    s = P.share_right(answers); return dict(right=s["right %"], ci=s["95% over tasks"], n=s["questions"], tasks=s["tasks"])


def in_one_piece(f):
    """evaluate.py's padding, done on the CPU and then sent once"""
    def whole(rows, x, device, **more): t = f(rows, x, "cpu", **more); return tuple(v.to(device) for v in t) if isinstance(t, tuple) else t.to(device)
    whole.whole = True; return whole


def with_spare(f):
    """evaluate.py's cache for the grid being written, 8 places longer. A row that fills its last place in the middle of a drafted block ends up to 2 places past the cache, and as the others of its batch go on it is
    written there: the GPU stops with "index out of bounds" (check/overrun.py makes it happen). It takes a row without an end and a length that rounding up to 128 does not cover, so most calls never meet it."""
    def more(*given, decode_slots, **named): return f(*given, decode_slots=decode_slots + 8, **named)
    more.spare = True; return more


class Table:
    """Stands in for the codebook of a run without one, so that a program is six numbers there too: every vector that is read gets a number of its own, the same number only if all its 32 digits are the same.
    Rows are kept as they were read (float32, length 1, as Program.forward makes them), so a program handed back by its numbers is the vectors themselves."""

    def __init__(self, torch, size): self.torch, self.rows, self.n, self.at = torch, torch.zeros(4096, size), 0, {}

    def add(self, values):
        """(.., size) -> their numbers (..), new rows in the order given"""
        v = values.detach().float().cpu().contiguous(); flat = v.reshape(-1, v.shape[-1]); out = []
        while self.n + len(flat) > len(self.rows): self.rows = self.torch.cat([self.rows, self.torch.zeros_like(self.rows)])
        for r, key in zip(flat, map(bytes, flat.numpy())):
            if key not in self.at: self.rows[self.n] = r; self.at[key] = self.n; self.n += 1
            out.append(self.at[key])
        return np.array(out).reshape(v.shape[:-1])

    def __getitem__(self, i): return self.rows[: self.n][i]


TABLE = None                                                               # the table of the run that is loaded, None for a run with a codebook


def save_programs(programs, folder, name, tag):
    """A list of programs as `library` reads it; without a codebook the numbers are 0, 1, 2, .. and the vectors stand beside them in a .npy file"""
    if TABLE is not None: np.save(Path(folder) / f"{name}-{tag}.vectors.npy", TABLE[np.array(programs).ravel()].numpy()); programs = np.arange(np.size(programs)).reshape(len(programs), -1).tolist()
    (Path(folder) / f"{name}-{tag}.json").write_text(json.dumps(programs))


def library(tag, folder=REPORTS, name="library"):
    programs, vectors = json.loads((Path(folder) / f"{name}-{tag}.json").read_text()), Path(folder) / f"{name}-{tag}.vectors.npy"
    if (TABLE is not None) != vectors.exists(): raise SystemExit(f"{name}-{tag}: a library with vectors for a run with a codebook, or without them for a run without one")
    if vectors.exists(): number = TABLE.add(TABLE.torch.from_numpy(np.load(vectors))); programs = [number[p] for p in np.array(programs)]
    return [tuple(map(int, d)) for d in programs]


def grids(assets):
    """{"own", "unseen"}: mdl_edit_list.py makes them in half a minute, the same in every call. Kept in cache/ under the name of what the run was trained on and of the maker's state."""
    trained = assets / "rearc_challenges.json"; what = f"{trained.resolve().parents[1].name}-{trained.stat().st_size}" if trained.exists() else "base"
    kept = HERE / "cache" / f"grids-{what}-{zlib.crc32(Path(mdl_edit_list.__file__).read_bytes()):08x}.json"
    if not kept.exists():
        made = P.listed(argparse.Namespace(assets=assets, grids=16, grid_tokens=900)); kept.parent.mkdir(exist_ok=True); part = kept.with_suffix(f".{os.getpid()}")
        part.write_text(json.dumps({k: made[k] for k in ("own", "unseen")})); part.replace(kept)
    return json.loads(kept.read_text())


class Run(P.Network):
    """most: tokens in a batch. Beside trainings on the same GPU the time goes by the number of batches: ask much in one call. Another batch rounds differently, about 1 code and 1 plain answer in 100 change, so
    compare runs with the same number; the measuring scripts here have 20000, half as fast. 60000 stays under the 6 GiB that `memory` allows."""

    def __init__(self, run, most=60000, memory=0.06):
        import torch
        work, name = WORK / run, os.environ.get("CKPT", "tiny.pt"); switches = work / f"specs/neo/{run}.environment.json"
        if wrong := {k: v for k, v in (json.loads(switches.read_text()) if switches.exists() else {}).items() if os.environ.get(k) != v}: raise SystemExit(f"{run}: start it with run.sh, it was trained with {wrong}")
        lists = grids(work / "assets"); torch.cuda.set_per_process_memory_fraction(memory)
        common, model, saved = mdl_model.load(work / "src", RUNS / f"{run.replace('_', '-')}-d384-e330/pretrain" / name)
        if saved.get("epoch") != 330 and name == "tiny.pt": raise SystemExit(f"{run}: the checkpoint is of epoch {saved.get('epoch')}")
        sys.path.append(str(TREE)); import output_rules, spliced_programs              # behind the run's own code, which has its own of them if it practised operations
        self.writer = copy.deepcopy(model).to(torch.bfloat16).eval()                   # evaluate.py casts to half precision before it decodes
        super().__init__(common, model, most, True); right = model._compute_training_metric_counts

        def with_likelihood(logits, targets, valid, sequence_ids=None, num_sequences=None):
            lp = torch.log_softmax(logits[valid].float(), -1).gather(1, targets[valid][:, None])[:, 0]; zero = torch.zeros(num_sequences, device=lp.device)
            self.lp, self.n = (zero.index_add(0, sequence_ids[valid], v).tolist() for v in (lp, torch.ones_like(lp)))
            return right(logits, targets, valid, sequence_ids, num_sequences)
        model._compute_training_metric_counts = with_likelihood
        if getattr(common, "CODE", "") == "once": self.run = self.packed
        if not self.book: globals()["TABLE"] = self.codes = Table(torch, self.size)
        self.torch, self.rules, self.spliced, self.do = torch, output_rules, spliced_programs, output_rules.carried_out
        self.tag = run + ("" if name == "tiny.pt" else "-" + name.replace("tiny.", "").replace(".pt", ""))
        self.trained = {"epoch": saved.get("epoch"), "changed sequences": saved.get("spliced"), "bank": saved.get("bank")}; self.own, self.unseen = lists["own"], lists["unseen"]
        self.tasks = [t for t in sorted(self.own) if len(self.own[t]) >= 2 and sum(tokens(p[k]) for p in self.own[t] for k in ("input", "output")) <= 3600]

    def answers(self, questions):
        """Without a codebook "chosen" are the numbers of the vectors in the table, given out in the order of the questions and not in the order they are read, short ones first"""
        out = super().answers(questions)
        if not self.book:
            place = {id(q): i for i, q in enumerate(questions)}
            for _, _, w in sorted((r for r in out if r[2] is not None), key=lambda r: place[id(r[0])]): w["chosen"] = self.codes.add(w["values"])
        return out

    # --- questions: what `answers` checks and `greedy` writes -------------------------------------------------------------------------------------------

    def question(self, pairs, x, y, program=None, ends=None, **about):
        """pairs: demonstrations the network reads itself; or, with a program, None (cells) or the pairs whose places its codes take."""
        if program is not None:
            v = self.torch.as_tensor(np.asarray(program)); v = v if v.is_floating_point() else self.codes[v]; v = v if v.ndim == 3 else v[None]
            about["program"] = self.reads(v); pairs = pairs or [CELL] * len(v)
        q = super().question(pairs, x, y, **about); q["grid"] = x
        if ends is not None: q["places"][(q["tokens"] == self.common.END_PAIR_TOKEN_ID).nonzero()[: q["pairs"], 0], :2] = self.torch.tensor(ends, dtype=q["places"].dtype)
        return q

    def packed(self, model, batch, gpu, **asked):
        """mdl_model.forward with the index lists of the batch built on the CPU, as in training, and sent in one piece. The network finds the same lists itself, but reads some 60 numbers back for it, and every read waits for the other processes on the GPU."""
        import target_demo_attention as T
        torch, flat = self.torch, []; plan = T.build_code_once_plan(torch.cat([q["tokens"] for q in batch]), torch.tensor([0, *itertools.accumulate(len(q["tokens"]) for q in batch)], dtype=torch.int32), torch.tensor([q["sep"] + 1 for q in batch]))
        walk = lambda v, do: {k: walk(x, do) for k, x in v.items()} if isinstance(v, dict) else do(v) if torch.is_tensor(v) else v  # noqa: E731
        walk(plan, lambda v: flat.append(v.flatten().long())); sent, at = torch.cat(flat).cuda(), [0]
        def back(v): a = at[0]; at[0] += v.numel(); return sent[a:at[0]].view(v.shape).to(v.dtype)
        return mdl_model.forward(model, batch, gpu, prefix_layout={"attention_pattern": "pair_group", "code_once_plan": walk(plan, back)}, **asked)

    def forward(self, batch, programs=None):
        out = super().forward(batch, programs)
        for q, lp, n in zip(batch, self.lp, self.n): q["lp"], q["n"] = lp, n
        return out

    def programs_of(self, pairs, short=True):
        """short=False: the pair stands behind itself as the question, twice the tokens and the same codes up to rounding; the way the numbers of measure_operations.py and library.py were made."""
        out, asked = [None] * len(pairs), lambda p: CELL if short else p  # noqa: E731
        for q, _, w in self.answers([self.question([p], asked(p)["input"], asked(p)["output"], key=i) for i, p in enumerate(pairs)]): out[q["key"]] = w["chosen"][0]
        return np.stack(out) if out else np.zeros((0, self.steps), int)

    def look(self, program):
        """What two programs are compared by where a search asks for the library programs that look most like one: their code vectors, one behind the other (as for NEO; every one has length 1, with a codebook and without).
        LOOK=reads before run.sh: what the executor reads of them instead, the sum over the six places of vector times the matrix of its place, at one length"""
        v = self.codes[np.asarray(program)]; return self.reads(v[None])[0, 1].numpy() / self.width ** .5 if LOOK == "reads" else v.numpy().ravel()

    def check(self, items):
        out = np.zeros((3, len(items)))
        for q, ok, _ in self.answers([self.question(None, x, y, d, *ends, key=i) for i, (x, y, d, *ends) in enumerate(items)]): out[:, q["key"]] = ok, q["lp"], q["n"]
        return out[0] > 0, out[1], out[2]

    def apply(self, items, **how): return self.greedy([self.question(None, x, [[0]], d, *ends) for x, d, *ends in items], **how)

    def chain(self, jobs):
        out, s = [[] for _ in jobs], 0
        while todo := [i for i, (_, ds) in enumerate(jobs) if len(ds) > s == len(out[i]) and (s == 0 or out[i][-1] is not None)]:
            for i, g in zip(todo, self.apply([(out[i][-1] if s else jobs[i][0], jobs[i][1][s]) for i in todo])): out[i].append(g)
            s += 1
        return out

    @functools.cached_property
    def alone(self): return P.Alone(self, self.own, self.unseen, self.spliced, dict(turn=16, exchange=8))            # every turn and exchange shown alone; made at the first use, in some 20 seconds

    def practised(self, operation, task):
        v = self.alone.table.get((operation, P.half(task))); return v if v is None else (v @ self.codes.T).argmax(-1).numpy() if self.book else self.codes.add(v)

    # --- writing ------------------------------------------------------------------------------------------------------------------------------------------

    def grid_of(self, written):
        """The grid that decoded tokens spell, or None: rows of different length, a missing end, a token that is no colour."""
        c, rows, row = self.common, [], []
        if not written or written[-1] != c.END_PAIR_TOKEN_ID: return None
        for t in written[:-1]:
            if t == c.NEXT_LINE_TOKEN_ID: rows.append(row); row = []
            elif 0 <= t <= 9: row.append(t)
            else: return None
        if row: rows.append(row)
        return rows if rows and rows[0] and all(len(r) == len(rows[0]) for r in rows) and max(len(rows), len(rows[0])) <= 30 else None

    def greedy(self, questions, again=True, slots=40000, rows=256):
        """The grid the run's own decoder writes for every question, in the order given. An answer to a handed-over program first gets 40 tokens more than the asked grid needs in either orientation;
        again: what has not ended by then is asked once more with room for the largest grid, else it is no grid."""
        import evaluate
        for name in ("_left_pad_sequences", "_pad_cached_positions"):                      # they send row after row to the GPU, and every row waits for the other processes on it
            if not hasattr(f := getattr(evaluate, name), "whole"): setattr(evaluate, name, in_one_piece(f))
        if not hasattr(evaluate.split_prompt_cache, "spare"): evaluate.split_prompt_cache = with_spare(evaluate.split_prompt_cache)
        torch, end, out = self.torch, self.common.END_PAIR_TOKEN_ID, [None] * len(questions); given = ["program" in q for q in questions]
        room = [min(FULL, max(tokens(q["grid"]), len(q["grid"][0]) * (len(q["grid"]) + 1)) + 40) if g else FULL for q, g in zip(questions, given)]

        def decode(these):
            size = {i: questions[i]["sep"] + 1 + room[i] for i in these}; batches = []
            for i in sorted(these, key=lambda i: (given[i], size[i])):
                if not batches or len(batches[-1]) >= rows or (len(batches[-1]) + 1) * (size[i] + 128) > slots or given[i] != given[batches[-1][0]]: batches.append([])
                batches[-1].append(i)
            for b in batches:
                for name in ("_written", "_write_codes"): self.writer.__dict__.pop(name, None)
                if given[b[0]]:
                    handed = torch.cat([questions[i]["program"][: questions[i]["pairs"]] for i in b]).cuda()
                    def hand(*ends):
                        if len(ends[-1]() if callable(ends[-1]) else ends[-1]) != len(handed): raise SystemExit("other pairs than programs")        # noqa: B023
                        return handed, {}                                                                                                          # noqa: B023
                    self.writer._written = self.writer._write_codes = hand                 # copies of the code before 24 December only have the second
                asked = [questions[i]["tokens"][: questions[i]["sep"] + 1] for i in b]
                got = evaluate.batched_greedy_generate(self.writer, [t.tolist() for t in asked], [0] * len(b), torch.device("cuda"), max_new_tokens=max(room[i] for i in b),
                                                       cached_positions=[questions[i]["places"][: len(t)] for i, t in zip(b, asked)], temperature=0.0, speculative="auto")
                for i, t, whole in zip(b, asked, got): out[i] = whole[len(t):]
        decode(range(len(questions)))
        if again and (late := [i for i in range(len(questions)) if room[i] < FULL and end not in out[i]]):
            for i in late: room[i] = FULL
            decode(late)
        return [self.grid_of(w) for w in out]
