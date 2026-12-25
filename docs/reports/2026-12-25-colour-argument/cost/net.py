"""A trained run: answers written token by token with the pairs shown, answers checked with the true tokens, programs read. RUN in the environment; the run's own source, loader and decoder."""
import copy, os, sys, time
from common_counts import *
import torch
sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc"); import mdl_model
RUN, CKPT = os.environ["RUN"], os.environ.get("CKPT", "tiny.pt")
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GIB", 5)) / (torch.cuda.get_device_properties(0).total_memory / 2**30))
SRC = WORK / ("neo_on_arc_base_s42" if RUN == "neo_once_rearc" else RUN) / "src"
RUNS = Path("/data/minjun_dev/toy-NEO/runs_mdlarc") / ("neo-once-rearc-rearc-d384-e330" if RUN == "neo_once_rearc" else f"{RUN.replace('_', '-')}-d384-e330") / "pretrain"
common, model, saved = mdl_model.load(SRC, RUNS / CKPT)
import evaluate
MOST = model.config.max_seq_len


def encode(pairs, x, y, colours=None, asked_in=None):
    """tokens, place of the separator, positions. The pairs in the recolouring `colours`, the question in `asked_in` (both a list of ten), pairs left out from the end until it fits."""
    full = lambda p: torch.tensor([*p, *range(10, common.VOCAB_SIZE)]) if p is not None else None  # noqa: E731
    while True:
        t, sep = common.encode_context(pairs, dict(input=x, output=y), 0, None)
        if len(t) <= MOST or len(pairs) == 1: break
        pairs = pairs[:-1]
    if colours is not None:
        begin = sep - sum(len(r) + 1 for r in x) + 1                      # where the question's input begins
        t = torch.cat([full(colours)[t[:begin]], full(asked_in if asked_in is not None else colours)[t[begin:]]])
    return dict(tokens=t, sep=sep, places=common.compute_positions_3d(t[None])[0], pairs=len(pairs))


def right(questions, most=24000):
    """Is every token of the true answer the most likely one after the true tokens before it?"""
    out = [None] * len(questions)
    for i, q in enumerate(questions): q["i"] = i
    for b in mdl_model.batches(questions, most):
        if not b: continue
        said = mdl_model.forward(model, b)["logits"].argmax(-1); at = 0
        for q in b:
            n = len(q["tokens"]); out[q["i"]] = bool((said[at + q["sep"]:at + n - 1].cpu() == q["tokens"][q["sep"] + 1:]).all()); at += n
    return out


def read(pairs, colours=None, most=24000):
    """(n, codes): the program of every pair, each read alone; colours: a recolouring for each"""
    qs = []
    for i, p in enumerate(pairs): qs.append(encode([p], [[0]], [[1]], None if colours is None else colours[i]) | dict(i=i))
    out = np.zeros((len(pairs), model.program.steps), int)
    for b in mdl_model.batches(qs, most):
        if b: out[[q["i"] for q in b]] = mdl_model.forward(model, b)["code_chosen"].cpu().numpy()
    return out


def spelled(w):
    if not w or w[-1] != common.END_PAIR_TOKEN_ID: return None
    rows = [[]]
    for t in w[:-1]:
        if t == common.NEXT_LINE_TOKEN_ID: rows.append([])
        elif 0 <= t <= 9: rows[-1].append(int(t))
        else: return None
    return rows if rows[0] and len({len(r) for r in rows}) == 1 else None


def write(questions, slots=30000, rows=64):
    """The grid really written for each question, None if none; nothing of the true answer is handed over."""
    writer = copy.deepcopy(model).to(torch.bfloat16).eval(); out, room = [None] * len(questions), [min(930, q["room"]) for q in questions]
    bs = []
    for i in sorted(range(len(questions)), key=lambda i: questions[i]["sep"] + room[i]):
        s = questions[i]["sep"] + room[i] + 64
        if not bs or len(bs[-1]) >= rows or (len(bs[-1]) + 1) * s > slots: bs.append([])
        bs[-1].append(i)
    while bs:
        b = bs.pop()
        try:
            got = evaluate.batched_greedy_generate(writer, [questions[i]["tokens"][:questions[i]["sep"] + 1].tolist() for i in b], [0] * len(b), torch.device("cuda"),
                                                   max_new_tokens=max(room[i] for i in b), cached_positions=[questions[i]["places"][:questions[i]["sep"] + 1] for i in b], temperature=0.0, speculative="auto")
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); assert len(b) > 1; bs += [b[len(b) // 2:], b[:len(b) // 2]]; print("no room, half a batch", flush=True); continue
        for i, w in zip(b, got): out[i] = spelled([int(v) for v in w[questions[i]["sep"] + 1:]])
    return out
