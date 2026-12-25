"""Part 4 on a run: programs of one pair a task in 64 recolourings and 8 turns; and questions whose demonstrations stand in another recolouring than the question. -> recolour-<run>-<checkpoint>.npz, .json"""
from net import *
t0 = time.time(); L = json.loads(LISTS.read_text()); T = sorted(L["own"]); Q = json.loads((HERE / "recolour_questions.json").read_text()); name = f"{RUN}-{CKPT.replace('tiny', '').replace('.pt', '').strip('.') or 'end'}"
put = lambda g, p: [[p[c] for c in row] for row in g]  # noqa: E731
if model.program is not None and model.program.entries:
    pairs, perms, turns = [], [], []
    for t in T:
        rng = random.Random(f"64 {t}"); p = L["own"][t][0]; ps = [list(range(10))] * 2 + [rng.sample(range(10), 10) for _ in range(64)]
        pairs += [p] * 66; perms += ps; turns += [dict(input=turned(p["input"], k), output=turned(p["output"], k)) for k in range(8)]
    codes = read(pairs + turns, perms + [list(range(10))] * len(turns)); n = 66 * len(T)
    np.savez(HERE / f"recolour-{name}.npz", colours=codes[:n].reshape(len(T), 66, -1), turns=codes[n:].reshape(len(T), 8, -1), perms=np.array(perms).reshape(len(T), 66, 10))
    print(name, "read", len(codes), "pairs, the same pair twice gives the same program in %", 100 * (codes[:n].reshape(len(T), 66, -1)[:, 0] == codes[:n].reshape(len(T), 66, -1)[:, 1]).all(1).mean(), round(time.time() - t0), "s", flush=True)
rows, qs = [], []
for i, q in enumerate(Q):
    shown = L["own"][q["task"]][:-1] if q["kind"] == "own" else L["own"][q["task"]]; x, y = q["input"], q["output"]
    for how, a, b in (("own colours", list(range(10)), None), ("p1", q["p1"], None), ("p2", q["p2"], None), ("read in p1, asked in p2", q["p1"], q["p2"])):
        rows.append((i, how)); qs.append(encode(shown, x, y, a, b))
    if q["old"]:
        back = {v: k for k, v in enumerate(q["p2"])}; rows.append((i, "read in p1, asked in p2: the answer in the colours of p1")); qs.append(encode(shown, x, put(q["old"], back), q["p1"], q["p2"]))
ok = right(qs); (HERE / f"recolour-{name}.json").write_text(json.dumps([[*r, v] for r, v in zip(rows, ok)]))
by = collections.defaultdict(list)
for (i, how), v in zip(rows, ok): by[Q[i]["kind"], how].append(v)
print(name, {f"{k}, {h}": f"{100 * np.mean(v):.1f} of {len(v)}" for (k, h), v in by.items()}, "| seconds", round(time.time() - t0), "GiB", round(torch.cuda.max_memory_reserved() / 2**30, 1), flush=True)
