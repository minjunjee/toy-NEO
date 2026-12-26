"""test_order.py      processor: do cells, marks, answers and pasted twins stand in one order (final/arc/check.py for this tree), in the training's batches and in what the search and the marks give to the steps?
  1  list_tasks.batch on drawn tasks: outside the pasted things nothing differs, on them picture = answer, no pasted thing on a mark; the asked pictures read inside `alone` are the cells of the steps, in the same order
  2  Lists.asked / flat / grids: a picture, its marks, its answer and its twin come back as they went in, picture after picture, and stand as in the training's batch of the same tasks (not turned)
  3  a view of the search (list_search.seen) gives, cell for cell, what the training makes of the same turn and exchange of colours, marks too; `unseen` undoes it
  4  Lists.read of a view of a task = the vectors the training's reading gives for the same shown pairs"""
import pickle, random, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "tree/src"))
import numpy as np, torch
sys.path.append(str(H)); import cpu
import list_steps as ls, list_tasks as lt, list_search as S
from common import encode_context
from changed import changed
D = [g for _, g in pickle.load(open(H.parent / "marks/data/data_held.pkl", "rb"))]; D = [g for g in D if len(g) >= 4 and all(x.size <= 200 for x, _, _ in g)]; r = random.Random(0); L = ls.load(sys.argv[1], device="cpu"); pasted = questions = 0
for _ in range(20):
    b = ls.ready(lt.batch(r.sample(D, 6), r, lambda r: r.choice(D)[0][0], paste=True, half=bool(L.half))); p, m = b["put"], b["marks"]; questions += len(b["many"]); pasted += int((L.per(b, p) > 0).sum())
    assert (b["x"][~p] == b["x2"][~p]).all() and (b["y"][~p] == b["y2"][~p]).all() and (b["x2"][p] == b["y2"][p]).all() and not (p & m).any()
    q = b["alone"]; plan = q["prefix_layout"]["code_once_plan"]; rows, seq, pair = plan["demo_rows"], plan["pair_sequence"], plan["pair_in_demo"]; n = torch.bincount(seq); place = torch.arange(len(seq)) - (torch.cumsum(n, 0) - n)[seq]; asked = place >= (n - b["asks"])[seq]
    ids, z = q["input_ids"][rows], q["positions_3d"][rows][:, 2]; first = z == torch.full((len(seq),), 10 ** 6, dtype=z.dtype).index_reduce_(0, pair, z, "amin")[pair]; assert (ids[(ids < 10) & asked[pair] & first] == b["x"]).all(); assert (ids[(ids < 10) & asked[pair] & ~first] == b["y"]).all()
print(f"1  the training's batches: all in one order, {questions} questions, something pasted in {pasted}")
g = D[:12]; b = ls.ready(lt.batch(g, random.Random(1), lambda r: D[20][0][0], train=False, paste=True, half=False, shown=3, ask=1)); a = L.asked([v[3][0] for v in g], [[y.shape for _, y, _ in v[:3]] for v in g])
assert torch.equal(a["x"], b["x"]) and torch.equal(a["seq"], b["seq"]) and torch.equal(a["at"], b["at"]) and torch.equal(a["bare"]["input_ids"][a["bare"]["prefix_layout"]["code_once_plan"]["exec_rows"]], b["bare"]["input_ids"][b["bare"]["prefix_layout"]["code_once_plan"]["exec_rows"]])
assert torch.equal(L.flat(a, [v[3][2] for v in g]).bool(), b["marks"]) and torch.equal(L.flat(a, [v[3][1] for v in g]).long(), b["y"])
for k in (0, 1, 2): assert all((u == v[3][k]).all() for u, v in zip(L.grids(a, L.flat(a, [v[3][k] for v in g])), g))
e = torch.rand(len(g), 2, 32); e = torch.nn.functional.normalize(e, dim=-1); same = [torch.equal(L.steps.step(L.model, a, e, k), L.steps.step(L.model, b, e, k)) for k in (0, 1)]; print("2  Lists.asked = the training's rows for the same tasks: cells, marks, answers; a step of both to the last bit", same); assert all(same)
n = 0
for view in S.views(16):
    for v in g[:6]:
        x, y, m = v[3]; c = torch.arange(14); c[:10] = torch.tensor(view[1]); t = encode_context([], dict(input=ls.as_lists(x)), view[0], c)[0]; s = S.seen(x, view); assert t[t < 10].tolist() == s.ravel().tolist(); assert (np.array(S.unseen(s, view)) == x).all(); one = S.Search(L, {"t": dict(train=[(p, q) for p, q, _ in v[:3]], test=[x])}, view)
        for i, (p, q, w) in enumerate(v[:3]): k = encode_context([], dict(input=ls.as_lists(w)), view[0], None)[0]; assert k[k < 10].bool().tolist() == one.m[0][i].ravel().tolist() and (w == changed(p, q)).all(); n += 1
print("3  views as the training's turns and colours, marks too:", n, "pairs")
off = 0
for view in S.views(4):
    c = torch.arange(14); c[:10] = torch.tensor(view[1]); nothing = dict(input=[[0]]); demos = lambda v, f: [dict(input=ls.as_lists(x), output=ls.as_lists(f(x, y, m))) for x, y, m in v[:3]]  # noqa: E731
    q = dict(alone=ls.packed([encode_context(demos(v, lambda x, y, m: y), nothing, view[0], c) for v in g]), half=ls.packed([encode_context(demos(v, lambda x, y, m: ls.marked_alone(x, m)), nothing, view[0], c) for v in g]), asks=torch.zeros(len(g), dtype=torch.long))
    with torch.no_grad(): t = L.steps.read_pairs(L.model, q, guess=False)[0]
    s = L.vectors([[(S.seen(x, view), S.seen(y, view)) for x, y, _ in v[:3]] for v in g]); off = max(off, float((t - s).abs().max()))
print(f"4  the reading of a view and that of the training: at most {off:.1e} apart (the rule's marks and the ground's colour are found on the turned pair there, on the plain one here)"); print("all passed")
