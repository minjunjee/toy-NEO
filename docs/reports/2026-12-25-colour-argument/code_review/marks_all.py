#!/usr/bin/env python3
"""The marks of a colour beside every code, on a trained network of the base setting; also today's values, on a network without the switch.

    <switches of the run> <venv>/bin/python -B marks.py <src of the run> <checkpoint> <out.json> [tasks]

ARC's 400 training tasks: the demonstrations are the task's own pairs, the questions grids of the same rules that no base run was trained on (lists.json). An answer counts as right when every one of its tokens is
the likeliest after the right ones before it, which is when greedy decoding writes it. No evaluation task is read.
 A. the whole pair recoloured (a random exchange of all ten names): how many of the six codes stay, and whether the colours named follow the exchange
 B. the rules that paint in ONE colour that no input shows. The painted colour c becomes c2, which neither the demonstrations nor the question show:
    codes that stay when the demonstrations are painted in c2;  pairs that name c at all;
    by hand: of the questions right before, those answered in c2 - everything else as it was - when only the named colour c is changed into c2; the same question judged with a third colour;
    codes from the demonstrations in c, colours from those in c2;  and the program written from the demonstrations in c2, the most there is to get
 C. how many tasks have the same codes as a task of another rule, over codes 1-4, 1-5 and 1-6 (the commonest program of the task's pairs)
"""
import collections, itertools, json, random, sys
from pathlib import Path
sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc")
import mdl_model
import mdl_primitives as P
import torch
import torch.nn.functional as F
src, checkpoint, out, many = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 400
torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(0.055)
common, model, _ = mdl_model.load(src, checkpoint)
program, ARGUMENT, STEPS = model.program, getattr(common, "ARGUMENT", "off") != "off", model.program.steps
lists = json.loads(Path("/data/minjun_dev/toy-NEO/runs_mdlarc/lists/lists.json").read_text())
own, unseen = lists["own"], lists["unseen"]
size = lambda p: sum(len(p[k]) * (len(p[k][0]) + 1) for k in ("input", "output"))  # noqa: E731
tasks = [t for t in sorted(own) if t in unseen and sum(map(size, own[t])) <= 3600][:many]
of = lambda g: {c for row in g for c in row}  # noqa: E731
paint = lambda g, table: [[table[c] for c in row] for row in g]  # noqa: E731
write = model._write_codes


def written(pairs):
    """The codes and the named colours (10 for none) of single pairs, each alone; (pairs, steps) each."""
    items = [dict(mdl_model.sequence(common, [p], dict(input=[[0]], output=[[0]]), 10 ** 6), at=i) for i, p in enumerate(pairs)]
    codes = torch.zeros(len(pairs), STEPS, dtype=torch.long); names = torch.full((len(pairs), STEPS), 10)
    for batch in mdl_model.batches(items, 20000):
        got, at = mdl_model.forward(model, batch), torch.tensor([q["at"] for q in batch])
        codes[at] = got["code_chosen"].cpu()
        if ARGUMENT: names[at] = got["code_colour"].cpu()
    return codes, names


def reads(codes, names):
    with torch.no_grad():
        step = F.normalize(program.codes.float(), dim=-1)[codes.cuda()] @ program.write
        if ARGUMENT:
            colours = F.rms_norm(model.token_embedding.weight[:10].float(), (program.width,)); step = step + torch.cat((colours, torch.zeros_like(colours[:1])))[names.cuda()]
        return F.rms_norm(torch.cat((program.blank.expand(len(codes), 1, -1), step), dim=1), (program.width,))


def right(questions):
    """questions: (pairs, asked, codes, names) with a program for every pair, or codes None for the pairs' own. -> right or not"""
    items = [dict(mdl_model.sequence(common, pairs, asked, 10 ** 6), at=i) for i, (pairs, asked, *_) in enumerate(questions)]
    answers = [False] * len(questions)
    for batch in mdl_model.batches(items, 20000):
        given = [questions[q["at"]][2:] for q in batch]
        if given[0][0] is not None:
            handed = reads(torch.cat([c for c, _ in given]), torch.cat([n for _, n in given])); model._write_codes = lambda *a: (handed, {"code_raw": None})
        said, at = mdl_model.forward(model, batch)["logits"].argmax(-1).cpu(), 0
        model._write_codes = write
        for q in batch:
            n = len(q["tokens"]); answers[q["at"]] = bool((said[at + q["sep"]: at + n - 1] == q["tokens"][q["sep"] + 1:]).all()); at += n
    return answers


def over_tasks(values):
    """{(task, ...): number} -> the mean in percent and its 95% interval when the tasks are drawn again"""
    got = P.share_right(values)
    return {"%": got["right %"], "95% over tasks": got["95% over tasks"], "n": got["questions"], "tasks": got["tasks"]}


def by_hand_as_the_network():
    """How far the vectors put together here are from those the network hands over itself, on some pairs."""
    kept, pairs = [], [p for t in tasks[:12] for p in own[t][:2]]
    for p in pairs:
        model._write_codes = lambda *a: (lambda got: (kept.append(got) or got))(write(*a))
        mdl_model.forward(model, [mdl_model.sequence(common, [p], dict(input=[[0]], output=[[0]]), 10 ** 6)])
        model._write_codes = write
    return max(float((got[0] - reads(got[1]["code_chosen"].cpu(), got[1]["code_colour"].cpu() if ARGUMENT else None)).abs().max()) for got in kept)


result = dict(checkpoint=str(checkpoint), format=common.GROUP_SEQUENCE_FORMAT, tasks=len(tasks), by_hand_apart=by_hand_as_the_network())
assert result["by_hand_apart"] < 1e-3
# A
rng = random.Random(1); keys, plain, other, tables = [], [], [], []
for t in tasks:
    for i, p in enumerate(own[t][:4]):
        table = rng.sample(range(10), 10); keys.append((t, i)); plain.append(p); other.append({k: paint(p[k], table) for k in ("input", "output")}); tables.append(table + [10])
codes, names = written(plain); codes2, names2 = written(other); tables = torch.tensor(tables)
result["A codes that stay under a recolouring"] = over_tasks({k: v for k, v in zip(keys, (codes == codes2).float().mean(1).tolist())})
result["A by place"] = [round(v, 3) for v in (codes == codes2).float().mean(0).tolist()]
result["A whole programs that stay"] = over_tasks({k: v for k, v in zip(keys, (codes == codes2).all(1).float().tolist())})
if ARGUMENT:
    want = tables.gather(1, names); some = (names < 10) | (names2 < 10)
    result["A named colours that follow"] = over_tasks({(*k, s): float(want[i, s] == names2[i, s]) for i, k in enumerate(keys) for s in range(STEPS) if some[i, s]})
    result["A places that name none, by place"] = [round(v, 3) for v in (names == 10).float().mean(0).tolist()]
    result["A named colours that the pair shows"] = over_tasks({(*k, s): float(int(names[i, s]) in of(plain[i]["input"]) | of(plain[i]["output"])) for i, k in enumerate(keys) for s in range(STEPS) if names[i, s] < 10})
# B
rng, chosen = random.Random(2), []
for t in tasks:
    pairs = own[t]
    new = [of(p["output"]) - of(p["input"]) for p in pairs]
    if any(len(n) != 1 for n in new) or len(set.union(*new)) != 1: continue
    c = min(new[0]); shows = lambda ps: set().union(*(of(p["input"]) | of(p["output"]) for p in ps))
    asked = [q for q in unseen[t] if of(q["output"]) - of(q["input"]) == {c}]
    two = list(itertools.permutations(sorted(set(range(10)) - shows(pairs)), 2)); rng.shuffle(two)
    if not two or not asked: continue
    c2, c3 = max(two, key=lambda k: sum(not set(k) & shows([q]) for q in asked))              # the two colours that fewest questions show; the questions that show one of them are left out
    asked = [q for q in asked if not {c2, c3} & shows([q])]
    if not asked: continue
    table = [c2 if k == c else k for k in range(10)]
    chosen.append((t, c, c2, c3, pairs, asked, [{k: paint(p[k], table) for k in ("input", "output")} for p in pairs], [{k: paint(p[k], table) for k in ("input", "output")} for p in asked]))
flat, flat2 = [p for x in chosen for p in x[4]], [p for x in chosen for p in x[6]]
codes_b, names_b = written(flat); codes_c, names_c = written(flat2); at, stays, says, sets = 0, {}, {}, collections.defaultdict(list)
for t, c, c2, c3, pairs, asked, pairs2, asked2 in chosen:
    r = slice(at, at + len(pairs)); at += len(pairs)
    for i in range(r.start, r.stop):
        stays[t, i] = float((codes_b[i] == codes_c[i]).float().mean()); says[t, i] = float((names_b[i] == c).any())
    turned, third = (torch.where(names_b[r] == c, k, names_b[r]) for k in (c2, c3))
    for j, (q, q2) in enumerate(zip(asked, asked2)):
        sets["key"].append((t, j)); sets["before"].append((pairs, q, None, None)); sets["its own program in the new colour"].append((pairs2, q2, None, None))
        if ARGUMENT:
            sets["only the named colour changed"].append((pairs, q2, codes_b[r], turned)); sets["a third colour named"].append((pairs, q2, codes_b[r], third))
            sets["codes of the old, colours of the new"].append((pairs, q2, codes_b[r], names_c[r])); sets["nothing changed, handed over by hand"].append((pairs, q, codes_b[r], names_b[r]))
keys = sets.pop("key"); before = right(sets.pop("before"))
result["B rules that paint in one colour of their own"] = len(chosen)
result["B codes that stay when the painted colour changes"] = over_tasks(stays)
result["B right before"] = over_tasks(dict(zip(keys, map(float, before))))
if ARGUMENT: result["B pairs that name the painted colour"] = over_tasks(says)
for name, questions in sets.items():
    got = right(questions); result[f"B {name}, of those right before"] = over_tasks({k: float(g) for k, g, b in zip(keys, got, before) if b})
# C
groups = collections.defaultdict(collections.Counter)
for k, row in zip([(t, i) for t in tasks for i in range(len(own[t][:4]))], codes.tolist()): groups[k[0]][tuple(row)] += 1
commonest = {t: c.most_common(1)[0][0] for t, c in groups.items()}
for n in (4, 5, 6):
    same = collections.Counter(p[:n] for p in commonest.values()); result[f"C tasks with codes 1-{n} of another task"] = sum(v for v in same.values() if v > 1)
out.write_text(json.dumps(result, indent=1)); print(json.dumps(result, indent=1)); print(f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")
# added by the review: how often two pairs of DIFFERENT tasks have the same code at the same place, the value a code that says nothing about the rule would also reach
def by_chance(c, who):
    n = len(c); who = torch.tensor([hash(w) for w in who]); other = who[:, None] != who[None]
    return round(100 * float(torch.stack([((c[:, s, None] == c[None, :, s]) & other).float().sum() / other.sum() for s in range(c.shape[1])]).mean()), 1)
print("REVIEW same code by chance, all pairs:", by_chance(codes, [k[0] for k in [(t, i) for t in tasks for i in range(len(own[t][:4]))]]), "| pairs of B:", by_chance(codes_b, [x[0] for x in chosen for _ in x[4]]), "| stay in B:", result["B codes that stay when the painted colour changes"], "| right before:", result["B right before"]["%"])
one_colour = {x[0] for x in chosen}
print("REVIEW codes that stay under a full recolouring, the tasks of B alone:", over_tasks({k: v for k, v in zip([(t, i) for t in tasks for i in range(len(own[t][:4]))], (codes == codes2).float().mean(1).tolist()) if k[0] in one_colour}))
# and: codes replaced by their numbers say little when many codes are near copies; the cosine between the two codes instead of "the same number", beside that of different tasks
cos = lambda x, y: (F.normalize(program.codes.float(), dim=-1).cpu()[x] * F.normalize(program.codes.float(), dim=-1).cpu()[y]).sum(-1)  # noqa: E731
roll = torch.randperm(len(codes_b), generator=torch.Generator().manual_seed(0))
print("REVIEW cosine of the two codes, B:", round(float(cos(codes_b, codes_c).mean()), 3), "| codes of two unrelated pairs:", round(float(cos(codes_b, codes_b[roll]).mean()), 3))
if ARGUMENT:
    key_of = keys = [(t, j) for t, c, c2, c3, pairs, asked, *_ in chosen for j in range(len(asked))]
    q = []; at = 0
    for t, c, c2, c3, pairs, asked, pairs2, asked2 in chosen:
        r = slice(at, at + len(pairs)); at += len(pairs)
        s = (at * 7) % (len(codes_b) - 8)                                # the codes of other tasks, the colours its own
        q += [(pairs, x, codes_b[[(s + i) % len(codes_b) for i in range(len(pairs))]], names_b[r]) for x in asked]
    got = right(q); print("REVIEW another task's codes with its own colours, of those right before:", over_tasks({k: float(g) for k, g, b in zip(keys, got, before) if b}))
same_or_copy = (cos(codes_b, codes_c) >= 0.9).float().mean(1).tolist(); names_of = [(x[0], i) for x in chosen for i in range(len(x[4]))]
print("REVIEW codes that stay or become a near copy (cosine 0.9 or more), B:", over_tasks(dict(zip(names_of, same_or_copy))), "| by chance", round(100 * float((cos(codes_b, codes_b[roll]) >= 0.9).float().mean()), 1), "| pair programs wholly so:", round(100 * sum(v == 1 for v in same_or_copy) / len(same_or_copy), 1))
for limit in (0.7, 0.8, 0.9, 0.95, 0.99):
    kept, chance = ((cos(a, b) >= limit).float().mean(1).tolist() for a, b in ((codes_b, codes_c), (codes_b, codes_b[roll])))
    print("REVIEW limit", limit, "stay", over_tasks(dict(zip(names_of, kept))), "chance", round(100 * sum(chance) / len(chance), 1))
s = F.normalize(program.codes.float(), dim=-1).cpu(); s = s @ s.t() >= 0.9; left = torch.ones(len(s), dtype=torch.bool); who = torch.zeros(len(s), dtype=torch.long); n = 0
while left.any():
    k = int((s & left[None]).sum(1).where(left, torch.tensor(-1)).argmax()); g = s[k] & left; who[g] = n; left &= ~g; n += 1
groups_ = collections.defaultdict(collections.Counter)
for k, row in zip([(t, i) for t in tasks for i in range(len(own[t][:4]))], who[codes].tolist()): groups_[k[0]][tuple(row)] += 1
common_ = {t: c.most_common(1)[0][0] for t, c in groups_.items()}
print("REVIEW near copies as one code:", n, "groups; tasks with codes 1-6 of another task", sum(v for v in collections.Counter(common_.values()).values() if v > 1), "| of B alone, 1-6:", sum(v for v in collections.Counter(p for t, p in common_.items() if t in {x[0] for x in chosen}).values() if v > 1), "of", len(chosen))
