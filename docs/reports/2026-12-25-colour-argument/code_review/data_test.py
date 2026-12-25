"""My own look at the training batches with carrying on: from the raw task files, not from the uncarried batch.
For every sequence find a turn t and one-to-one renamings so that the demonstrations are raw pairs of the task turned by t and renamed by d, and the question a raw pair turned by the SAME t and renamed by q; then d = table o q is asked."""
import collections, sys, random
from setup import *
args, (model, dataset, loader, *_ ) = built(sys.argv[1], d_model=48, n_heads=4, d_ff=64, run=sys.argv[2])
import common, carried_programs
from common import END_PAIR_TOKEN_ID as END, IO_SEPARATOR_TOKEN_ID as SEP, NEXT_LINE_TOKEN_ID as LINE, START_TOKEN_ID as START
loader.batch_sampler.drop_last = True
kept = []
real = carried_programs.carried
def noting(ds, selected, *a):
    kept.append(selected); out = real(ds, selected, *a); kept.append(out); return out
carried_programs.carried = noting
TURNS = [lambda g, r=r, f=f: tuple(map(tuple, turn(g, r, f))) for r in range(4) for f in (0, 1)]
def turn(g, r, f):
    g = [list(x) for x in g]
    if f: g = [x[::-1] for x in g]
    for _ in range(r): g = [list(x) for x in zip(*g[::-1])]
    return g
def grids(ids):
    pairs, two, rows, row = [], [], [], []
    for v in ids:
        if v == START: continue
        if v < 10: row.append(v); continue
        rows.append(tuple(row)); row = []
        if v == LINE: continue
        two.append(tuple(rows)); rows = []
        if v == END: pairs.append(tuple(two)); two = []
    assert not row and not rows and not two, "tokens left over"
    return pairs
def fit(raw, seen, m):
    """extend the one-to-one renaming m by raw -> seen, None if impossible"""
    if len(raw) != len(seen) or len(raw[0]) != len(seen[0]): return None
    m, back = dict(m), {v: k for k, v in m.items()}
    for a, b in zip(raw, seen):
        for x, y in zip(a, b):
            if m.setdefault(x, y) != y or back.setdefault(y, x) != x: return None
    return m
def scaled(g, s): return tuple(tuple(c for c in row for _ in range(s[1])) for row in g for _ in range(s[0]))
def match(raws, seen_pairs, t, m):
    """all assignments are few: match the pairs in turn"""
    if not seen_pairs: yield m; return
    for raw in raws:
        n = fit(raw[t][0], seen_pairs[0][0], m)
        n = n if n is None else fit(raw[t][1], seen_pairs[0][1], n)
        if n is not None: yield from match(raws, seen_pairs[1:], t, n)
count, first_names, tables_of = collections.Counter(), collections.Counter(), collections.defaultdict(set)
cache = {}
for e in map(int, sys.argv[3].split(",")):
    for b in epoch(loader, e, int(sys.argv[4])):
        plan = b["prefix_layout"]["code_once_plan"]; cu = b["cu_seqlens"].tolist(); at = 0
        selected, (after, tab) = kept[-2:]; kept.clear()
        for s, (x, y) in enumerate(zip(cu[:-1], cu[1:])):
            pairs = grids(b["input_ids"][x:y].tolist()); demos, asked = pairs[:-1], pairs[-1]
            n = len(demos); table = plan["argument_table"][at: at + n]; assert (plan["pair_sequence"][at: at + n] == s).all(); at += n
            assert (table == table[0]).all(); table = table[0].tolist(); assert table[10] == 10 and sorted(table) == list(range(11))
            ex = selected[s][0]; key = ex.task_id
            count["sequences"] += 1; count["pairs"] += n
            if key not in cache: cache[key] = [[(T(p["input"]), T(p["output"])) for T in TURNS] for p in dataset.pairs_by_task[key]] if not ex.is_rearc else None
            raws = cache[key]
            if raws is None: count["rearc, not matched"] += 1; continue
            target = raws[ex.pair_index]
            found = []
            for t in range(8):
                q = fit(target[t][0], asked[0], {}); q = q if q is None else fit(target[t][1], asked[1], q)
                if q is None: continue
                for d in match([r for i, r in enumerate(raws) if i != ex.pair_index], demos, t, {}):
                    found.append((t, q, d)); break
            if not found: count["no turn fits both (scaled or changed)"] += 1; continue
            good = any(all(d[c] == table[q[c]] for c in d if c in q) for t, q, d in found)
            count["the same turn, and demo name = table[question name] on every colour both show"] += good
            count["BAD"] += not good
            t, q, d = found[0]
            count["colours compared"] += sum(c in q for c in d); count["of them raw black"] += 0 in d and 0 in q
            hidden = {c for r in asked[1] for c in r} - {c for r in asked[0] for c in r} - {table.index(c) for g in demos for h in g for r in h for c in r}
            count["answer has a colour nobody can know"] += bool(hidden); assert all(table[h] == h for h in hidden)
            assert not any(h in {c for g in demos for k in g for r in k for c in r} for h in hidden)
            count["table names a colour itself"] += sum(table[c] == c for c in range(10)); count["names"] += 10
            count["whole table is the identity"] += table == list(range(11)); first_names[table[q.get(0, 0)]] += 1
            tables_of[key, ex.pair_index].add((e, tuple(table)))
            # the answer must not change the demonstrations: another answer made of the same colours
            tok = selected[s][1].clone(); sep = selected[s][4]; cells = (tok < 10) & (torch.arange(len(tok)) > sep)
            for k, new in enumerate((tok[cells].flip(0), tok[cells].roll(1))):
                other = tok.clone(); other[cells] = new
                seen = []
                carried_programs.renamed, was = (lambda *a: seen.append(was(*a)) or seen[-1]), carried_programs.renamed
                real(dataset, [(selected[s][0], other, *selected[s][2:])], 1 if s < 10 ** 9 else 0, 1); carried_programs.renamed = was
                count["demonstrations the same with a shuffled answer"] += torch.equal(seen[0][0][:sep + 1], after[s][1][:sep + 1]) and seen[0][1] == table; count["shuffled answers"] += 1
many = [len({t for _, t in v}) == len(v) for v in tables_of.values() if len(v) > 1]
print(dict(count)); print("where raw black goes in the demonstrations' view after the table:", dict(first_names)); print("questions seen in several epochs with a new table each time:", sum(many), "of", len(many))
