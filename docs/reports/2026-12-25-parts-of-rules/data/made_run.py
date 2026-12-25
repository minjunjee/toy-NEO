"""The made tasks of given/stream: can each be run as front writes a grid -> back? For every task all ten pairs.
  exact/with_input: back sees the input and the drawing; alone: the drawing in the place of the input."""
import collections, json, sys
from multiprocessing import Pool
import joined_tasks as j
from cuts_read import D, write, read, FORMS, is_bare


def job(a):
    note, pairs = a; L = j.MAKER.language; by = {(c["task"], c["value"]): c for c in j.MAKER.cuts}
    if note["back"][0] == "drawn": return None
    b, c = by[tuple(note["front"])], by[tuple(note["back"])]; k = note["kind"]
    front, back = L.part(b["task"], b["value"]), L.part(c["task"], "RETURN", (c["value"],))
    vals = [j.run(front, x, seconds=2) for x, _ in pairs]
    row = dict(role=note["role"], kind=k, front=note["parts"][0], back=note["parts"][1], fclass=note["classes"][0], bclass=note["classes"][1], names=[note["front"], note["back"]],
               names_input=any("I" in j.names_in(l) for _, l in L.needed(c["task"], "RETURN", (c["value"],))), inputs_front=note["inputs of"] == b["task"],
               again=all(j.run(back, x, v, seconds=2) == y for (x, y), v in zip(pairs, vals)))
    if k in ("number", "colour"): return row
    for tag, own in (("own", True), ("plain", False), ("black", False)):
        e = [-1 if own else 0 if tag == "black" else collections.Counter(q for r in x for q in r).most_common(1)[0][0] for x, _ in pairs]
        Ws = [write(k, x, v, q) for (x, _), v, q in zip(pairs, vals, e)]; good = [w is not None for w in Ws]
        row[f"written {tag}"] = all(good); row[f"with_input {tag}"] = row[f"alone {tag}"] = False
        if not all(good): continue
        for form in (FORMS + ["colour"] if k == "objects" else [None]):
            d = [read(k, w, q, form, L, is_bare(k, v)) for w, q, v in zip(Ws, e, vals)]
            row[f"with_input {tag}"] |= all(v is not None and j.run(back, x, v, seconds=2) == y for v, (x, y) in zip(d, pairs))
            if not own: row[f"alone {tag}"] |= all(v is not None and j.run(back, w, v, seconds=2) == y for v, w, (x, y) in zip(d, Ws, pairs))
    return row


if __name__ == "__main__":
    fam = j.families_of(sorted((D / "given/stream").glob("*[0-9].npz"))); jobs = [(n, p) for notes, tasks in fam for n, p in zip(notes, tasks)]
    with Pool(int(sys.argv[1]), j.start, (D / "given", j.RE_ARC, None)) as p: rows = [r for r in p.imap(job, jobs, chunksize=8) if r]
    json.dump(rows, open(D / "made_run.json", "w")); print(len(fam), len(jobs), len(rows))
