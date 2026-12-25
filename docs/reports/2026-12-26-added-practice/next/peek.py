import pickle, json, collections, re
C = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/added_practice/cause/"
Q = pickle.load(open(C + "lists.pkl", "rb")); U = [q for q in Q if q["key"][0] == "unseen"]; print(U[0]["key"], U[1]["key"], len(U[0]["pairs"]), collections.Counter(len(q["pairs"]) for q in U), U[0]["view"], U[0]["colours"] is None)
c = collections.Counter(); s = collections.Counter(); k = 0
for line in open("/data/minjun_dev/toy-NEO/arc/barc/data_100k.jsonl"):
    try: r = json.loads(line)
    except json.JSONDecodeError: continue
    m = re.search(r"# concepts?:\s*\n((?:#.*\n)+?)\s*(?:# description|\n)", r["source"], re.I); words = [w.strip() for w in m.group(1).replace("#", " ").replace("\n", " ").split(",")] if m else []; c.update(set(words)); k += 1
    s.update([x for x in r["seeds"] if x.endswith(".py")][:1])
    if k in (1, 500, 5000): print(r["source"][:700], r["seeds"][:5], "\n----")
print(k, "rows", len(c), "concept words", c.most_common(40)); print(len(s), "first seeds", s.most_common(5))
