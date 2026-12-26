"""repair.py <gate2.py as it is> <where the repaired one goes>   The repair as exact pairs of old and new text."""
import sys
PAIRS = [
("NOW, TAKEN = torch.zeros(1", "TELL = float(os.environ.get(\"TELL\", 0))      # weight of the cross-entropy that tells \"which\" the colour, only in the tasks whose marked things have one colour that nothing else has\nNOW, TAKEN = torch.zeros(1"),
('"out = dict(table=torch.stack(tables), half=pack(halves),")', '"out = dict(table=torch.stack(tables), one=torch.tensor([one_colour(g) for g in tasks]), half=pack(halves),")'),
('    swap(\'batch(r.sample(D["train"], TASKS)', '    swap("+ .25 * code, v, h,", "+ .25 * code + (TELL * told(b) if TELL else 0), v, h,")\n    swap(\'batch(r.sample(D["train"], TASKS)'),
("likely = (SHARP * asked @ keys.T).softmax(-1)\n", "likely = (SHARP * asked @ keys.T).softmax(-1); s.likely = likely.gather(-1, table[:, None].expand(-1, K, -1))      # in the question's naming, for told()\n"),
("def both(h0, h1, task, B, table):", '''def told(b):
    """how far "which" is from naming the colour of the marked things (cross-entropy, the question's naming), mean over the tasks of the batch where that colour alone is the choice"""
    c = torch.zeros(len(b["asks"]), dtype=torch.long, device=DEV); c[b["task"][b["seq"][b["marks"]]]] = b["x"][b["marks"]].long(); return -(s.likely[:, 0].gather(1, c[:, None])[:, 0].clamp(min=1e-6).log() * b["one"]).sum() / b["one"].sum().clamp(min=1)
def both(h0, h1, task, B, table):'''),
]
t = open(sys.argv[1]).read()
for a, b in PAIRS: assert t.count(a) == 1, (t.count(a), a); t = t.replace(a, b)
open(sys.argv[2], "w").write(t)
