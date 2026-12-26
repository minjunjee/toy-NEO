"""make_data.py       CPU, a second: data/twins.pkl, the pasted twins of the two exams, drawn as gate.py and trial.py draw them (one twin of a marked thing where it finds room, nothing else), so that the looks ask the gate's own questions"""
import sys, pickle, random
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "tree/src")); from paste import edited
TRAIN = 8618                                                                     # how many training tasks the trial had to draw a foreign thing from; none is pasted here, but the draw moves the random numbers
def twins(tasks):
    r, out = random.Random(5), []
    for _, g in tasks: x, y, m = g[3]; r.choice(range(TRAIN)); out.append(edited(x, y, m, x, r, 1.0, 0.0))
    return out
if __name__ == "__main__":
    t = dict(held=twins(pickle.load(open(H / "data/gate_held.pkl", "rb"))["tasks"]), usual=twins(pickle.load(open(H / "data/data_held.pkl", "rb")))); pickle.dump(t, open(H / "data/twins.pkl", "wb")); print({k: (len(v), sum(bool(u.any()) for _, _, u in v)) for k, v in t.items()})
