"""turned.py   The repair of the log's word, carried out on the loader: is the noted word then the one judge() reads from the tokens?"""
import re, pickle
t = open("look.py").read(); OLD1 = '    swap("batch(picked(r), r, True, True, ask=ASK)", "batch(picked(r) + practised(r), r, True, True, ask=ASK)")\n'
NEW1 = OLD1 + '    swap("way = r.randrange(8) if train else 0;", "way = r.randrange(8) if train else 0; own[j] and turned(g, way);")\n'
OLD2 = 'SAID = []      # for the log: what the practised tasks read\n'
NEW2 = '''def turned(g, way):
    """for the log: "top" of a picture that is turned is another word as the question shows it"""
    from common import apply_dihedral_transform as turn
    at = {"*|top": (0, 1), "*|bottom": (2, 1), "*|leftmost": (1, 0), "*|rightmost": (1, 2)}; w = WORDS[g.word]
    if w in at: a = np.zeros((3, 3), int); a[at[w]] = 1; p = tuple(np.argwhere(np.array(turn(a.tolist(), way)))[0].tolist()); g.word = WORDS.index(next(k for k, v in at.items() if v == p))
''' + OLD2
if __name__ == "__main__":
    import sys, collections
    src3 = open("../gate3/gate3.py").read(); assert src3.count(OLD1) == src3.count(OLD2) == 1
    t = t.replace("t_ = open(f_).read();", "t_ = open(f_).read().replace(OLD1, NEW1).replace(OLD2, NEW2);"); sys.argv = ["look.py", "gate3", "1101", "980", "40", "8", "out/turned.pkl"]; __file__ = __import__("os").path.abspath("look.py"); exec(compile(t, "look.py", "exec"))
