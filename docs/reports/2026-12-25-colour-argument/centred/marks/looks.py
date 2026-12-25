"""looks.py [<run> ...]    every look (look.py) at a run in one table, with the limits. They were written down before the long run, after looks at the short trials of 25 December 2026."""
import json, re, sys
from pathlib import Path
#        key in the file, what it is, look into it if this is true of the value, in words
ROWS = [("named, unseen", "names the colour that is new in the answer", lambda v: v < 90, "under 90"),
        ("named, unseen: by chance", "the same with another task's program: chance", None, ""),
        ("named, seen", "names the rule's colour where the pair's input shows it", None, ""),
        ("both", "two new colours: names both", None, ""),
        ("noise", "rules without a colour: names one all the same", lambda v: v > 15, "above 15"),
        ("one colouring", "one new colour, right: everything in one recolouring", None, ""),
        ("other colouring", "the same, demonstrations read in another recolouring", lambda v: v < 35, "under 35"),
        ("other colouring, places silent", "the same with every place silent", None, ""),
        ("leans", "ordinary colouring, every place silent, of those right before", lambda v: v > 60, "above 60: the colour is back in the codes"),
        ("stay", "codes that stay when only the painted colour changes", None, "under 85 at epoch 200"),
        ("codes", "codes that can be told apart", lambda v: v < 300, "under 300")]


def table(run, out):
    found = {}
    for p in Path(out).glob(f"look-{run}*.json"):
        if re.fullmatch(rf"look-{re.escape(run)}(-epoch\d+|-rolling)?", p.stem): d = json.loads(p.read_text()); found[d["epoch"]] = d
    if not found: return print(f"no look at {run} yet")
    number = lambda v: v.get("%") if isinstance(v, dict) else v  # noqa: E731
    print(f"\n| {run} | " + " | ".join(f"epoch {e}" for e in sorted(found)) + " | look into it if |\n|" + "---|" * (len(found) + 2))
    for key, what, wrong, words in ROWS:
        cells = []
        for e in sorted(found):
            v = number(found[e].get(key)); cells.append("-" if v is None else f"{v}" + (" <<" if wrong and "named, unseen" in found[e] and wrong(v) else ""))
        print(f"| {what} | " + " | ".join(cells) + f" | {words} |")


if __name__ == "__main__":
    O = Path(__file__).resolve().parent / "out"
    for r in sys.argv[1:] or sorted({re.sub(r"-(epoch\d+|rolling)$", "", p.stem[5:]) for p in O.glob("look-*.json")}): table(r, O)
