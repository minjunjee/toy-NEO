"""For the reader: the hand-written name of an act, with its colours in place of 1 and 2"""
import json
from pathlib import Path
OUT = Path(__file__).resolve().parent / "out"; _n = json.loads((OUT / "names.json").read_text()); _f = json.loads((OUT / "families.json").read_text())["families"]; _t = {json.dumps(f["table"]): _n[str(i)] for i, f in enumerate(_f)}; NAMES = [_t[json.dumps(f["table"])] for f in json.loads((OUT / "acts.json").read_text())["families"]]
def act(a):
    if a[0] == "alone": return f"program {a[1]}"
    n = NAMES[a[0]][0]
    for i, c in enumerate(a[1]): n = n.replace(f"={i + 1}", f"=<{c}>").replace(f" {i + 1})", f" <{c}>)").replace(f"({i + 1},", f"(<{c}>,").replace(f" {i + 1},", f" <{c}>,") if n[2:10] == "exchange" or f"={i + 1}" in n or n.endswith(f" {i + 1})") else n
    return n.replace("'", "").replace("cells|*|", "").replace("(", "").replace(")", "").replace(",", "")
