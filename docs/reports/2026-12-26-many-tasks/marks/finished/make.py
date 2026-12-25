"""make.py <folder with marks-<run>[-epochNNN].pkl> ..     numbers.json: what verdict.py counts in the two finished runs at every kept epoch"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); from verdict import *
out = {}
for e in (50, 100, 150, 200, 250, 330):
    for k in FINISHED:
        f = next(p for d in sys.argv[1:] if (p := Path(d) / f"marks-{k}{'' if e == 330 else f'-epoch{e:03d}'}.pkl").exists()); out.setdefault(str(e), {})[k] = numbers(load(f))
(Path(__file__).resolve().parent / "numbers.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
