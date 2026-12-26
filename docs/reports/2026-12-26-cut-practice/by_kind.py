"""by_kind.py <operations-<run>.json>: what measure_operations.py wrote, with the kinds of ours that the cut run practises apart from those it does not and from the three it keeps back"""
import json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
deep = lambda x: tuple(map(deep, x)) if isinstance(x, list) else x  # noqa: E731
L = json.loads((Path(__file__).resolve().parent / "src/cut_list.json").read_text()); found, held = {str(deep(k)) for k in L["found"]}, {str(deep(k)) for k in L["held kinds"]}; j = json.loads(Path(sys.argv[1]).read_text())
for name, v in j.items():
    if isinstance(v, dict) and "its own fixed program" in v: print(f"  {name:40}", {h: x["right"] for h, x in v.items() if isinstance(x, dict) and "right" in x})
of = j["practised kinds"]["by kind"]; mean = lambda ks: (len(ks), round(float(np.mean([of[k][0] for k in ks])), 1) if ks else None)  # noqa: E731
print("  of the 22 kinds, (kinds, % right with the fixed program): practised here", mean([k for k in of if k in found]), "| not practised", mean([k for k in of if k not in found and k not in held]), "| kept back", mean([k for k in of if k in held]))
for k in sorted(of, key=lambda k: (k not in found, k in held, k)): print("   ", "practised    " if k in found else "kept back    " if k in held else "not practised", of[k], k)
