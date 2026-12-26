"""judge_run.py [cut-*.json ...]: every count of count.py for each result, the mean over the exams and in brackets the seven exams."""
import glob, json, sys; sys.dont_write_bytecode = True
from pathlib import Path
from count import LISTS, OPERATIONS, PACK, counts, mean
for f in sys.argv[1:] or sorted(glob.glob(str(PACK / "results/cut-*.json"))):
    j = json.loads(Path(f).read_text()); print(f"{Path(f).stem[4:]}: {len(LISTS)} tasks, {len(OPERATIONS)} operations, mean of {len(j['exams'])} exams")
    for k, v in counts(j).items(): print(f"   {k:46} {mean(v):5}   {v}")
