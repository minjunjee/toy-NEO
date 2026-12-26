"""Where everything stands. Code: this folder. What one step hands to the next: WORK (searches.tar.xz unpacked there spares the long searches). What the run needs: MADE, to be compared with the package, never written into it."""
import os, sys; sys.dont_write_bytecode = True
from pathlib import Path
MAKING = Path(__file__).resolve().parent; PACK = MAKING.parent; REPO = PACK.parents[2]; DATA = Path("/data/minjun_dev/toy-NEO")
WORK = Path(os.environ.get("WORK", DATA / "arc/cutbank/making")); MADE = WORK / "made"; MADE.mkdir(parents=True, exist_ok=True)
SRC = DATA / "arc/external/mdl_work/neo_on_arc_rearc_bank_all6_s42/src"          # the finished run: its operations, its practice file and its 14,044 grids
TWINS = REPO / "docs/reports/neo-on-arc/shared-pieces-list.json"; UNSEEN = REPO / "scripts/arc/lists/cache/grids-repro_rearc-708259817-5e1ca03e.json"          # UNSEEN: made by scripts/arc/lists/trained.py at its first use
sys.path[:0] = [str(MAKING), str(SRC)]; os.chdir(WORK)
