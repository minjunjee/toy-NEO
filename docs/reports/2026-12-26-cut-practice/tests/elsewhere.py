"""Started by elsewhere.sh: a measuring script, unchanged, on a run whose files stand in MDL_WORK and MDL_RUNS."""
import os, runpy, sys, trained; from pathlib import Path
trained.WORK, trained.RUNS = Path(os.environ["MDL_WORK"]), Path(os.environ["MDL_RUNS"]); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")
