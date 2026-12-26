"""python -B on_tiny.py <script of lists/> <run> [arguments]: a measuring script of scripts/arc/lists (my copy, unchanged) on the short test run in the test folder"""
import sys, runpy; from pathlib import Path
A = Path(__file__).resolve().parent.parent / "attack"; T = Path("/data/minjun_dev/toy-NEO/many_best_test/short"); sys.path.insert(0, str(A / "lists"))
import trained; trained.WORK, trained.RUNS = T / "work", T / "runs"; print(trained.HERE, trained.SCRIPTS, trained.REPORTS)
s = str(A / "lists" / sys.argv[1]); sys.argv = [s, *sys.argv[2:]]; runpy.run_path(s, run_name="__main__")
