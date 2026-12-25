"""colour.py of the repository as it is, its result written into this folder"""
import sys; from pathlib import Path; R = "/home/minjun_dev/toy-NEO/scripts/arc/colour_codes"; sys.path.insert(0, R)
import mine; mine.OUT = Path(__file__).resolve().parent / "out"
exec(compile(open(f"{R}/colour.py").read(), "colour.py", "exec"))
