"""How many functions does a published solution of an ARC training task join? The solutions are read as text; nothing is run.
solution_lengths.py <solvers.py of arc-dsl, or verifiers.py of RE-ARC> <dsl.py beside it>
A function counts every time its name stands in the solution, also where it is handed to another function. A step is one assigned line."""
import ast
import statistics
import sys


def lengths(solutions: str, dsl: str) -> dict:
    """task -> (functions named, steps)"""
    names = {n.name for n in ast.parse(dsl).body if isinstance(n, ast.FunctionDef)}
    return {f.name.split("_", 1)[1]: (sum(isinstance(n, ast.Name) and n.id in names for n in ast.walk(f)), sum(isinstance(n, ast.Assign) for n in f.body))
            for f in ast.parse(solutions).body if isinstance(f, ast.FunctionDef) and f.name.startswith(("solve_", "verify_"))}


if __name__ == "__main__":
    found = lengths(*(open(p).read() for p in sys.argv[1:3])).values()
    for label, values in zip(("functions", "steps"), zip(*found)):
        print(f"{len(values)} tasks, {label}: median {statistics.median(values):g}, at most six in {sum(v <= 6 for v in values)}")
