"""test_stale.py      processor: a second evaluation whose search fails must not leave the submission and the score of the first one standing in final_with_lists"""
import contextlib, io, json, sys, tempfile
from pathlib import Path
B = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; sys.path[:0] = [str(B / "tree/src"), str(B / "marks")]; import evaluate, verdict as V
with tempfile.TemporaryDirectory(dir=B / "tests/out") as d:
    d = Path(d); E = d / "work/run/runs/r/evals"; new = {"a": [dict(attempt_1=[[1]], attempt_2=[[2]])]}
    for n in ("final", "final_with_lists"): (E / n).mkdir(parents=True); (E / n / "submission.json").write_text('{"a": "old"}'); (E / n / "score.json").write_text('{"percentage": 99.0}')
    assert V.submission("run", "final_with_lists", d / "work") is not None
    with contextlib.redirect_stderr(io.StringIO()): evaluate._submission_with_lists(d / "none.pt", d / "c.json", d / "s.json", new, E / "final", "cpu")
    assert V.submission("run", "final_with_lists", d / "work") is None, "the old score still stands"; assert (E / "final/submission.json").read_text() == '{"a": "old"}'
print("all passed: the old files of final_with_lists are gone, those of final are not touched")
