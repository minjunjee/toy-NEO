"""test_verdict.py      processor, seconds: the limits of marks/verdict.py on made-up numbers, just inside and just outside of each limit, and the whole print on a made-up run (logs, looks, two submissions) in a temporary folder."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H / "marks")); sys.dont_write_bytecode = True
import verdict as V

k = lambda over, none, twin: {"over the rule's marks": over, "nothing marked": none, "twin itself left alone": twin}  # noqa: E731
for what, ratio, want in ((k(45, 15, 80), 1.05, "GO ON"), (k(45, 15.1, 80), 1.0, "STOP"), (k(45, 5, 79.9), 1.0, "STOP"), (k(45, 5, 95), 1.051, "STOP"), (k(45, 5, 95), None, "OPEN"), (k(45, 20, 95), None, "STOP"), (k(0, 0, 100), 1.0, "STOP")):
    got = V.epoch_220(what, ratio)[0]; print("220", what, ratio, got); assert got == want
m = lambda a, b: {"marks right": a, "marks right, first code of other tasks": b}  # noqa: E731
for what, want in ((m(40, 20), "GO ON"), (m(40, 20.1), "BETWEEN"), (m(39.9, 10), "BETWEEN"), (m(31, 10), "BETWEEN"), (m(30.9, 5), "STOP"), (m(50, 34), "STOP"), (m(45, 30), "BETWEEN"), (m(45, 0), "GO ON")):
    got = V.epoch_250(what)[0]; print("250", what, got); assert got == want
def x(a, b, c, d): one = {"donor's code there": 0, "wrong part there": 0, "squares with own code right": 0}; return {"which": {"moved, all squares": a, "wrong part": b, "nothing moved": 0, "squares": 260, "marks alone": one}, "do": {"moved, all squares": c, "wrong part": d, "nothing moved": 0, "squares": 260, "over marks drawn by us": one}}
for what, want in ((x(10, 5, 10, 5), "SHARED"), (x(25, 10, 25, 10), "SHARED, CLEARLY"), (x(25, 10, 24.9, 3), "SHARED"), (x(10, 5.1, 30, 1), "BETWEEN"), (x(5, 0, 60, 1), "NOT SHARED"), (x(5.1, 0, 60, 1), "BETWEEN"), (x(9.9, 0, 9.9, 0), "BETWEEN")):
    got = V.sharing(what)[0]; print("end", [what[p][q] for p in ("which", "do") for q in ("moved, all squares", "wrong part")], got); assert got == want
for a, b, want in ((40, 36.5, "UP"), (39.9, 36.5, "LEVEL"), (33, 36.5, "DOWN"), (33.1, 36.5, "LEVEL")): assert V.score_word(a, b) == want

# the whole print: MANY's real log and submission where they exist, a made-up run beside it
MANY = "neo_on_arc_base_spliced_off_bank_all6_s42"                             # a finished run with a submission stands in for MANY
sub = V.submission(MANY, "final", V.WORK); print("control with a submission:", sub, V.score(sub)); assert sub is not None
held = {**k(46, 5, 97), **m(45, 12), "two steps right": 30, "marks nothing": 20, "different codes": [90, 120], "commonest code %": [6, 5]}; ex = x(12, 3, 20, 4)
look = dict(held=held, usual=held, exchange=ex, names={"same choice, same deed": dict(pairs=1, first=1, second=1)}, chance={"a": 1})
with tempfile.TemporaryDirectory(dir=H / "tests/out") as d:
    d = Path(d); (d / "runs").mkdir(); (d / "out").mkdir(); (d / "runs/made_up.log").write_text("".join(f"epoch={e} step=10 lr=4.00e-03 loss=9\nepoch={e} lr=4.00e-03 loss=0.0340 mtp_loss=0.07 total_loss=0.08 exact_output_accuracy=47.50%\nmore epoch={e} asked=4000 right=22.30% color_accuracy=97.81% loss=0.0687 mtp_loss=0.1\n" for e in range(201, 331)))
    for name in ("final", "final_with_lists"):
        f = d / f"work/made_up/runs/r/evals/{name}"; f.mkdir(parents=True); s = json.loads(sub.read_text())
        if name == "final_with_lists": (f / "lists.json").write_text(json.dumps(dict(searched=168, second_attempts=[dict(was_there_already=False)])))
        (f / "submission.json").write_text(json.dumps(s)); (f / "score.json").write_text((sub.parent / "score.json").read_text())
    for want, looks in (("", ()), ("EPOCH 220: GO ON", (220,)), ("EPOCH 250: GO ON", (220, 250)), ("END, SHARING: SHARED", (220, 250, 300, 330))):
        [(d / f"out/look-made_up-epoch{e:03d}.json").write_text(json.dumps(look)) for e in looks]
        r = subprocess.run([sys.executable, "-B", str(H / "marks/verdict.py"), "made_up", "--control", MANY, "--out", str(d / "out")], capture_output=True, text=True, env={**os.environ, "MDL_RUNS": str(d / "runs"), "MDL_WORK": str(d / "work")}); assert r.returncode == 0, r.stderr; assert want in r.stdout, r.stdout
    print(r.stdout)
print("all passed")
