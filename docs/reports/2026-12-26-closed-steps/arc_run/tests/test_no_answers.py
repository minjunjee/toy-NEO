"""test_no_answers.py <checkpoint> <tasks>     no answer of a test of an evaluation task is read by the search. Every file that the process opens is written down (sys.addaudithook).
  1  a folder with the demonstrations and test inputs of <tasks> evaluation tasks, WITHOUT a solutions file: evaluate._submission_with_lists runs through, writes the second submission and no score
  2  the same with a solutions file that nobody may read (mode 000) at the place where it is expected: the search and the submission are the same, only the scorer fails, and says so
  3  with the real answers there: the submission is the same byte for byte, and the solutions are opened only AFTER the second submission was closed
  4  a broken search (a checkpoint without lists) leaves today's submission as it was"""
import contextlib, hashlib, io, json, os, sys, tempfile, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "tree/src")); opened = []
sys.addaudithook(lambda event, a: opened.append((str(a[0]), a[1])) if event == "open" and isinstance(a[0], (str, os.PathLike)) else None)
import torch
if not torch.cuda.is_available(): sys.path.append(str(H)); import cpu
import evaluate, list_search as S
CK, N = Path(sys.argv[1]), int(sys.argv[2]); A = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_many_s42/assets"); given = json.loads((A / "challenges.json").read_text()); names = sorted(t for t, v in given.items() if "test" in v); T = S.tasks_of(A / "challenges.json", names)
assert all(set(p) == {"input"} for t in names for p in given[t]["test"]); print(f"{len(names)} tasks with a test, not one of their {sum(len(given[t]['test']) for t in names)} test pairs has an output in challenges.json")
use = S.usable(T); size = lambda t: sum(x.size for x, _ in T[t]["train"]); some = sorted(use, key=size)[:N] + sorted(set(T) - set(use), key=size)[:2]; print(len(use), "can be searched; tried here:", some)  # noqa: E731
today = {t: [dict(attempt_1=[[0]], attempt_2=[[1]]) for _ in given[t]["test"]] for t in some}; device = "cuda" if torch.cuda.is_available() else "cpu"
def go(d, checkpoint, solutions):
    base = d / "final"; base.mkdir(); (base / "submission.json").write_text(json.dumps(today)); before = (base / "submission.json").read_bytes(); opened.clear(); o, e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e): evaluate._submission_with_lists(checkpoint, d / "challenges.json", solutions, today, base, device)
    assert (base / "submission.json").read_bytes() == before; w = d / "final_with_lists"; return o.getvalue(), e.getvalue(), w, list(opened)
with tempfile.TemporaryDirectory(dir=H / "out") as d:
    out = {}
    for case in ("none", "locked", "real", "broken"):
        f = Path(d) / case; f.mkdir(); (f / "challenges.json").write_text(json.dumps({t: given[t] for t in some})); s = f / "solutions.json"
        if case == "locked": s.write_text("{}"); s.chmod(0)
        if case == "real": s.write_text(json.dumps({t: v for t, v in json.loads((A / "solutions.json").read_text()).items() if t in some}))
        ck = CK
        if case == "broken": c = torch.load(CK, map_location="cpu", weights_only=False); c["lists"] = None; ck = f / "x.pt"; torch.save(c, ck); del c
        t0 = time.time(); o, e, w, seen = go(f, ck, s); sub = (w / "submission.json"); out[case] = sub.read_bytes() if sub.exists() else None
        data = [(p, m) for p, m in seen if any(k in p.lower() for k in ("solution", "arc-agi", "/evaluation", ".json"))]; print(f"\n{case}: {time.time() - t0:.0f} s, score.json {(w / 'score.json').exists()}\n   " + "\n   ".join(o.strip().splitlines()[-4:])); print("   json, ARC and solution files in the order they were opened:", [(p.replace(d, ""), m) for p, m in data])
        read = [i for i, (p, _) in enumerate(seen) if "solution" in p.lower() or "arc-agi" in p.lower()]; wrote = [i for i, (p, m) in enumerate(seen) if p == str(sub) and m and "w" in m]
        assert not [p for p, _ in seen if "arc-agi" in p.lower()]
        if case == "none": assert not read and not (w / "score.json").exists() and out[case]
        if case == "locked": assert "The search for lists failed: PermissionError" in o and min(read) > max(wrote)
        if case == "real": assert min(read) > max(wrote) and (w / "score.json").exists() and "With lists as second attempts" in o
        if case == "broken": assert "The search for lists failed" in o and out[case] is None
    assert out["none"] == out["locked"] == out["real"]; j = json.loads(out["none"]); assert all(j[t][i]["attempt_1"] == [[0]] for t in some for i in range(len(j[t]))) and set(j) == set(some) and all(j[t] == today[t] for t in some[N:])
print("\nall passed")
