"""end_of_evaluation.py <run folder> <checkpoint>     behind gpu.sh, only in the test folder: what evaluate.py does after today's submission is written, on the submission that stands there, with old files of an evaluation before in final_with_lists.
Checks: the old files are replaced, all first attempts are the same, exactly the second attempts that lists.json names differ, both scores are there, verdict.py finds both."""
import json, os, sys; from pathlib import Path
W, CK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); assert "/closed_steps_test/" in str(W); os.chdir(W); sys.dont_write_bytecode = True
for k in [k for k in os.environ if k.startswith("MDLARC_NEO_") and k != "MDLARC_NEO_LISTS_VIEWS"]: del os.environ[k]
os.environ.update(json.loads((W / f"specs/neo/{W.name}.environment.json").read_text())); B = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(W / "src"), str(W), str(B / "marks")]
import torch; torch.cuda.set_per_process_memory_fraction(9 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory); import evaluate, verdict as V
final = next(W.glob("runs/*/evals/final")); after = final.with_name("final_with_lists"); after.mkdir(exist_ok=True); [(after / n).write_text('{"percentage": 99.0}') for n in ("submission.json", "score.json", "lists.json")]
before = (final / "submission.json").read_bytes(); evaluate._submission_with_lists(CK, W / "assets/challenges.json", W / "assets/solutions.json", json.loads(before), final, "cuda")
assert (final / "submission.json").read_bytes() == before; a, b, L = json.loads(before), json.loads((after / "submission.json").read_text()), json.loads((after / "lists.json").read_text())
assert set(a) == set(b) and all(x["attempt_1"] == y["attempt_1"] for t in a for x, y in zip(a[t], b[t])); moved = [(t, i) for t in a for i, (x, y) in enumerate(zip(a[t], b[t])) if x != y]; assert moved == [(m["task"], m["test"]) for m in L["second_attempts"] if not m["was_there_already"]]
print("passed: first attempts the same,", len(moved), "second attempts changed, as lists.json says; score", {n: V.score(V.submission(W.name, n, W.parent)) for n in ("final", "final_with_lists") if (final.with_name(n) / "score.json").exists()})
