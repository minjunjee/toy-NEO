"""What the finished comparison runs do on the two marks that say whether a training without the evaluation tasks is worth reading: the first half of kept_tasks.py, on a run that has no second training.
run.sh <run> <GPU> reference.py --out <folder>       Nothing of an evaluation task is read. Writes reference-<run>.json"""
from trained import *
import kept_tasks as K

a = arguments(__doc__); t0 = time.time(); e = Run(a.run); tasks = [t for t in e.tasks if len(e.unseen[t]) >= K.GRIDS]; shown = K.practised(e)
out = {"run": e.tag, "tasks": len(tasks), "grids a task": K.GRIDS, **K.measure(e, tasks, None, shown)[0], "seconds": round(time.time() - t0), "GiB": round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1)}
(a.out / f"reference-{e.tag}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)
