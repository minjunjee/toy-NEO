"""tokens.py <updates>   processor: the batches of an update as the loader makes them: time, tokens read, tokens of a step, from epoch 201 on"""
import env, sys, time, random, numpy as np; import torch; torch.set_num_threads(1)
import list_tasks as lt
from multiprocessing import Pool
D = lt.ListTasks(questions=4000, updates=85, seed=42, file=env.INDEX)
def one(i):
    t = time.time(); b = D[200 + i // 85, i % 85]; f = lambda q: len(q["input_ids"]); p = b["bare"]["prefix_layout"]["code_once_plan"]
    return time.time() - t, f(b["alone"]), f(b["half"]) if "half" in b else 0, len(p["exec_rows"]), len(b["many"]), int(b["put"].any())
if __name__ == "__main__":
    n = int(sys.argv[1])
    with Pool(16) as w: R = np.array(w.map(one, range(n), chunksize=4))
    print("tasks an update", D.tasks, "of ARC", D.arc)
    for k, name in enumerate(("seconds", "tokens of the pairs", "tokens of the halves", "tokens of a step", "questions")): v = R[:, k]; print(f"{name}: mean {v.mean():.2f}, 99% {np.quantile(v, .99):.2f}, most {v.max():.2f}")
    s = R[:, 1] + R[:, 2] + 3 * R[:, 3]; print(f"all tokens that need a gradient: mean {s.mean():.0f}, most {s.max():.0f}")
