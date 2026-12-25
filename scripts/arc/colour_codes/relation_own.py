"""Which tasks have the same rule, or the same act in another colour? The hand-written solution of every task run on new grids of every other one. No network. -> out/relation-own.json {"A B": [grids right as it is, grids right with one colour replaced, that replacement]}"""
import collections, json, multiprocessing, resource, signal, sys, time
from pathlib import Path
sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc")
HERE = Path("/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes")
L = json.loads((HERE / "lists-new.json").read_text())["own"]; TASKS = sorted(L)
def alarm(*_): raise TimeoutError
def replaced(z, y):
    if len(z) != len(y) or len(z[0]) != len(y[0]): return None
    d = {(a, b) for r, s in zip(z, y) for a, b in zip(r, s) if a != b}
    if len(d) != 1: return None
    (c, e), = d
    return (c, e) if all(b == e for r, s in zip(z, y) for a, b in zip(r, s) if a == c) else None
def one(a):
    import mdl_edit_list as M
    verifiers, = M.imported("verifiers"); f = getattr(verifiers, f"verify_{a}"); out = {}; signal.signal(signal.SIGALRM, alarm); late = 0
    for b in TASKS:
        if a == b: continue
        same, repl = 0, collections.Counter()
        for n, p in enumerate(L[b]):
            if n == 3 and not same and not repl: break
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.3); z = f(tuple(tuple(r) for r in p["input"])); signal.setitimer(signal.ITIMER_REAL, 0)
                z = [list(r) for r in z]; assert z and z[0] and all(isinstance(v, int) for r in z for v in r)
            except TimeoutError:
                late += 1
                if n == 0: break
                continue
            except BaseException: signal.setitimer(signal.ITIMER_REAL, 0); continue
            if z == p["output"]: same += 1
            elif (r := replaced(z, p["output"])): repl[r] += 1
        if same or repl:
            top = repl.most_common(1)[0] if repl else ((0, 0), 0); out[f"{a} {b}"] = [same, top[1], top[0]]
    return a, out, late
if __name__ == "__main__":
    import subprocess
    if len(sys.argv) > 1:                                                    # one solution, in a process of its own: a solution that eats all the memory takes nothing else down
        resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30)); a, out, late = one(sys.argv[1]); (HERE / f"out/relown/{a}.json").write_text(json.dumps([out, late])); sys.exit()
    t0 = time.time(); (HERE / "out/relown").mkdir(exist_ok=True); todo = [a for a in TASKS if not (HERE / f"out/relown/{a}.json").exists()]; run, gone = {}, []
    while todo or run:
        while todo and len(run) < 14: a = todo.pop(); run[a] = subprocess.Popen([sys.executable, "-B", __file__, a], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), time.time()
        for a, (p, s) in list(run.items()):
            if p.poll() is not None: del run[a]; gone += [a] * (p.returncode != 0)
            elif time.time() - s > 300: p.kill(); p.wait(); del run[a]; gone.append(a)
        time.sleep(.2)
    everything, late = {}, 0
    for f in (HERE / "out/relown").glob("*.json"): o, l = json.loads(f.read_text()); everything |= o; late += l
    json.dump(everything, open(HERE / "out/relation-own.json", "w")); print("solutions without a result", gone, "| pairs with anything right", len(everything), "| too slow", late, "| seconds", round(time.time() - t0))
