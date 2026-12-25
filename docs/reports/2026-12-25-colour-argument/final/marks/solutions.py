"""answers of A's hand-written solution on B's grids, with a time limit, in a process of its own: solutions([(a, grid)]) -> [grid or None]"""
import json, subprocess, sys, signal, resource
from pathlib import Path
def ask(jobs):
    out = subprocess.run([sys.executable, "-B", __file__], input=json.dumps(jobs), capture_output=True, text=True); return json.loads(out.stdout)
if __name__ == "__main__":
    sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc"); import mdl_edit_list as M
    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30)); v, = M.imported("verifiers"); out = []
    def alarm(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, alarm)
    for a, x in json.load(sys.stdin):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.3); z = getattr(v, f"verify_{a}")(tuple(tuple(r) for r in x)); signal.setitimer(signal.ITIMER_REAL, 0); z = [list(r) for r in z]
            assert 1 <= len(z) <= 30 and 1 <= len(z[0]) <= 30 and all(len(r) == len(z[0]) and all(type(c) is int and 0 <= c <= 9 for c in r) for r in z); out.append(z)
        except BaseException: signal.setitimer(signal.ITIMER_REAL, 0); out.append(None)
    print(json.dumps(out))
