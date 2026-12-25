"""What does learning new tasks do to the known ones, and does a program still do what it did? Nothing is trained; a few minutes, 6 GiB.
run.sh <run> <GPU> kept_tasks.py [--out folder]          writes kept_tasks-<run>.json
For a run of mdlarc_neo_known_run.sh: its network before any evaluation task (pretrain/tiny.pt) and the networks after they learned these tasks (<run>_learned, and <run>_learned_replayed or _free if made), on 8 grids of
each of the 400 training tasks that no run was trained on, upright and in the task's own colours, by the forced check:
  reads itself     the network reads the task's own demonstrations and answers: does it still know the task? The run neo_on_arc_rearc_s42 had 69% of such grids right (4 a task, 25 December)
  old programs     it is handed the programs that the network BEFORE wrote for the first two demonstrations, with the codes as they were then: does a program still do what it did?
  same codes       how many of the six codes it writes for such a pair are the same numbers as before; and how far the codes themselves have turned, the median angle in degrees over the codes used
And of a run that practised operations beside its tasks:
  practised        the program that the network BEFORE wrote for one pair of a practised operation, on pairs of the same operation from four other training tasks: is it right there before, and is the same program, with
                   the codes as they were, still right after? These are grids of the bank, which the practice itself asks about, every operation as often as any other. The mark of the plan is about
                   new grids and the kinds alike: run.sh <run>_learned_replayed <GPU> measure_operations.py 40 <run>, compared with operations-<run>.json, so read `practised` beside it, not in its place"""
from trained import *

GRIDS, OTHERS = 8, 4


def later(e, checkpoint):
    """another network of the same shape in the place of the one that is loaded"""
    torch = e.torch; e.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state"]); p = e.model.program
    e.write, e.blank, e.codes, e.centre = p.write.detach().float().cpu(), p.blank.detach().float().cpu(), torch.nn.functional.normalize(p.codes.detach().float(), dim=-1).cpu(), p.centre.detach().float().cpu()


def practised(e):
    """[(operation, OTHERS + 1 pairs of different training tasks that show it)] for every operation of the kinds that were practised (drawn as in library_bank.py); nothing for a run without practice"""
    if not e.trained.get("bank"): return []
    import bank_practice as BP
    p = BP.practice(); r, out = random.Random(5), []; every = sorted({int(i) for k in BP.KINDS for i in p.members[k]}); p.members |= {i: [i] for i in every}
    for i in every:
        got = {}
        for _ in range(6 * OTHERS):
            if len(got) > OTHERS: break
            try: d = p.draw(r.getrandbits(48), (i,))
            except RuntimeError: break
            for g in (*d["shown"], d["asked"]):
                q = p.pair(g, i)
                if len(got) <= OTHERS and p.bank.task[g] not in got and all(len(q[k]) * len(q[k][0]) <= 250 for k in ("input", "output")): got[p.bank.task[g]] = {k: q[k] for k in ("input", "output")}
        if len(got) > OTHERS: out.append((i, list(got.values())))
    return out


def measure(e, tasks, then=None, shown=()):
    """then: {"codes": (tasks, 2, 6), "practised": (operations, 6), "vectors": the codebook} of the network before; its own when None. shown: practised(e). -> (the numbers, then, {(task, grid): right} by old programs)"""
    codes = e.programs_of([p for t in tasks for p in e.own[t][:2]]).reshape(len(tasks), 2, -1); then = then or dict(codes=codes, vectors=e.codes, practised=e.programs_of([ps[0] for _, ps in shown])); asked = [(i, t, n, p) for i, t in enumerate(tasks) for n, p in enumerate(e.unseen[t][:GRIDS])]
    own = {q["key"]: ok for q, ok, _ in e.answers([e.question(e.own[t], p["input"], p["output"], key=(t, n)) for i, t, n, p in asked])}
    handed = {q["key"]: (ok, q["lp"]) for q, ok, _ in e.answers([e.question(None, p["input"], p["output"], then["vectors"][then["codes"][i]].numpy(), key=(t, n)) for i, t, n, p in asked])}
    kept = {q["key"]: ok for q, ok, _ in e.answers([e.question(None, p["input"], p["output"], then["vectors"][then["practised"][k]].numpy(), key=(i, n)) for k, (i, ps) in enumerate(shown) for n, p in enumerate(ps[1:])])}
    used = np.unique(then["codes"]); turned = e.torch.rad2deg(e.torch.arccos((then["vectors"][used] * e.codes[used]).sum(-1).clamp(-1, 1)))
    return {"reads itself": share(own), "old programs": share({k: ok for k, (ok, _) in handed.items()}), **({"practised": {**share(kept), "operations": len(shown)}} if shown else {}), "same codes of 6": round(float((codes == then["codes"]).sum(-1).mean()), 2), "codes turned by": round(float(turned.median()), 1)}, then, handed


def main():
    a = arguments(__doc__); e = Run(a.run); tasks = [t for t in e.tasks if len(e.unseen[t]) >= GRIDS]; out = {"tasks": len(tasks), "grids a task": GRIDS}
    networks = {f.relative_to(RUNS).parts[0]: f for where in ("finetunes/sleep", "pretrain") for f in sorted(RUNS.glob(f"{a.run.replace('_', '-')}-learned*-d384-e*/{where}/tiny.pt"))}
    if not networks: raise SystemExit(f"{a.run} has no network that learned the evaluation tasks yet")
    shown = practised(e); out["before"], then, _ = measure(e, tasks, None, shown); print("before", out["before"], flush=True)
    for name, f in networks.items(): later(e, f); out[name] = measure(e, tasks, then, shown)[0]; print(name, out[name], flush=True)
    (a.out / f"kept_tasks-{e.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main()
