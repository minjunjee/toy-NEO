"""CPU. The real loader of the base setting, two epochs, with MDLARC_NEO_BANK=<n> and without. usage: <venv_mdl211>/bin/python -B test_loader.py <n> [tree, usually the installed mdlARC_neo_bank]
 1 the first 32 sequences of every batch are the control's token for token, in the same order, with the same views and places   2 sizes, shares, time
 3 every added question: the operation is told, is one of the practised kinds, never on a task that is to not meet it, never equal to a turn or an exchange"""
import argparse, collections, json, os, sys, time; sys.dont_write_bytecode = True
n = int(sys.argv[1]); E = "/data/minjun_dev/toy-NEO/arc/external"; TREE = sys.argv[2] if len(sys.argv) > 2 else E + "/mdlARC_neo_bank"
os.environ.update(json.load(open(E + "/mdl_work/neo_on_arc_base_spliced_off_all6_s42/specs/neo/neo_on_arc_base_spliced_off_all6_s42.environment.json")), CUDA_VISIBLE_DEVICES="", MDLARC_NEO_BANK=str(n))
from pathlib import Path; sys.path.insert(0, TREE + "/src")
import torch, numpy as np; torch.set_num_threads(4); import build, common, bank_practice as BP
build.resolve_device = lambda *a, **k: torch.device("cpu"); E = Path(E)
spec = json.loads((E / "mdlARC/specs/data_squeeze/arc1_d384x6.json").read_text())
o = dict(spec["defaults"], epochs=330, seed=42, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, data_path=E / "mdl_work/neo_on_arc_base_s42/assets/challenges.json", num_workers=0)
_, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor
if hasattr(aug, "prepare_training_schedule"): aug.prepare_training_schedule(loader.batch_sampler)
assert ds.bank == n and ds.spliced == 0.33
p = BP.practice(); draw, seen, secs = p.draw, [], []
def noted(*a, **k):
    t = time.perf_counter(); q = draw(*a, **k); seen.append(q); secs.append(time.perf_counter() - t); return q
p.draw = noted
def epoch(e, many):
    ds.bank = many; aug.set_epoch(e); loader.batch_sampler.set_epoch(e); return iter(loader)
for e in (120, 121):
    seen.clear(); secs.clear(); tot = collections.Counter(); big = [0, 0]; t0 = time.time(); times = [0.0, 0.0]
    A, B = epoch(e, 0), None
    plain = []
    t = time.time(); plain = [b for b in A]; times[0] = time.time() - t; t = time.time(); more = [b for b in epoch(e, n)]; times[1] = time.time() - t
    assert len(plain) == len(more)
    for a, b in zip(plain, more):
        k = len(a["cu_seqlens"]) - 1; m = int(a["cu_seqlens"][-1]); j = len(b["cu_seqlens"]) - 1; added = min(n, k)
        assert j == k + added and torch.equal(a["input_ids"], b["input_ids"][:m]) and torch.equal(a["positions_3d"], b["positions_3d"][:m]) and torch.equal(a["cu_seqlens"], b["cu_seqlens"][:k + 1])
        assert torch.equal(a["sep_indices"], b["sep_indices"][:k]) and torch.equal(a["dihedral_ids"], b["dihedral_ids"][:k]) and all(b["has_output"]) and len(b["task_ids"]) == j
        pa, pb = a["prefix_layout"]["code_once_plan"], b["prefix_layout"]["code_once_plan"]
        r = len(pa["pair_sequence"]); assert torch.equal(pa["code_place"], pb["code_place"][:r]) and torch.equal(pa["pair_sequence"], pb["pair_sequence"][:r]), "places"
        assert (pb["code_place"][r:] == torch.arange(7)).all()
        out = lambda b, s, t: int((b["cu_seqlens"].diff()[s:t] - b["sep_indices"][s:t]).sum()) - (t - s)
        tot["sequences"] += k; tot["added"] += added; tot["tokens"] += m; tot["added tokens"] += int(b["cu_seqlens"][-1]) - m; tot["answer tokens"] += out(a, 0, k); tot["added answer tokens"] += out(b, k, j)
        big = [max(big[0], m), max(big[1], int(b["cu_seqlens"][-1]))]
    bank = p.bank; simple = p.simple
    for q in seen:
        g = bank.table[q["asked"]]; assert q["kind"] in BP.KINDS and not (g[simple] == g[q["op"]]).any()
        for s in (*q["shown"], q["asked"]): assert not BP.never(q["kind"], p.task[s])
        for s in q["shown"]:
            r = bank.rivals(s, q["op"]); assert ((g[r] == g[q["op"]]) | (g[r] == 0)).all()
        assert len({p.task[s] for s in (*q["shown"], q["asked"])}) == len(q["shown"]) + 1
    kinds_ = collections.Counter(q["kind"] for q in seen); ops_ = collections.Counter(q["op"] for q in seen)
    print("epoch", e, dict(tot), "| batches", len(more), "| largest batch", big, "| loader s", np.round(times, 1), "| a draw ms mean/95%/max", np.round(1000 * np.array([np.mean(secs), np.percentile(secs, 95), max(secs)]), 2) if secs else "")
    print("   kinds drawn", len(kinds_), "of", len(BP.KINDS), "least and most", min(kinds_.values()), max(kinds_.values()), "| different operations", len(ops_), "of", sum(len(p.members[k]) for k in BP.KINDS), "| shown pairs", dict(collections.Counter(len(q["shown"]) for q in seen)))
print("ALL PASSED")
