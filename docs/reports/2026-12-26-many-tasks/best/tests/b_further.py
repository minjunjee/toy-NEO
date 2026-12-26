"""(b) CPU. python -B b_further.py <tree> <run folder of the base run with the further questions> <epochs>: the further questions of whole epochs, dealt out over the updates of this run, against those that run had: the same tasks in the same order, the same tokens,
places, separators and turns, counted: where a round of the pool ends inside an epoch (every 25 epochs or so, 251 for one), a task may rightly come twice in it. The other run's own code (its more_tasks.py is compared byte for byte), its own pool folder and its own 85 updates."""
import sys, types, collections, hashlib; sys.dont_write_bytecode = True
from pathlib import Path
import harness as H
tree, base, epochs = Path(sys.argv[1]), Path(sys.argv[2]), [int(e) for e in sys.argv[3].split(",")]; assert (tree / "src/more_tasks.py").read_bytes() == (base / "src/more_tasks.py").read_bytes(); H.switches(**H.further(4000)); sys.path.insert(0, str(tree / "src"))
import torch, more_tasks as M; torch.set_num_threads(4)
like = types.SimpleNamespace(attention_pattern="pair_group", pair_identity_vertices=0, include_outputs=True, spliced=0.0, iterations=6)
ours = M.More(like, questions=4000, updates=120, seed=42, folder=H.POOL, ids=H.POOL + "/many.txt"); theirs = M.More(like, questions=4000, updates=85, seed=42, folder=base / "pool", ids=base / "pool/many.txt"); assert ours.pool.fingerprint() == theirs.pool.fingerprint() == "a0a28ca47c2b74f0"
def whole(d, e):
    order, by, sizes, parts, answers = [], collections.Counter(), [], [], 0
    for item in torch.utils.data.DataLoader(d, batch_size=None, sampler=[(e, u) for u in range(d.updates)], num_workers=8):
        order += item["tasks"]; sizes.append(item["asked"]); assert abs(sum(b["share"] for b in item["parts"]) - 1) < 1e-9
        for b in item["parts"]:
            cu = b["cu_seqlens"].tolist(); parts.append(cu[-1])
            for t, (tokens, sep, turn), c, d_ in zip(b["task_ids"], H.segments(b), cu, cu[1:]): by[t, hashlib.sha256(tokens.numpy().tobytes() + b["positions_3d"][c:d_].numpy().tobytes()).hexdigest(), sep, turn] += 1; answers += len(tokens) - sep - 1
    return order, by, sizes, parts, answers
for e in epochs:
    a, x, sizes, parts, answers = whole(ours, e); b, y, sizes2, parts2, _ = whole(theirs, e); which = [[q for u in range(d.updates) for q in d.which(e, u)] for d in (ours, theirs)]
    assert which[0] == which[1] and len(which[0]) == 4000 and collections.Counter(a) == collections.Counter(b) == collections.Counter(t for t, _ in which[0]), "other tasks"
    assert x == y and sum(x.values()) == 4000 and collections.Counter(t for t, *_ in x.elements()) == collections.Counter(ours.pool.ids[t] for t in a), "other questions"
    twice = sum(n > 1 for n in collections.Counter(a).values()); print(f"epoch {e + 1}: 4000 further questions, all token for token those of {base.name}, {twice} tasks twice; {min(sizes)} to {max(sizes)} an update here in {len(parts)} parts, largest {max(parts)} tokens ({min(sizes2)} to {max(sizes2)}, {len(parts2)} parts, largest {max(parts2)} there); {sum(parts)} tokens, {answers} answer tokens", flush=True)
print("ALL PASSED")
