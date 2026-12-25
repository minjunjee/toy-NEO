"""My shared part: the third colleague's Run (acts.py, read only), any checkpoint, raw vectors, my own output folder."""
import json, sys
from acts import *
from alike import relation
from labels import LABEL
OUT = HERE / "out"
class Mine(Run):
    def __init__(self, run, ck="tiny.pt", most=20000):
        import torch
        torch.cuda.set_per_process_memory_fraction(0.05)
        W, R = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"), Path("/data/minjun_dev/toy-NEO/runs_mdlarc")
        own = W / run / f"specs/neo/{run}.json"; spec = json.loads(own.read_text()) if own.exists() else {}                                              # a run since 2026-12-23 says where it stands
        folder, epochs = R / spec.get("run_name", f"{run.replace('_', '-')}-d384-e330"), spec.get("pretrain", {}).get("epochs", 330)
        common, model, saved = mdl_model.load(W / run / "src", folder / "pretrain" / ck); assert ck != "tiny.pt" or saved.get("epoch") == epochs, saved.get("epoch")
        self.name, self.net, self.torch, self.ck, self.epoch = run, P.Network(common, model, most, True), torch, ck, saved.get("epoch")
        self.tag = run + ("" if ck == "tiny.pt" else "-" + ck.replace("tiny.", "").replace(".pt", ""))
    def raw(self, pairs):
        """[pair] -> codes (pairs, 6) and the vectors at length 1 before a code is chosen (pairs, 6, 32)"""
        qs = [self.net.question([p], [[0]], [[0]], key=i) for i, p in enumerate(pairs)]; codes, vec = [None] * len(pairs), [None] * len(pairs)
        for batch in self.net.batches(qs, self.net.most):
            _, (_, w) = self.net.forward(batch); v = w["code_raw"].float().cpu() - self.net.centre; v = v / v.norm(dim=-1, keepdim=True)
            for q, c, x in zip(batch, w["code_chosen"].cpu().numpy(), v.numpy()): codes[q["key"]], vec[q["key"]] = c, x
        return np.stack(codes), np.stack(vec)
def boot(values, groups, draws=2000):
    m, ci = interval([float(v) for v in values], groups, draws); return f"{100 * m:.1f} [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"
