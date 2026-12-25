"""CPU only: can never-repeating extra tasks stand beside the best setting's own questions with a change of the sampler alone? Builds the data set of the running run (RE-ARC cut to 40 pairs a task to save memory) with BARC tasks in the RE-ARC file,
the sampler drawing EXTRA of them an epoch, one pair each, in rotation; compares the ordinary questions with those of the unchanged sampler; puts one batch together."""
import json, sys, time, re
from pathlib import Path
import numpy as np
N = Path(__file__).resolve().parent; SRC = "/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_bank_all6_s42"; sys.path.insert(0, SRC + "/src")
import common
from context_palette import ContextPaletteAugmentor
good = lambda g: isinstance(g, list) and 1 <= len(g) <= 30 and all(isinstance(r, list) and len(r) == len(g[0]) and 1 <= len(r) <= 30 for r in g) and all(isinstance(v, int) and 0 <= v <= 9 for r in g for v in r)
R = {k: {"train": v["train"][:40]} for k, v in json.load(open(SRC + "/assets/rearc_challenges.json")).items()}; known = len(R)
kept = [E for E in ([p for p in json.loads(l)["examples"]] for l in open("/data/minjun_dev/toy-NEO/arc/barc/data_100k.jsonl") if l.rstrip().endswith("}")) if len(E[:5]) == 5 and all(len(p) == 2 and good(p[0]) and good(p[1]) for p in E[:5])]
held = {int(t) for t in np.random.default_rng(0).permutation(len(kept))[:2721]}        # the 2,721 tasks of the set "unseen": stay out, so the marks on never-trained tasks can still be taken
extra = {f"barc{i:05d}": {"train": [dict(input=p[0], output=p[1]) for p in E if len(p) == 2 and good(p[0]) and good(p[1])]} for i, E in enumerate(kept) if i not in held}
print("usable BARC tasks", len(kept), "kept out", len(held), "to train on", len(extra), "with", sum(len(t["train"]) for t in extra.values()), "pairs", flush=True)
json.dump(R, open(N / "dry/plain.json", "w")); json.dump(R | extra, open(N / "dry/more.json", "w")); EXTRA = 2000
class More(common.LazyTrainBatchSampler):
    """The change: of the extra tasks EXTRA an epoch in rotation, one pair each; the RE-ARC tasks as before."""
    def _indices_for_epoch(self, epoch):
        names = {e for e in self.rearc_pair_counts_by_example_id if self.task_ids[e].startswith("barc")}; all_ = self.rearc_pair_counts_by_example_id; mine = sorted(names)
        self.rearc_pair_counts_by_example_id = {e: n for e, n in all_.items() if e not in names}; shuffle, self.shuffle = self.shuffle, False
        try: out = super()._indices_for_epoch(epoch)
        finally: self.rearc_pair_counts_by_example_id, self.shuffle = all_, shuffle
        for at, turn in self._sample_indices_for_epoch(order_seed=self.seed + 1, item_count=len(mine), items_per_epoch=EXTRA, epoch_index=epoch):
            e = mine[at]; out += [("rearc", e, i, t) for i, t in self._sample_pairs_for_epoch(source="rearc", example_id=e, pair_count=all_[e], pairs_per_epoch=1, epoch_index=turn)]
        import random; random.Random(self.seed + epoch).shuffle(out); return out
def made(path, cls):
    d = common.ARCExampleDataset(json_path=Path(SRC + "/assets/challenges.json"), rearc_json_path=path, splits=("train",), include_outputs=True, max_seq_len=None, attention_pattern="pair_group", augmentation_sampling_mode="context_palette", seed=42,
                                 max_augments=80, training_demo_schedule="half_or_more", rearc_pairs_per_epoch=10, scale_augmentation=True, rearc_max_demos=4)
    a = ContextPaletteAugmentor(d, seed=42, max_augments=80); d.augmentor = a
    s = cls(regular_train_indices_by_example_id=d.regular_train_indices_by_example_id, rearc_pair_counts_by_example_id=d.rearc_pair_counts_by_example_id, nvarc_pair_counts_by_example_id={}, task_ids=d.task_ids, batch_size=16, seed=42, rearc_pairs_per_task=10, balance_dihedrals=True, num_epochs=330, minibatch_multiple=4)
    return d, a, s
name = lambda d, x: (d.examples[x[1]].task_id, d.examples[x[1]].pair_index) if x[0] == "regular" else (d.task_ids[x[1]], x[2])
got = {}
for label, path, cls in (("unchanged", N / "dry/plain.json", common.LazyTrainBatchSampler), ("with extra tasks", N / "dry/more.json", More)):
    t0 = time.time(); d, a, s = made(path, cls); ep = [s._indices_for_epoch(e) for e in range(330)]; q = [sorted(name(d, x) for x in e if not name(d, x)[0].startswith("barc")) for e in ep]; got[label] = q
    more = [name(d, x) for e in ep for x in e if name(d, x)[0].startswith("barc")]; seen = np.unique([m[0] for m in more], return_counts=True)[1] if more else []
    print(f"{label}: epoch 0 has {len(ep[0])} questions, {len(ep[0]) / 16:.0f} batches; ordinary {len(q[0])}", f"; extra {len(more) / 330:.0f} an epoch, {len(seen)} tasks, each {np.mean(seen):.0f} times in 330 epochs, the same pair at most {np.unique([str(m) for m in more], return_counts=True)[1].max()} times" if more else "", f"  {time.time() - t0:.0f} s", flush=True)
print("the ordinary questions of all 330 epochs are the same with and without the extra tasks:", got["unchanged"] == got["with extra tasks"])
s.num_epochs = 2; a.prepare_training_schedule(s); b = next(iter(s)); ex = [d[i] for i in b]; print("one batch:", [(x.task_id, x.is_rearc) for x in ex][:8]); out = common.collate_examples(ex, dataset=d, augment_selector=a.select_for_example); print("put together:", {k: tuple(v.shape) for k, v in out.items() if hasattr(v, "shape")})
