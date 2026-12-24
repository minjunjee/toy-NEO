"""ARC episodes where two tasks share one code. Registered as DATASETS["arc_tasks_paired"].

The plain dataset (DATASETS["arc_tasks"]) draws every episode from one task, so every pair of an episode is predicted from
the code of the other pairs of the same task, and a code can be the name of its task. Here `paired_share` of the episodes
are drawn from two tasks: half of the pairs from a task A and half from its partner B (`partners`: for every task the index of
its partner, -1 for none), all seen through the same view. Every pair is still predicted from the mean code of the other
pairs, so the code has to serve both tasks at once: it can only do so by saying what the two tasks have in common.

Which tasks are partners is the experiment: chosen by a teacher (tasks whose re-ARC programs use nearly the same primitive
families) or at random (the control). Paired episodes carry task -1 and `source` 1; the others `source` 0, so the method
reports exact grids of each kind. No enlargement or shift (the proxy runs use neither).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from core.registry import DATASETS
from data.arc_tasks import PAD, ArcEpisodes, ArcTasks, transform


class ArcPairedEpisodes(Dataset):
    def __init__(self, base: ArcEpisodes, partners: np.ndarray, share: float, seed: int) -> None:
        self.base, self.partners, self.share, self.seed = base, partners, share, seed
        self.with_partner = np.flatnonzero((partners[: base.tasks] >= 0) & (partners[: base.tasks] < base.tasks))
        if len(self.with_partner) == 0:                 # e.g. a tiny test file: no pairs to draw, plain episodes only
            print("arc_tasks_paired: no task has a partner among the tasks trained on; paired episodes are off")
            self.share = 0.0

    def __len__(self) -> int:
        return len(self.base)

    def paired_rows(self, count: int, rng: np.random.Generator) -> dict:
        base, k, size = self.base, self.base.pairs, self.base.size
        grids = np.full((count, k, 2, size, size), PAD, dtype=np.uint8)
        mask = np.zeros((count, k), dtype=bool)
        variant = rng.integers(0, base.variants, size=count)
        for row in range(count):
            a = int(rng.choice(self.with_partner))
            b = int(self.partners[a])
            symmetry, table = int(variant[row] % base.symmetries), base.tables[variant[row] // base.symmetries]
            half = k // 2
            chosen = list(rng.choice(base.members[a], size=min(half, len(base.members[a])), replace=False))
            chosen += list(rng.choice(base.members[b], size=min(k - half, len(base.members[b])), replace=False))
            for slot, example in enumerate(chosen):
                h_in, w_in, h_out, w_out = (int(v) for v in base.shapes[example])
                grids[row, slot, 0] = transform(base.inputs[example], h_in, w_in, symmetry, table, size)
                grids[row, slot, 1] = transform(base.outputs[example], h_out, w_out, symmetry, table, size)
                mask[row, slot] = True
        return {"inputs": grids[:, :, 0], "outputs": grids[:, :, 1], "mask": mask, "task": np.full(count, -1, dtype=np.int64), "variant": variant}

    def __getitems__(self, indices: list[int]) -> dict:
        rng = np.random.default_rng([self.seed, indices[0], indices[-1], len(indices)])
        n = len(indices)
        paired = int(round(self.share * n))
        parts = [{**self.base.rows(np.asarray(indices[: n - paired]), rng), "source": np.zeros(n - paired, dtype=np.int64)}]
        if paired:
            parts.append({**self.paired_rows(paired, rng), "source": np.ones(paired, dtype=np.int64)})
        merged = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        return {key: torch.from_numpy(value).long() if value.dtype != bool else torch.from_numpy(value) for key, value in merged.items()}


class ArcTasksPaired(ArcTasks):
    def __init__(self, *args, partners: str, paired_share: float = 0.25, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        with np.load(partners) as f:
            self.partner_table = f["partner"].astype(np.int64)
        self.paired_share = paired_share

    def episodes(self) -> Dataset:
        if self._train is None:
            if len(self.train_paths) != 1:
                raise ValueError("paired episodes take one train file")
            base = ArcEpisodes(self.train_paths[0], self.pairs, self.tables, self.symmetries, self.seed, self.tasks, self.named[0], self.plain_share, self.scale_max, self.shift)
            self._train = ArcPairedEpisodes(base, self.partner_table, self.paired_share, self.seed)
        return self._train


DATASETS["arc_tasks_paired"] = ArcTasksPaired
