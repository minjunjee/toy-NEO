"""ARC episodes that also carry a step of the solution process. Registered as DATASETS["arc_tasks_process"].

The train file (scripts/arc/trace_programs.py) holds, for every example, an intermediate grid of the task's re-ARC program:
the most complete partial answer the program builds before its output, or nothing (`has_middle` false). Episodes are drawn as
in DATASETS["arc_tasks"], and the intermediate grid of every pair is seen through the same view as its input and output.
Batches carry `middles` (B, N, S, S) and `has_middle` (B, N). No enlargement or shift (the proxy runs use neither).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from core.registry import DATASETS
from data.arc_tasks import PAD, ArcEpisodes, ArcTasks, transform


class ArcProcessEpisodes(ArcEpisodes):
    def __init__(self, path: str, pairs: int, tables: np.ndarray, symmetries: int, seed: int, tasks: int | None = None, named: bool = True,
                 plain_share: float = 0.0, scale_max: int = 1, shift: bool = False) -> None:
        super().__init__(path, pairs, tables, symmetries, seed, tasks, named, plain_share, scale_max, shift)
        with np.load(path) as f:
            keep = np.ones(len(f["task"]), dtype=bool) if tasks is None else f["task"] < tasks
            if "middles" in f.files:
                self.middles, self.has_middle = f["middles"][keep], f["has_middle"][keep]
            else:                                    # a file without the process (e.g. a test file): no example has a middle grid
                self.middles = np.full_like(self.inputs, PAD)
                self.has_middle = np.zeros(len(self.inputs), dtype=bool)
        # the shape of every middle grid, read off its pad cells
        filled = self.middles != PAD
        self.middle_shapes = np.stack([filled.any(axis=2).sum(axis=1), filled.any(axis=1).sum(axis=1)], axis=1)

    def rows(self, indices, rng: np.random.Generator) -> dict:
        n, k, size = len(indices), self.pairs, self.size
        grids = np.full((n, k, 3, size, size), PAD, dtype=np.uint8)
        mask = np.zeros((n, k), dtype=bool)
        has = np.zeros((n, k), dtype=bool)
        variant = rng.integers(0, self.variants, size=n)
        for row, index in enumerate(indices):
            members = self.members[self.task[index]]
            others = rng.choice(len(members) - 1, size=min(k - 1, len(members) - 1), replace=False)
            others = members[others + (others >= self.place[index])]
            symmetry, table = int(variant[row] % self.symmetries), self.tables[variant[row] // self.symmetries]
            for slot, example in enumerate([index, *others]):
                h_in, w_in, h_out, w_out = (int(v) for v in self.shapes[example])
                grids[row, slot, 0] = transform(self.inputs[example], h_in, w_in, symmetry, table, size)
                grids[row, slot, 1] = transform(self.outputs[example], h_out, w_out, symmetry, table, size)
                if self.has_middle[example]:
                    h_m, w_m = (int(v) for v in self.middle_shapes[example])
                    grids[row, slot, 2] = transform(self.middles[example], h_m, w_m, symmetry, table, size)
                    has[row, slot] = True
                mask[row, slot] = True
        task = self.task[np.asarray(indices)] if self.named else np.full(n, -1, dtype=np.int64)
        return {"inputs": grids[:, :, 0], "outputs": grids[:, :, 1], "middles": grids[:, :, 2], "has_middle": has, "mask": mask, "task": task, "variant": variant}


class ArcTasksProcess(ArcTasks):
    def episodes(self) -> Dataset:
        if self._train is None:
            if len(self.train_paths) != 1:
                raise ValueError("process episodes take one train file")
            self._train = ArcProcessEpisodes(self.train_paths[0], self.pairs, self.tables, self.symmetries, self.seed, self.tasks, self.named[0],
                                             self.plain_share, self.scale_max, self.shift)
        return self._train


DATASETS["arc_tasks_process"] = ArcTasksProcess
