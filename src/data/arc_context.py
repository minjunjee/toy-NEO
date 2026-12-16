"""ARC episodes whose pairs carry a context grid. Registered as DATASETS["arc_tasks_context"].

As DATASETS["arc_tasks"], for train files that hold `contexts` (N, S, S) and `context_shapes` (N, 2) next to the pairs
(scripts/arc/trace_steps.py --context: the task's input of every one-step pair). The context of a pair is seen through the
same symmetry and colour permutation as its input and output. Batches carry `contexts` (B, N, S, S). No enlargement.
With `shift` (off by default) every pair is moved to a random place on the canvas, its input, output and context together, so
that a cell of the context stays under the same cell of the grids; a quarter of the episodes are left where they are.
A file without contexts gives every pair its own input as context.
"""

from __future__ import annotations

import numpy as np
from torch.utils.data import Dataset

from core.registry import DATASETS
from data.arc_tasks import PAD, ArcEpisodes, ArcMixedEpisodes, ArcTasks, transform


class ArcContextEpisodes(ArcEpisodes):
    def __init__(self, path: str, pairs: int, tables: np.ndarray, symmetries: int, seed: int, tasks: int | None = None, named: bool = True,
                 plain_share: float = 0.0, scale_max: int = 1, shift: bool = False) -> None:
        super().__init__(path, pairs, tables, symmetries, seed, tasks, named, plain_share, 1, False)
        self.move = shift
        with np.load(path) as f:
            keep = f["task"] < tasks if tasks is not None else np.ones(len(f["task"]), dtype=bool)
            if "contexts" in f.files:
                self.contexts, self.context_shapes = f["contexts"][keep], f["context_shapes"][keep]
            else:                                  # whole-task pairs: the pair's own input is its context
                self.contexts = self.inputs
                self.context_shapes = self.shapes[:, :2]

    def rows(self, indices, rng: np.random.Generator) -> dict:
        n, k, size = len(indices), self.pairs, self.size
        grids = np.full((n, k, 3, size, size), PAD, dtype=np.uint8)
        mask = np.zeros((n, k), dtype=bool)
        variant = rng.integers(0, self.variants, size=n)
        for row, index in enumerate(indices):
            members = self.members[self.task[index]]
            others = rng.choice(len(members) - 1, size=min(k - 1, len(members) - 1), replace=False)
            others = members[others + (others >= self.place[index])]
            symmetry, table = int(variant[row] % self.symmetries), self.tables[variant[row] // self.symmetries]
            moved = self.move and rng.random() >= 0.25
            for slot, example in enumerate([index, *others]):
                h_in, w_in, h_out, w_out = (int(v) for v in self.shapes[example])
                h_c, w_c = (int(v) for v in self.context_shapes[example])
                offset = (0, 0)
                if moved:
                    tall, wide = max(h_in, h_out, h_c), max(w_in, w_out, w_c)
                    if symmetry % 2:
                        tall, wide = wide, tall
                    offset = (int(rng.integers(0, size - tall + 1)), int(rng.integers(0, size - wide + 1)))
                grids[row, slot, 0] = transform(self.inputs[example], h_in, w_in, symmetry, table, size, 1, offset)
                grids[row, slot, 1] = transform(self.outputs[example], h_out, w_out, symmetry, table, size, 1, offset)
                if h_c:
                    grids[row, slot, 2] = transform(self.contexts[example], h_c, w_c, symmetry, table, size, 1, offset)
                mask[row, slot] = True
        task = self.task[np.asarray(indices)] if self.named else np.full(n, -1, dtype=np.int64)
        return {"inputs": grids[:, :, 0], "outputs": grids[:, :, 1], "contexts": grids[:, :, 2], "mask": mask, "task": task, "variant": variant}


class ArcTasksContext(ArcTasks):
    def episodes(self) -> Dataset:
        if self._train is None:
            sources = [ArcContextEpisodes(path, self.pairs, self.tables, self.symmetries, self.seed, self.tasks, named, self.plain_share, 1, self.shift)
                       for path, named in zip(self.train_paths, self.named)]
            self._train = sources[0] if len(sources) == 1 else ArcMixedEpisodes(sources, self.shares or [1 / len(sources)] * len(sources), self.seed)
        return self._train


DATASETS["arc_tasks_context"] = ArcTasksContext
