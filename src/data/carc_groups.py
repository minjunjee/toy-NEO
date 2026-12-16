"""Compositional-ARC pairs with whole grids and other inputs of the same episode. Registered as DATASETS["carc_groups"].

The file is the split's episodes as given (scripts/carc/prepare_carc.py: study_x, study_y (E,12,S,S), query_x (E,10,S,S)). A
sample is one of an episode's three groups of two pairs that show one transformation (whole input, whole output, nothing cut
out) and `supports` other inputs of the same episode, drawn at random from its study and query inputs: what a selector may look
at to tell which object of a grid stays. Batches have the keys of DATASETS["arc_tasks_context"] and `supports` (B,K,S,S).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from core.registry import DATASETS
from data.babytheorist import passthrough
from data.datasets import RepeatedDistributedBatchSampler


class CarcGroupPairs(Dataset):
    def __init__(self, path: str, supports: int, seed: int) -> None:
        with np.load(path) as f:
            self.sx, self.sy, self.qx = f["study_x"], f["study_y"], f["query_x"]
        self.supports, self.seed = supports, seed

    def __len__(self) -> int:
        return len(self.sx)

    def __getitems__(self, indices: list[int]) -> dict:
        rng = np.random.default_rng([self.seed, indices[0], indices[-1], len(indices)])
        n, size = len(indices), self.sx.shape[-1]
        x, y = np.empty((n, 2, size, size), dtype=np.int64), np.empty((n, 2, size, size), dtype=np.int64)
        sup = np.empty((n, self.supports, size, size), dtype=np.int64)
        for row, e in enumerate(indices):
            g = int(rng.integers(0, 3))
            x[row], y[row] = self.sx[e, 2 * g: 2 * g + 2], self.sy[e, 2 * g: 2 * g + 2]
            others = [i for i in range(22) if i not in (2 * g, 2 * g + 1)]
            pick = rng.choice(others, size=self.supports, replace=False)
            sup[row] = np.stack([self.sx[e, i] if i < 12 else self.qx[e, i - 12] for i in pick])
        x = torch.from_numpy(x)
        return {"inputs": x, "outputs": torch.from_numpy(y), "contexts": x, "supports": torch.from_numpy(sup), "mask": torch.ones(n, 2, dtype=torch.bool),
                "task": torch.full((n,), -1, dtype=torch.long), "variant": torch.zeros(n, dtype=torch.long)}


class CarcGroups:
    def __init__(self, train: str, evals: dict[str, str] | None = None, supports: int = 5, seed: int = 0) -> None:
        if not Path(train).exists():
            raise FileNotFoundError(train)
        self.train_path, self.eval_paths, self.supports, self.seed, self.variants = train, dict(evals or {}), supports, seed, 1
        self._train: Dataset | None = None

    @property
    def splits(self) -> tuple[str, ...]:
        return tuple(self.eval_paths)

    def episodes(self) -> Dataset:
        if self._train is None:
            self._train = CarcGroupPairs(self.train_path, self.supports, self.seed)
        return self._train

    def train_loader(self, batch_size: int, steps: int, start_step: int, seed: int, rank: int, world_size: int, num_workers: int, pin_memory: bool) -> DataLoader:
        data = self.episodes()
        sampler = RepeatedDistributedBatchSampler(len(data), batch_size, steps - start_step, seed=seed, rank=rank, world_size=world_size, start_step=start_step)
        return DataLoader(data, batch_sampler=sampler, collate_fn=passthrough, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=num_workers > 0)

    def eval_tasks(self, split: str) -> dict[str, np.ndarray]:
        with np.load(self.eval_paths[split]) as f:
            return {key: f[key] for key in f.files}


DATASETS["carc_groups"] = CarcGroups

class CarcPhasedGroupPairs(CarcGroupPairs):
    """The groups of one phase (`new`: rows of [episode, group]) and, when given, a memory of earlier phases (`replay`), each drawn
    for its share of every batch; a row carries `source` 0 for the phase's own groups and 1 for the memory."""

    def __init__(self, path: str, phase: str, supports: int, seed: int, memory_share: float) -> None:
        super().__init__(path, supports, seed)
        with np.load(phase) as f:
            self.new, self.replay = f["new"], f["replay"]
        self.memory_share = memory_share if len(self.replay) else 0.0

    def __len__(self) -> int:
        return len(self.new) + len(self.replay)

    def __getitems__(self, indices: list[int]) -> dict:
        rng = np.random.default_rng([self.seed, indices[0], indices[-1], len(indices)])
        n, size = len(indices), self.sx.shape[-1]
        old = int(round(n * self.memory_share))
        rows = np.concatenate([self.new[rng.integers(0, len(self.new), size=n - old)], self.replay[rng.integers(0, len(self.replay), size=old)] if old else np.zeros((0, 2), dtype=np.int64)])
        x, y = np.empty((n, 2, size, size), dtype=np.int64), np.empty((n, 2, size, size), dtype=np.int64)
        sup = np.empty((n, self.supports, size, size), dtype=np.int64)
        for row, (e, g) in enumerate(rows):
            x[row], y[row] = self.sx[e, 2 * g: 2 * g + 2], self.sy[e, 2 * g: 2 * g + 2]
            others = [i for i in range(22) if i not in (2 * g, 2 * g + 1)]
            pick = rng.choice(others, size=self.supports, replace=False)
            sup[row] = np.stack([self.sx[e, i] if i < 12 else self.qx[e, i - 12] for i in pick])
        x = torch.from_numpy(x)
        return {"inputs": x, "outputs": torch.from_numpy(y), "contexts": x, "supports": torch.from_numpy(sup), "mask": torch.ones(n, 2, dtype=torch.bool),
                "task": torch.full((n,), -1, dtype=torch.long), "variant": torch.zeros(n, dtype=torch.long),
                "source": torch.from_numpy(np.concatenate([np.zeros(n - old), np.ones(old)]).astype(np.int64))}


class CarcPhasedGroups(CarcGroups):
    """DATASETS["carc_groups_phased"]: Compositional-ARC met in phases by a model that cuts grids itself (scripts/carc/continual_groups.py
    writes the phase files)."""

    def __init__(self, train: str, phase: str, evals: dict[str, str] | None = None, supports: int = 5, seed: int = 0, memory_share: float = 0.5) -> None:
        super().__init__(train, evals, supports, seed)
        if not Path(phase).exists():
            raise FileNotFoundError(phase)
        self.phase, self.memory_share = phase, memory_share

    def episodes(self) -> Dataset:
        if self._train is None:
            self._train = CarcPhasedGroupPairs(self.train_path, self.phase, self.supports, self.seed, self.memory_share)
        return self._train


DATASETS["carc_groups_phased"] = CarcPhasedGroups
