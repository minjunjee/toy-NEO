"""Pairs whose transformations are named. Registered as DATASETS["named_programs"].

The train file holds inputs, outputs (N,S,S) and program (N,3): the indices of the transformations applied in order, -1 past the
end (scripts/cogitao/prepare_cogitao.py). A batch is `batch_size` pairs, each an episode of one pair, with the keys of
DATASETS["arc_tasks_context"] (the context of a pair is its own input) and `program` (B,1,3).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from core.registry import DATASETS
from data.babytheorist import passthrough
from data.datasets import RepeatedDistributedBatchSampler


class NamedPairs(Dataset):
    def __init__(self, path: str) -> None:
        with np.load(path) as f:
            self.inputs, self.outputs, self.program = f["inputs"], f["outputs"], f["program"]

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitems__(self, indices: list[int]) -> dict:
        rows = np.asarray(indices)
        x = torch.from_numpy(self.inputs[rows]).long()[:, None]
        return {"inputs": x, "outputs": torch.from_numpy(self.outputs[rows]).long()[:, None], "contexts": x,
                "program": torch.from_numpy(self.program[rows]).long()[:, None], "mask": torch.ones(len(rows), 1, dtype=torch.bool),
                "task": torch.full((len(rows),), -1, dtype=torch.long), "variant": torch.zeros(len(rows), dtype=torch.long)}


class NamedPrograms:
    def __init__(self, train: str, evals: dict[str, str] | None = None, seed: int = 0) -> None:
        if not Path(train).exists():
            raise FileNotFoundError(train)
        self.train_path, self.eval_paths, self.seed, self.variants = train, dict(evals or {}), seed, 1
        self._train: Dataset | None = None

    @property
    def splits(self) -> tuple[str, ...]:
        return tuple(self.eval_paths)

    def episodes(self) -> Dataset:
        if self._train is None:
            self._train = NamedPairs(self.train_path)
        return self._train

    def train_loader(self, batch_size: int, steps: int, start_step: int, seed: int, rank: int, world_size: int, num_workers: int, pin_memory: bool) -> DataLoader:
        data = self.episodes()
        sampler = RepeatedDistributedBatchSampler(len(data), batch_size, steps - start_step, seed=seed, rank=rank, world_size=world_size, start_step=start_step)
        return DataLoader(data, batch_sampler=sampler, collate_fn=passthrough, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=num_workers > 0)

    def eval_tasks(self, split: str) -> dict[str, np.ndarray]:
        with np.load(self.eval_paths[split]) as f:
            return {key: f[key] for key in f.files}


DATASETS["named_programs"] = NamedPrograms
