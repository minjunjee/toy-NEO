"""Compositional-ARC episodes as batches of pairs that belong together. Registered as DATASETS["carc_episodes"].

The train file (scripts/carc/prepare_carc.py --episodes) holds, for every episode, its 22 pairs as the model sees them: the
attended object, the output without the objects that stay, the whole input as context. A sample is one episode: `pairs` of its
22 pairs, drawn without replacement in a random order. Nothing in a batch says which pair shows one transformation and which
shows several; what the batch does say is that the pairs come from one episode, so they are explained by the same few rules.

Batches have the keys of DATASETS["arc_tasks_context"]: inputs, outputs, contexts (B,N,S,S), mask, task (-1), variant (0).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from core.registry import DATASETS
from data.babytheorist import passthrough
from data.datasets import RepeatedDistributedBatchSampler


class CarcEpisodePairs(Dataset):
    def __init__(self, path: str, pairs: int, seed: int) -> None:
        with np.load(path) as f:
            self.layers, self.targets, self.contexts = f["layers"], f["targets"], f["contexts"]
        self.pairs, self.seed = min(pairs, self.layers.shape[1]), seed

    def __len__(self) -> int:
        return len(self.layers)

    def __getitems__(self, indices: list[int]) -> dict:
        rng = np.random.default_rng([self.seed, indices[0], indices[-1], len(indices)])
        rows = np.asarray(indices)[:, None]
        pick = np.stack([rng.permutation(self.layers.shape[1])[: self.pairs] for _ in indices])
        n = len(indices)
        return {"inputs": torch.from_numpy(self.layers[rows, pick]).long(), "outputs": torch.from_numpy(self.targets[rows, pick]).long(),
                "contexts": torch.from_numpy(self.contexts[rows, pick]).long(), "mask": torch.ones(n, self.pairs, dtype=torch.bool),
                "task": torch.full((n,), -1, dtype=torch.long), "variant": torch.zeros(n, dtype=torch.long)}


class CarcEpisodes:
    def __init__(self, train: str, evals: dict[str, str] | None = None, pairs: int = 12, seed: int = 0) -> None:
        if not Path(train).exists():
            raise FileNotFoundError(train)
        self.train_path, self.eval_paths, self.pairs, self.seed = train, dict(evals or {}), pairs, seed
        self.variants = 1
        self._train: Dataset | None = None

    @property
    def splits(self) -> tuple[str, ...]:
        return tuple(self.eval_paths)

    def episodes(self) -> Dataset:
        if self._train is None:
            self._train = CarcEpisodePairs(self.train_path, self.pairs, self.seed)
        return self._train

    def train_loader(self, batch_size: int, steps: int, start_step: int, seed: int, rank: int, world_size: int, num_workers: int, pin_memory: bool) -> DataLoader:
        data = self.episodes()
        sampler = RepeatedDistributedBatchSampler(len(data), batch_size, steps - start_step, seed=seed, rank=rank, world_size=world_size, start_step=start_step)
        return DataLoader(data, batch_sampler=sampler, collate_fn=passthrough, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=num_workers > 0)

    def eval_tasks(self, split: str) -> dict[str, np.ndarray]:
        with np.load(self.eval_paths[split]) as f:
            return {key: f[key] for key in f.files}


DATASETS["carc_episodes"] = CarcEpisodes
