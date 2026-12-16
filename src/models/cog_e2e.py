"""An end-to-end baseline for COGITAO's named compositions. Registered as MODELS["cog_e2e"].

The input grid and the names of the transformations in order (`program`, -1 past the end) go into one pass of the same AdaLN
transformer the NEO executor uses; the condition is the three slots' name embeddings, each with its slot embedding, joined into
one vector. The output is the final grid. There is no codebook, no choice of codes and no rollout through decoded grids: the
layers that NEO splits into an executor and a programmer are one deeper executor here, so the parameter count can match NEO's.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from core.registry import DECODERS, ENCODERS, EXECUTORS, MODELS, build
from models.neo_arc import NEOArcOutput


class CogE2E(nn.Module):
    def __init__(self, encoder: dict, decoder: dict, executor: dict, names: int, slots: int = 3, name_dim: int = 32) -> None:
        super().__init__()
        self.encoder = build(ENCODERS, encoder)
        self.decoder = build(DECODERS, decoder)
        self.executor = build(EXECUTORS, executor)
        self.names, self.slots = names, slots
        self.name = nn.Embedding(names + 1, name_dim)                       # names; the last row is an empty slot
        self.slot = nn.Parameter(torch.randn(slots, name_dim) * 0.02)
        self.last: dict = {}

    def predict(self, grid: Tensor, program: Tensor) -> Tensor:
        """(M,S,S) grids, (M,slots) name indices with -1 past the end -> logits of the final grid (M,S,S,V)."""
        idx = program.masked_fill(program < 0, self.names)
        cond = (self.name(idx) + self.slot).flatten(1)
        return self.decoder(self.executor(self.encoder(grid), cond[:, None]))

    def forward(self, batch: dict, step: int = 0) -> NEOArcOutput:
        x, y, program = batch["inputs"].flatten(0, 1), batch["outputs"].flatten(0, 1), batch["program"].flatten(0, 1)
        logits = self.predict(x, program)
        rows = len(x)
        zero = logits.new_zeros(())
        return NEOArcOutput([logits], y, torch.zeros(rows, dtype=torch.bool, device=x.device), zero, zero, torch.ones(rows, dtype=torch.bool, device=x.device))


MODELS["cog_e2e"] = CogE2E
