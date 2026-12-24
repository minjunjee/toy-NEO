"""NEO for ARC with a teacher that says what each training task is made of. Registered as MODELS["neo_arc_taught"].

The model is MODELS["neo_arc_codebook"] unchanged (with `codebook` 0 it is the plain continuous model). Training adds one
signal beyond the output grids: for an episode of a training task, the mean of the programmer's codes of its pairs must tell
which primitive families the task's program uses (scripts/arc/primitive_labels.py, from the re-ARC programs). A linear head
reads the code and a binary cross-entropy compares it with the task's labels. Two tasks that use the same family are then
pushed to put the same direction in their codes, so a code has to say what a task is made of, not only which task it is.

The term is added to the output's `tie`, scaled by `teach_weight`. Episodes of tasks without labels (task index -1, or a
file whose tasks were not labelled) take no part in it. Nothing changes when the model answers: the head is not used.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from core.registry import MODELS
from models.neo_arc import NEOArcOutput
from models.neo_arc_codebook import NEOArcCodebook


class NEOArcTaught(NEOArcCodebook):
    def __init__(self, *args, teach: str, teach_weight: float = 1.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        with np.load(teach) as f:
            labels = torch.from_numpy(f["labels"].astype(np.float32))
        self.register_buffer("labels", labels)
        self.teach_weight = teach_weight
        self.teach_head = nn.Linear(self.code_dim, labels.shape[1])
        self._read = None
        self.programmer.register_forward_hook(lambda module, inputs, output: setattr(self, "_read", output))
        self.last_teach = torch.zeros(())

    def forward(self, batch: dict, step: int = 0) -> NEOArcOutput:
        self._read = None
        out = super().forward(batch, step)
        if not self.training or self._read is None:
            return out
        x = batch["inputs"]
        b, n = x.shape[:2]
        own = self._read.flatten(1).float().view(b, n, -1)
        mask = batch.get("mask")
        there = torch.ones(b, n, 1, device=x.device) if mask is None else mask.float()[..., None]
        code = (own * there).sum(dim=1) / there.sum(dim=1).clamp(min=1)
        task = batch["task"]
        known = (task >= 0) & (task < len(self.labels))
        if known.any():
            logits = self.teach_head(code[known])
            loss = F.binary_cross_entropy_with_logits(logits, self.labels[task[known]])
            self.last_teach = loss.detach()
            out.tie = out.tie + self.teach_weight * loss
        return out


MODELS["neo_arc_taught"] = NEOArcTaught
