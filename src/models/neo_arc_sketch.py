"""NEO for ARC whose code is built from named parts the teacher gives. Registered as MODELS["neo_arc_sketch"].

MODELS["neo_arc_taught"] made the code predict which primitive families a task's re-ARC program uses, and the code learned
to name its task and the labels from the name: the prediction was met, the code did not change kind. Here the labels are
not a target to predict but the material of the code, as policy sketches do (one shared module per named subtask). Every
family owns a vector shared by all tasks. The code the executor gets is

    code_exec = code + scale * (sum of the family vectors, weighted by the family probabilities) / (sum of the probabilities)

where the family probabilities are read off the programmer's code by the head (sigmoid). With teacher forcing, `forced`
of the training episodes of labelled tasks use the task's true families instead. A family vector is then trained by every
task that uses the family, and a new task whose families the programmer recognises gets their vectors for free. The
programmer still learns to predict the families (the loss of neo_arc_taught), so that it can build the code where no
teacher is: on new tasks, at answering time, the probabilities always come from the head.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from core.registry import MODELS
from models.neo_arc import NEOArcOutput
from models.neo_arc_taught import NEOArcTaught


class NEOArcSketch(NEOArcTaught):
    def __init__(self, *args, forced: float = 0.5, sketch_scale: float = 1.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        part = self.code_dim // self.steps
        if self.steps != 1 or self.book is not None:
            raise ValueError("neo_arc_sketch takes one free code (steps 1, codebook 0)")
        self.family = nn.Parameter(torch.randn(self.labels.shape[1], part))
        self.forced, self.sketch_scale = forced, sketch_scale
        self._forced_rows: Tensor | None = None
        self._forced_mask: Tensor | None = None

    def compose(self, code: Tensor) -> Tensor:
        flat = code.float()
        probs = torch.sigmoid(self.teach_head(flat))
        if self.training and self._forced_rows is not None and len(self._forced_rows) == len(flat):
            probs = torch.where(self._forced_mask[:, None], self._forced_rows, probs)
        sketch = probs @ self.family.float() / probs.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return super().compose(flat + self.sketch_scale * sketch)

    def forward(self, batch: dict, step: int = 0) -> NEOArcOutput:
        self._forced_rows = self._forced_mask = None
        if self.training:
            task = batch["task"]
            b, n = batch["inputs"].shape[:2]
            known = (task >= 0) & (task < len(self.labels))
            pick = known & (torch.rand(b, device=task.device) < self.forced)
            self._forced_rows = self.labels[task.clamp(min=0, max=len(self.labels) - 1)].repeat_interleave(n, dim=0)
            self._forced_mask = pick.repeat_interleave(n)
        out = super().forward(batch, step)
        self._forced_rows = self._forced_mask = None
        return out


MODELS["neo_arc_sketch"] = NEOArcSketch
