"""Training of NEO for ARC with a step of the solution process shown. Registered as METHODS["neo_arc_process"].

As METHODS["neo_arc"], except for the first pass of the executor: where a pair has an intermediate grid of its task's program
(DATASETS["arc_tasks_process"]), the first pass is trained to produce that grid instead of the output, with weight
`process_weight`; the later passes are trained to the output as before. The executor then has to go to the answer through
the step the program goes through, the step a teacher would show. Answering is unchanged: the last pass gives the answer.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from core.registry import METHODS
from data.arc_tasks import PAD
from methods.base import TrainingStep
from methods.neo_arc import NEOArcMethod


class NEOArcProcessMethod(NEOArcMethod):
    def __init__(self, *args, process_weight: float = 1.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.process_weight = process_weight

    def compute_loss(self, model: nn.Module, batch: dict, step: int) -> TrainingStep:
        out = model(batch, step)
        valid = out.valid
        targets = out.targets[valid]
        middles = batch["middles"].flatten(0, 1)[valid]
        has = batch["has_middle"].flatten()[valid].bool()
        passes = len(out.logits_by_loop)
        per_pass = []
        for p, logits in enumerate(out.logits_by_loop):
            target = targets
            if p == 0 and passes > 1 and has.any():
                target = targets.clone()
                target[has] = middles[has]
            weight = torch.where(target.eq(PAD), self.pad_weight, 1.0).flatten(1)
            cell = F.cross_entropy(logits[valid].float().flatten(0, 2), target.flatten(), reduction="none").view(len(target), -1)
            loss = (cell * weight).sum(dim=1) / weight.sum(dim=1)
            if p == 0 and passes > 1:
                loss = torch.where(has, self.process_weight * loss, loss)
            per_pass.append(loss.mean())
        cells = sum(per_pass) / len(per_pass)
        total = cells + self.tie_weight * out.tie
        with torch.no_grad():
            exact = out.logits_by_loop[-1][valid].argmax(dim=-1).eq(targets).flatten(1).all(dim=1).float()
            metrics = {"loss": total, "cell_loss": cells, "tie": out.tie, "grid_acc": exact.mean()}
            if passes > 1 and has.any():
                first = out.logits_by_loop[0][valid].argmax(dim=-1)
                metrics["middle_acc"] = first[has].eq(middles[has]).flatten(1).all(dim=1).float().mean()
        return TrainingStep(total, metrics)


METHODS["neo_arc_process"] = NEOArcProcessMethod
