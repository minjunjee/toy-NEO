"""Training of MODELS["neo_arc_em"]. Registered as METHODS["neo_arc_em"].

The loss is the cell cross-entropy of the pairs the executor is trained on (episodes of one operation with the code the E step
chose, whole tasks whose program was verified by execution; the model marks them in `valid`) plus `tie_weight` times the
programmer's loss of naming the chosen codes. The programmer has its own learning rate scale (`programmer_lr_scale`, 0.25 in the
grid world's best run): it follows the assignment, it does not lead it. A batch in which the executor has nothing to learn
from gives the programmer's loss alone.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from core.registry import METHODS
from data.arc_tasks import PAD
from methods.base import TrainingStep, unwrap_model
from methods.neo_arc import NEOArcMethod


class NEOArcEMMethod(NEOArcMethod):
    def __init__(self, *args, programmer_lr_scale: float = 0.25, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.programmer_lr_scale = programmer_lr_scale

    def build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        programmer = [p for name, p in named if "programmer." in name]
        rest = [p for name, p in named if "programmer." not in name]
        groups = [{"params": rest, "lr": self.lr, "weight_decay": self.weight_decay},
                  {"params": programmer, "lr": self.lr * self.programmer_lr_scale, "weight_decay": self.weight_decay}]
        return torch.optim.AdamW(groups, lr=self.lr, weight_decay=self.weight_decay)

    def compute_loss(self, model: nn.Module, batch: dict, step: int) -> TrainingStep:
        out = model(batch, step)
        valid = out.valid
        targets = out.targets[valid]
        logits = out.logits_by_loop[-1][valid].float()
        if len(targets):
            weight = torch.where(targets.eq(PAD), self.pad_weight, 1.0).flatten(1)
            cell = F.cross_entropy(logits.flatten(0, 2), targets.flatten(), reduction="none").view(len(targets), -1)
            cells = ((cell * weight).sum(dim=1) / weight.sum(dim=1)).mean()
        else:
            cells = out.tie.new_zeros(())
        total = cells + self.tie_weight * out.tie
        with torch.no_grad():
            right = logits.argmax(dim=-1).eq(targets)
            metrics = {"loss": total, "cell_loss": cells, "tie": out.tie, "code_norm": out.code_norm,
                       "grid_acc": right.flatten(1).all(dim=1).float().mean() if len(targets) else cells,
                       "trained_share": valid.float().mean(), **unwrap_model(model).last}
        return TrainingStep(total, metrics)


METHODS["neo_arc_em"] = NEOArcEMMethod
