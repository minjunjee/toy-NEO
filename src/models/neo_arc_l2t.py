"""NEO for ARC as Learning to Theorize builds it: a pair is explained by a program of codes, one code per step. Registered as
MODELS["neo_arc_l2t"].

The models before this one gave a whole task one code (MODELS["neo_arc"] and its descendants): the Cont-Mono and Cont-Mono-Opt
baselines of the paper. Here, as in the paper's NEO, the program is built step by step. At every step the programmer reads the
current state and the target state of each pair and proposes an operation; the proposals of the task's other pairs are averaged
(a program is shared by the pairs of a task, and a pair is predicted from the others); the codebook turns it into a code
(models/neo_arc_codebook.py: continuous at first, closed into the codebook from `anneal[0]` to `anneal[1]`); the executor applies
that code to the current state. After every step the decoder draws a grid. Up to `steps` steps are taken and the explanation
length is chosen per task as in the paper: the length whose loss times `mdl`^length is smallest, and the shortest length that
reproduces every pair of the task when there is one. Only the chosen length is supervised.

Differences from the paper's draft, chosen for ARC: states are grid tokens (a cell per token, 2D rotary positions in the
transformers) and not a variational latent; the programmer is a transformer over the current and target grids cell by cell, not an
MLP on flattened latents; the executor is a code-conditioned transformer applied once per step with shared weights (a looped
block); every encoding adds the task's input as context (an embedding of the input cell at the same place, started at zero),
because a step of an ARC program often reads the input as well as the grid the last step made (a batch may give `contexts`, as
one-step pairs of a solution program do; otherwise the pair's own input is the context); the state encoder may see objects
(components/object_encoder.py). A grounding term pulls every step's state towards the encoding of the grid it decodes to, so that
a step leaves a state the next step can read as a grid; the paper calls this transition consistency.

With `reencode` (off by default) nothing but a grid passes from one step to the next: the state a step leaves is decoded, the
most likely grid is encoded again, and the next step starts from that encoding (as models/neo.py does with reencode_hard). The
gradient reaches the earlier steps through the expected embedding of the decoded cells (straight through). A step can then leave
no continuous note for the next one; what it hands on has to be a grid.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from core.registry import MODELS
from models.neo_arc import NEOArcOutput
from models.neo_arc_codebook import NEOArcCodebook


class NEOArcL2T(NEOArcCodebook):
    def __init__(self, *args, steps: int = 4, mdl: float = 0.95, grounding: float = 0.1, explore: float = 0.0,
                 one_step_sources: list[int] | None = None, reencode: bool = False, **kwargs) -> None:
        kwargs.pop("loops", None)
        super().__init__(*args, steps=1, loops=1, **kwargs)
        self.max_steps, self.mdl, self.grounding = steps, mdl, grounding
        # `mdl` multiplies the loss once per step: below 1 a longer program wins ties (the paper's 0.95), above 1 a shorter one.
        # Only the chosen length is supervised, so a length never chosen is never trained: with `explore` a task's length is
        # drawn at random that often in training. Episodes of the train files in `one_step_sources` show a single operation
        # (one statement of a solution program) and are explained by exactly one code.
        self.explore, self.one_step_sources, self.reencode = explore, list(one_step_sources or []), reencode
        dim = self.encoder.embedding.embedding_dim
        self.context = nn.Embedding(11, dim)
        nn.init.zeros_(self.context.weight)
        self.last_lengths: Tensor | None = None

    def with_context(self, state: Tensor, context: Tensor) -> Tensor:
        return state + self.context(context.reshape(context.shape[0], -1)).to(state.dtype)

    def proposals(self, current: Tensor, target: Tensor, context: Tensor) -> Tensor:
        """(M,L,d) current and target states, (M,S,S) contexts -> (M,D) proposed operations."""
        return self.programmer(self.with_context(current.detach(), context), self.with_context(target, context)).flatten(1).float()

    def step(self, current: Tensor, code: Tensor, context: Tensor) -> Tensor:
        """(M,L,d) state, (M,D) operation, contexts -> the next state."""
        parts = self.compose(code)                                         # (M,1,d): quantized
        return self.executor(self.with_context(current, context), parts)

    def through_grid(self, logits: Tensor) -> Tensor:
        """Logits of a step (M,S,S,V) -> the encoding of the grid they decode to, with a straight-through gradient."""
        clean = self.encoder(logits.argmax(dim=-1))
        soft = (torch.softmax(logits.float(), dim=-1) @ self.encoder.embedding.weight.float()).flatten(1, 2)
        return clean.detach() + (soft - soft.detach()).to(clean.dtype)

    def forward(self, batch: dict, step: int = 0) -> NEOArcOutput:
        if self.training:
            self.at.fill_(step)
        self.aux = None
        x, y = batch["inputs"], batch["outputs"]                          # (B,N,S,S)
        b, n = x.shape[:2]
        mask = batch.get("mask")
        there = torch.ones(b, n, device=x.device) if mask is None else mask.float()
        flat_x, flat_y = x.flatten(0, 1), y.flatten(0, 1)
        context = batch["contexts"].flatten(0, 1) if "contexts" in batch else flat_x            # the task's input
        current = self.encoder(flat_x)
        target = self.encoder(flat_y)
        count = there.sum(dim=1, keepdim=True)
        logits_by_step, states, aux_terms = [], [], []
        for _ in range(self.max_steps):
            own = self.proposals(current, target, context).view(b, n, -1) * there[..., None]
            code = (own.sum(dim=1, keepdim=True) - own) / (count - 1).clamp(min=1)[..., None]      # the other pairs' mean
            current = self.step(current, code.flatten(0, 1), context)
            if self.aux is not None:
                aux_terms.append(self.aux)
            logits = self.decoder(current)
            logits_by_step.append(logits)
            states.append(current)
            if self.reencode:
                current = self.through_grid(logits)
        # explanation length per task
        valid = there.flatten().bool()
        with torch.no_grad():
            per_pair = torch.stack([F.cross_entropy(lg.float().flatten(1, 2).transpose(1, 2), flat_y.flatten(1), reduction="none").mean(dim=1)
                                    for lg in logits_by_step], dim=1)                          # (M,T)
            per_task = (per_pair.view(b, n, -1) * there[..., None]).sum(dim=1)                  # (B,T)
            weights = self.mdl ** torch.arange(1, self.max_steps + 1, device=x.device, dtype=per_task.dtype)
            length = (per_task * weights).argmin(dim=1)                                         # (B,) index of the chosen length
            exact = torch.stack([(lg.argmax(dim=-1) == flat_y).flatten(1).all(dim=1).view(b, n).logical_or(~there.bool()).all(dim=1)
                                 for lg in logits_by_step], dim=1)                              # (B,T)
            for t in range(self.max_steps - 1, -1, -1):                                         # the shortest exact length wins
                length = torch.where(exact[:, t], torch.full_like(length, t), length)
            if self.training and self.explore > 0:
                random = torch.rand(b, device=x.device) < self.explore
                length = torch.where(random, torch.randint(0, self.max_steps, (b,), device=x.device), length)
            if self.one_step_sources and "source" in batch:
                single = torch.isin(batch["source"], torch.tensor(self.one_step_sources, device=x.device))
                length = torch.where(single, torch.zeros_like(length), length)
        self.last_lengths = length + 1
        pick = length.repeat_interleave(n)                                                     # (M,)
        stacked = torch.stack(logits_by_step, dim=1)                                           # (M,T,S,S,V)
        chosen = stacked[torch.arange(len(pick), device=x.device), pick]
        tie = torch.zeros((), device=x.device)
        if self.training and self.grounding > 0:
            with torch.no_grad():
                grounded = [self.encoder(lg.argmax(dim=-1)) for lg in logits_by_step]
            ground = torch.stack([(s.float() - g.float()).pow(2).mean(dim=(1, 2)) for s, g in zip(states, grounded)], dim=1)   # (M,T)
            upto = (torch.arange(self.max_steps, device=x.device)[None] <= pick[:, None]).float()
            tie = tie + self.grounding * ((ground * upto).sum(dim=1) / upto.sum(dim=1))[valid].mean()
        if aux_terms:
            tie = tie + torch.stack(aux_terms).mean()
        code_norm = code.detach().norm(dim=-1).mean()
        return NEOArcOutput([chosen], flat_y, torch.zeros(len(flat_y), dtype=torch.bool, device=x.device), tie, code_norm, valid)


MODELS["neo_arc_l2t"] = NEOArcL2T
