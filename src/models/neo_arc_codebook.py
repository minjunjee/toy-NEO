"""NEO for ARC tasks with a program of codes from a shared codebook. Registered as MODELS["neo_arc_codebook"].

In MODELS["neo_arc"] a task's code is one free vector, so a code serves one task. Here the code a task is executed with is
built from codes that all tasks share, and it is a program: one code for every pass of the executor.

A program (`steps` = L). The flat code of `code_dim` numbers is cut into L parts of `code_dim / L` numbers. The executor
refines its answer in passes as in neo_arc (`loops`), and pass t is conditioned on part t (the last part for later passes).
With L = 1 every pass gets the same code.

A codebook (`codebook` = K > 0). Every part u is replaced by a mix of itself and its nearest code c of a codebook of K
vectors shared by all tasks and all steps: alpha * u + (1 - alpha) * c. alpha is the share of the free vector that is
left. It is 1 until step `anneal[0]` (the plain continuous model), falls linearly to `delta_end` at step `anneal[1]` and
stays there: the model starts as the continuous one and is closed into the codebook slowly. With `delta_end` 0 a task is in
the end executed with codebook codes alone. The gradient reaches u as if it had been passed through (straight-through),
and reaches c with weight 1 - alpha.

Two terms keep u and the codebook together: the codebook term pulls c to u, the commitment term (`commit`) pulls u to c.
Both are means over the numbers of a part, and are returned in the output's `tie` (the method's `tie_weight` scales them).

Devices against a few codes taking everything, as they did in the lab NEO runs on BabyTheorist:
  price      while choosing the nearest code, a code's squared distance is raised by `price` times the mean distance times
             how much more than its even share the code was used lately; the price falls linearly to 0 at step `price_until`;
  revival    every `revive_every` steps a code used less than a twentieth of its even share is put on a part u of the
             current batch (a code is allocated where the codebook does not reach).
The codebook starts on parts of the first batch.

Finer codes (`groups` = G > 1). Every part is cut again into G pieces of `code_dim / (L * G)` numbers and each piece has a
codebook of its own of K codes: a step is then called by G small codes, and a program by L * G of them. A code is smaller
and is used by more tasks. Code indices are global: piece g uses the indices g * K to (g + 1) * K - 1.

With `codebook` 0 the parts are used as they are: a program of continuous codes, the control of the codebook.
The table of neo_arc is not used here (`tasks` must be 0): the code always comes from the pairs.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from core.registry import MODELS
from models.neo_arc import NEOArc, NEOArcOutput


class NEOArcCodebook(NEOArc):
    def __init__(self, *args, steps: int = 1, codebook: int = 0, delta_end: float = 0.0, anneal: tuple[int, int] = (2000, 12000), commit: float = 0.25,
                 groups: int = 1, price: float = 0.0, price_until: int = 8000, revive_every: int = 200, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.table is not None or self.program_length > 1 or self.code_tokens > 1:
            raise ValueError("neo_arc_codebook takes its code from the pairs: tasks 0, program_length 1, code_tokens 1")
        if self.code_dim % (steps * groups):
            raise ValueError("code_dim must be a multiple of steps * groups")
        self.steps, self.size, self.delta_end, self.anneal, self.commit, self.groups = steps, codebook, delta_end, tuple(anneal), commit, groups
        self.price, self.price_until, self.revive_every = price, price_until, revive_every
        piece = self.code_dim // (steps * groups)
        self.book = nn.Embedding(codebook * groups, piece) if codebook else None
        self.register_buffer("at", torch.zeros((), dtype=torch.long))            # the training step, kept so a loaded checkpoint knows its alpha
        self.register_buffer("ready", torch.zeros((), dtype=torch.bool))         # the codebook has been put on data
        self.register_buffer("usage", torch.full((max(codebook * groups, 1),), 1.0 / max(codebook, 1)))
        self.aux: Tensor | None = None
        self.last_indices: Tensor | None = None

    def alpha(self) -> float:
        start, end = self.anneal
        done = min(max((int(self.at) - start) / max(end - start, 1), 0.0), 1.0)
        return 1.0 + done * (self.delta_end - 1.0)

    def pieces(self, parts: Tensor) -> tuple[Tensor, Tensor]:
        """(M,L,d) -> the pieces (G,N,d/G) with N = M*L, and the codebooks (G,K,d/G)."""

        flat = parts.reshape(-1, self.groups, parts.shape[-1] // self.groups).float().transpose(0, 1)
        return flat, self.book.weight.float().view(self.groups, self.size, -1)

    def nearest(self, parts: Tensor) -> Tensor:
        """(M,L,d) -> (M,L*G) global indices of the nearest codes, without the price."""

        flat, book = self.pieces(parts)
        index = torch.cdist(flat, book).argmin(dim=-1) + self.size * torch.arange(self.groups, device=parts.device)[:, None]      # (G,N)
        return index.transpose(0, 1).reshape(len(parts), -1)

    def compose(self, code: Tensor) -> Tensor:
        """(M,D) flat codes -> (M,L,d): the code every step is executed with."""

        parts = code.view(len(code), self.steps, -1).float()
        if self.book is None:
            return parts
        flat, book = self.pieces(parts)                                                      # (G,N,p), (G,K,p)
        groups, count, width = flat.shape
        if self.training and not bool(self.ready):
            with torch.no_grad():
                pick = torch.randint(0, count, (groups, self.size), device=flat.device)
                start = torch.gather(flat.detach(), 1, pick[..., None].expand(-1, -1, width))
                self.book.weight.copy_((start + 0.01 * torch.randn_like(start)).reshape(-1, width))
                self.ready.fill_(True)
        if self.training and self.revive_every and int(self.at) % self.revive_every == 0 and int(self.at) > 0:
            with torch.no_grad():                    # before the codebook enters this step's graph: a code moved later would break the backward pass
                dead = torch.nonzero(self.usage < 0.05 / self.size).flatten()
                if len(dead):
                    pick = torch.randint(0, count, (len(dead),), device=flat.device)
                    self.book.weight[dead] = flat[dead // self.size, pick].detach().to(self.book.weight.dtype)
                    self.usage[dead] = 1.0 / self.size
        book = self.book.weight.float().view(groups, self.size, -1)
        distance = torch.cdist(flat.detach(), book.detach()).pow(2)                          # (G,N,K)
        if self.training and self.price > 0 and int(self.at) < self.price_until:
            share = self.price * (1.0 - int(self.at) / self.price_until)
            distance = distance + share * distance.mean() * (self.usage.view(groups, 1, self.size) * self.size)
        index = distance.argmin(dim=-1)                                                      # (G,N)
        chosen = book[torch.arange(groups, device=flat.device)[:, None], index]              # (G,N,p)
        alpha = self.alpha()
        out = alpha * flat + (1.0 - alpha) * (chosen + flat - flat.detach())
        offset = self.size * torch.arange(groups, device=flat.device)[:, None]
        self.last_indices = (index + offset).transpose(0, 1).reshape(len(code), -1)
        if self.training:
            self.aux = (flat.detach() - chosen).pow(2).mean() + self.commit * (flat - chosen.detach()).pow(2).mean()
            with torch.no_grad():
                counts = torch.bincount((index + offset).flatten(), minlength=self.size * groups).float() / count
                self.usage.mul_(0.99).add_(0.01 * counts)
        return out.transpose(0, 1).reshape(parts.shape)

    def run(self, state: Tensor, code: Tensor, loops: int | None = None) -> list[Tensor]:
        """state (M,L,d), code (M,D) -> logits after each pass; pass t is conditioned on step t of the program."""

        parts = self.compose(code)
        logits, carry = [], None
        for t in range(loops or self.loops):
            if carry is not None:
                carry = carry.detach() if self.loop_detach else carry
                carry = carry if self.carry_gate is None else self.carry_gate * carry
            carry = self.executor(state if carry is None else state + carry, parts[:, min(t, self.steps - 1)].unsqueeze(1))
            logits.append(self.decoder(carry))
        return logits

    def forward(self, batch: dict, step: int = 0) -> NEOArcOutput:
        if self.training:
            self.at.fill_(step)
        self.aux = None
        out = super().forward(batch, step)
        if self.aux is not None:
            out.tie = out.tie + self.aux
        return out


MODELS["neo_arc_codebook"] = NEOArcCodebook
