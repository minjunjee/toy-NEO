"""A state encoder that sees objects. Registered as ENCODERS["object_token_embed"].

ENCODERS["token_embed"] gives every cell the embedding of its colour and nothing else, so the same operation on two objects
in different places, of different sizes, is a different computation for the executor. Here every cell also gets where it
is inside the objects it belongs to, for two kinds of object:

  a region:  the cells of one colour connected through their four sides (the padding is a colour of its own);
  a shape:   the cells of any colour but 0 and the padding connected through sides and corners.

For each kind and each cell: the log of the object's size, its height and width over the canvas side, the cell's row and
column inside the object's bounding box (0 at the top or left, 1 at the bottom or right), and whether the cell is on the
box's edge. These 12 numbers go through a linear map, started at zero so that the encoder starts as token_embed, and are
added to the colour embedding. Objects are found by spreading the smallest cell index over connected cells, as many rounds
as the canvas has rows and columns together: exact for objects that are not long winding paths.

A colour distribution (a float grid) is embedded softly as in token_embed, without object features.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from components.encoders import TokenEmbedEncoder
from core.registry import ENCODERS

PAD = 10


def _components(grid: Tensor, connect: Tensor, diagonal: bool) -> Tensor:
    """(B,H,W) colours, (B,H,W) cells that take part -> (B,H,W) label: the smallest flat index of the cell's object; -1 elsewhere."""
    b, h, w = grid.shape
    big = h * w
    label = torch.arange(big, device=grid.device).view(1, h, w).expand(b, h, w).clone()
    label = torch.where(connect, label, torch.full_like(label, big))
    shifts = [(0, 1), (0, -1), (1, 0), (-1, 0)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if diagonal else [])
    padded_grid = F.pad(grid, (1, 1, 1, 1), value=-1)
    padded_on = F.pad(connect, (1, 1, 1, 1), value=False)
    for round_index in range(h + w):
        padded = F.pad(label, (1, 1, 1, 1), value=big)
        best = label
        for dy, dx in shifts:
            other = padded[:, 1 + dy: 1 + dy + h, 1 + dx: 1 + dx + w]
            on = padded_on[:, 1 + dy: 1 + dy + h, 1 + dx: 1 + dx + w] & connect
            if not diagonal:
                on = on & (padded_grid[:, 1 + dy: 1 + dy + h, 1 + dx: 1 + dx + w] == grid)
            best = torch.where(on & (other < best), other, best)
        if round_index % 4 == 3 and torch.equal(best, label):      # looked at every fourth round only: each look makes the GPU wait
            break
        label = best
    return torch.where(connect, label, torch.full_like(label, -1))


def _features(label: Tensor, side: int) -> Tensor:
    """(B,H,W) labels (-1 for no object) -> (B,H,W,6) object features of every cell, zeros where there is no object."""
    b, h, w = label.shape
    flat = label.view(b, -1)
    on = flat >= 0
    idx = flat.clamp(min=0)
    rows = torch.arange(h, device=label.device).view(1, h, 1).expand(b, h, w).reshape(b, -1)
    cols = torch.arange(w, device=label.device).view(1, 1, w).expand(b, h, w).reshape(b, -1)
    n = h * w
    size = torch.zeros(b, n, device=label.device).scatter_add_(1, idx, on.float())
    lo_r = torch.full((b, n), n, device=label.device, dtype=torch.long).scatter_reduce(1, idx, torch.where(on, rows, n), "amin")
    hi_r = torch.full((b, n), -1, device=label.device, dtype=torch.long).scatter_reduce(1, idx, torch.where(on, rows, -1), "amax")
    lo_c = torch.full((b, n), n, device=label.device, dtype=torch.long).scatter_reduce(1, idx, torch.where(on, cols, n), "amin")
    hi_c = torch.full((b, n), -1, device=label.device, dtype=torch.long).scatter_reduce(1, idx, torch.where(on, cols, -1), "amax")
    g = lambda t: t.gather(1, idx)  # noqa: E731
    r0, r1, c0, c1 = g(lo_r), g(hi_r), g(lo_c), g(hi_c)
    height, width = (r1 - r0 + 1).float(), (c1 - c0 + 1).float()
    rel_r = (rows - r0).float() / (height - 1).clamp(min=1)
    rel_c = (cols - c0).float() / (width - 1).clamp(min=1)
    edge = ((rows == r0) | (rows == r1) | (cols == c0) | (cols == c1)).float()
    out = torch.stack([torch.log1p(g(size)), height / side, width / side, rel_r, rel_c, edge], dim=-1)
    return (out * on[..., None].float()).view(b, h, w, 6)


class ObjectTokenEncoder(TokenEmbedEncoder):
    def __init__(self, vocab: int, d_model: int) -> None:
        super().__init__(vocab, d_model)
        self.objects = nn.Linear(12, d_model)
        nn.init.zeros_(self.objects.weight)
        nn.init.zeros_(self.objects.bias)

    @torch.no_grad()
    def object_features(self, grid: Tensor) -> Tensor:
        """(B,H,W) colours -> (B,H*W,12)."""
        grid = grid.long()
        side = max(grid.shape[-2:])
        region = _components(grid, torch.ones_like(grid, dtype=torch.bool), diagonal=False)
        shape = _components(grid, (grid != 0) & (grid != PAD), diagonal=True)
        feats = torch.cat([_features(region, side), _features(shape, side)], dim=-1)
        return feats.view(grid.shape[0], -1, 12)

    def forward(self, grid: Tensor) -> Tensor:
        if grid.is_floating_point():
            return super().forward(grid)
        base = super().forward(grid)
        return base + self.objects(self.object_features(grid).to(self.objects.weight.dtype)).to(base.dtype)


ENCODERS["object_token_embed"] = ObjectTokenEncoder
