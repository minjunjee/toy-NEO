"""A state encoder whose cells know where they are inside their grid. Registered as ENCODERS["token_embed_place"].

ENCODERS["token_embed"] gives a cell the embedding of its colour and nothing else; where a cell is reaches the model only
through the relative positions of attention (2D RoPE). A relative position cannot say how far a cell is from the grid's edge,
and that is what a mirror, a transpose, a half or a crop need: the first hard EM run reproduced `tophalf` on every step and
`bottomhalf`, `dmirror`, `subgrid` and `upscale` on almost none (2026-12-14).

Here the grid is the bounding box of the cells that are not pad, and every cell inside it gets four numbers: rows from the top
edge, rows from the bottom edge, columns from the left edge, columns from the right edge. Each number has an embedding table and
the four embeddings are added to the colour embedding. Cells outside the box share one row of every table. The tables start at
zero, so the encoder starts as token_embed. The numbers do not change when the grid is moved on the canvas. A colour
distribution (B,S,S,vocab) is embedded softly as in token_embed; its places are those of its most likely grid.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from components.encoders import TokenEmbedEncoder
from core.registry import ENCODERS


class TokenEmbedPlaceEncoder(TokenEmbedEncoder):
    def __init__(self, vocab: int, d_model: int, size: int, pad: int = 10) -> None:
        super().__init__(vocab, d_model)
        self.size, self.pad = size, pad
        self.place = nn.Embedding(4 * (size + 1), d_model)
        nn.init.zeros_(self.place.weight)

    def places(self, cells: Tensor) -> Tensor:
        """(B,H,W) grids -> (B,H,W,4) table rows: distances to the four edges of the grid's box, `size` outside it."""
        height, width = cells.shape[1:]
        inside = cells != self.pad
        r, c = torch.arange(height, device=cells.device), torch.arange(width, device=cells.device)
        rows, cols = inside.any(dim=2), inside.any(dim=1)
        top = torch.where(rows, r, height).amin(dim=1)[:, None, None]
        bottom = torch.where(rows, r, -1).amax(dim=1)[:, None, None]
        left = torch.where(cols, c, width).amin(dim=1)[:, None, None]
        right = torch.where(cols, c, -1).amax(dim=1)[:, None, None]
        r, c = r[None, :, None].expand(len(cells), height, width), c[None, None, :].expand(len(cells), height, width)
        distance = torch.stack([r - top, bottom - r, c - left, right - c], dim=-1)                   # (B,H,W,4)
        boxed = (distance >= 0).all(dim=-1, keepdim=True)
        index = torch.where(boxed, distance.clamp(max=self.size - 1), self.size)
        return index + (self.size + 1) * torch.arange(4, device=cells.device)

    def forward(self, grid: Tensor) -> Tensor:
        cells = grid.argmax(dim=-1) if grid.is_floating_point() else grid
        where = self.place(self.places(cells)).sum(dim=-2).flatten(1, 2)
        base = super().forward(grid)
        return base + where.to(base.dtype)


ENCODERS["token_embed_place"] = TokenEmbedPlaceEncoder
