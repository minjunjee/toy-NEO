"""State encoder and decoder that work on patches of cells. Registered as ENCODERS["patch_embed"] and DECODERS["patch_head"].

ENCODERS["token_embed"] makes one token per cell, so a 30-cell canvas already costs 900 tokens and leaves a large grid no room
to be enlarged or moved. Here the canvas can be larger than any grid (64 cells) and every `patch` x `patch` block of cells is
one token: a 64-cell canvas with patches of 2 is 1,024 tokens, about what 30 cells cost before, and a 30-cell grid can be
drawn twice as large and at any place on it. This is how a vision transformer reads an image, and how VARC reads ARC grids.

patch_embed: every cell gets the embedding of its colour (width d_model / patch^2); the embeddings of a patch's cells are put
             side by side, in a fixed order, and mapped to d_model. (B,S,S) -> (B, (S/patch)^2, d_model). A colour
             distribution (B,S,S,vocab) is embedded softly, as token_embed does.
patch_head:  the reverse: a token is normalized and mapped to patch^2 * vocab logits, which are laid out as the patch's cells.
             (B, (S/patch)^2, d_model) -> (B,S,S,vocab).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from components.blocks.transformer import init_embedding_scaled, init_linear_scaled
from components.encoders import embed_grid
from core.registry import DECODERS, ENCODERS


class PatchEmbedEncoder(nn.Module):
    def __init__(self, vocab: int, d_model: int, patch: int = 2) -> None:
        super().__init__()
        if d_model % (patch * patch):
            raise ValueError("d_model must be a multiple of patch * patch")
        self.vocab, self.patch = vocab, patch
        self.embedding = nn.Embedding(vocab, d_model // (patch * patch))
        init_embedding_scaled(self.embedding)
        self.mix = nn.Linear(d_model, d_model)
        init_linear_scaled(self.mix)

    def forward(self, grid: Tensor) -> Tensor:
        cells = embed_grid(grid, self.embedding)                                   # (B,S,S,e)
        b, s, _, e = cells.shape
        p = self.patch
        patches = cells.view(b, s // p, p, s // p, p, e).permute(0, 1, 3, 2, 4, 5).reshape(b, (s // p) ** 2, p * p * e)
        return self.mix(patches.to(self.mix.weight.dtype))

    def encode(self, grid: Tensor) -> tuple[Tensor, None]:
        return self.forward(grid), None


class PatchHead(nn.Module):
    def __init__(self, d_model: int, vocab: int, spatial: tuple[int, int], patch: int = 2, layer_norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.spatial, self.patch, self.vocab = tuple(spatial), patch, vocab
        self.output_norm = nn.LayerNorm(d_model, eps=layer_norm_eps, elementwise_affine=False)
        self.logits_projection = nn.Linear(d_model, patch * patch * vocab, bias=False)
        init_linear_scaled(self.logits_projection)

    def forward(self, tokens: Tensor) -> Tensor:
        b = tokens.shape[0]
        h, w = self.spatial
        p = self.patch
        logits = self.logits_projection(self.output_norm(tokens)).float()          # (B, (h/p)(w/p), p*p*V)
        return logits.view(b, h // p, w // p, p, p, self.vocab).permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, self.vocab)


ENCODERS["patch_embed"] = PatchEmbedEncoder
DECODERS["patch_head"] = PatchHead
