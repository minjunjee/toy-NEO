"""The prior of the Compositional-ARC model: which of an episode's codes apply to an object, read from the episode's study pairs.

For one code of an episode's theory, every study pair is an example: its attended object, the objects that stay, and whether the
pair shows the code (yes, no, cannot be told). The prior is a classifier in context: given those examples and a new object with
the objects that stay next to it, it says whether the code applies to the new object. It never sees which code it is, nor what
the code does: it is trained to imitate what execution found (scripts/carc/prior_labels.py), on study pairs left out of their
own episode and on queries, and is judged by running the codes it chooses.

An example is encoded from two grids: the attended object moved to the top-left corner (so that a shape is the same pattern
wherever it lies) and the objects that stay, where they are.
"""
from __future__ import annotations

import torch
from torch import nn


class Prior(nn.Module):
    def __init__(self, size: int = 10, width: int = 128, heads: int = 4, cell_layers: int = 2, set_layers: int = 3) -> None:
        super().__init__()
        self.size, self.width = size, width
        self.attended, self.stays = nn.Embedding(11, width), nn.Embedding(11, width)
        self.place = nn.Parameter(torch.zeros(size * size, width))
        nn.init.normal_(self.place, std=0.02)
        block = lambda: nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)  # noqa: E731
        self.cells = nn.TransformerEncoder(block(), cell_layers, enable_nested_tensor=False)
        self.label = nn.Embedding(4, width)                    # no, yes, cannot be told, the object asked about
        self.examples = nn.TransformerEncoder(block(), set_layers, enable_nested_tensor=False)
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, 1)

    def encode(self, attended: torch.Tensor, stays: torch.Tensor) -> torch.Tensor:
        """(N,S,S) attended objects in their own frame and the objects that stay -> (N,width)."""
        tokens = self.attended(attended.flatten(1)) + self.stays(stays.flatten(1)) + self.place
        return self.cells(tokens).mean(dim=1)

    def decide(self, examples: torch.Tensor, labels: torch.Tensor, asked: torch.Tensor, there: torch.Tensor) -> torch.Tensor:
        """(R,m,width) encoded examples, (R,m) labels in 0,1,2, (R,width) the object asked about, (R,m) which examples are there -> (R,) logits."""
        tokens = torch.cat([examples + self.label(labels), (asked + self.label.weight[3])[:, None]], dim=1)
        hidden = torch.cat([~there, torch.zeros_like(there[:, :1])], dim=1)
        return self.head(self.norm(self.examples(tokens, src_key_padding_mask=hidden)[:, -1])).squeeze(-1)
