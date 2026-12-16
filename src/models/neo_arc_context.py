"""NEO for ARC whose state also carries the task's input. Registered as MODELS["neo_arc_context"].

A step of a re-ARC solution program often reads two grids: the grid the last step made and the task's input (a blank canvas of
the input's size that is then filled with what is found in the input, say). A state of one grid cannot hold that. Here every
grid the model encodes is encoded together with a context grid: the colour embedding of the context cell at the same place is
added to the state of the cell (an embedding table of its own, started at zero, so that the model starts as neo_arc_codebook).
The context is given by the batch (`contexts`, the same layout as `inputs`) and set on the encoder before every use; the
programmer reads a pair with its context and the executor runs with it. Outside training, set `model.encoder.current` to the
contexts of the grids about to be encoded, and back to None after.
"""

from __future__ import annotations

from torch import Tensor, nn

from core.registry import MODELS
from models.neo_arc import NEOArcOutput
from models.neo_arc_codebook import NEOArcCodebook


class ContextAdder(nn.Module):
    def __init__(self, base: nn.Module, vocab: int, dim: int) -> None:
        super().__init__()
        self.base = base
        self.context = nn.Embedding(vocab, dim)
        nn.init.zeros_(self.context.weight)
        self.current: Tensor | None = None

    def forward(self, grid: Tensor) -> Tensor:
        state = self.base(grid)
        if self.current is not None and not grid.is_floating_point() and self.current.shape[0] == grid.shape[0]:
            state = state + self.context(self.current.reshape(grid.shape[0], -1)).to(state.dtype)
        return state

    def encode(self, grid: Tensor):
        return self(grid), None

    def embed_soft(self, probs: Tensor) -> Tensor:
        return self.base.embed_soft(probs)


class NEOArcContext(NEOArcCodebook):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        vocab = self.encoder.vocab if hasattr(self.encoder, "vocab") else 11
        dim = self.encoder.embedding.embedding_dim
        self.encoder = ContextAdder(self.encoder, vocab, dim)

    def forward(self, batch: dict, step: int = 0) -> NEOArcOutput:
        contexts = batch.get("contexts")
        self.encoder.current = contexts.flatten(0, 1) if contexts is not None else None
        try:
            return super().forward(batch, step)
        finally:
            self.encoder.current = None


MODELS["neo_arc_context"] = NEOArcContext
