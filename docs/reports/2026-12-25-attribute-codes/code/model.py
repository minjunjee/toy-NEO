"""One pair of networks for every arm; the arms differ only in where the two halves of a code come from.

A code is 64 numbers: 32 for the act and 32 for the attribute. The selector (which objects) and the executor (what they become) are those of
rules/nets.py. The act half sets the scale, shift and gate of every layer, as the whole code did in the old report. The attribute half is read
by `Look`: three fields over the grid (does this cell's colour, row, column match the attribute) and, in the executor, a pointer that can write
the colour the attribute matches. Selector and executor match with the same keys. All arms have all of this, A too.

  arm   where code                              what code
  A     a book of 64-number codes               a book of 64-number codes
  B C D a book of 64-number codes               a book of acts + a book of attributes
  E     a book of selecting acts + attributes   a book of acts + the same attributes
  E0    as E, but selector and executor match with keys of their own

With reader = "plain" there is no Look: the whole code sets the layers, as in the old report.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "rules"))
import nets  # noqa: E402

HALF = 32
ARMS = ("A", "B", "C", "D", "E", "E0")


class Keys(nn.Module):
    """What an attribute is matched with: a key a colour, a key a row, a key a column."""

    def __init__(self) -> None:
        super().__init__()
        self.colour_keys = nn.Parameter(torch.randn(nets.COLOURS, HALF))
        self.places_keys = nn.Parameter(torch.randn(2, nets.S, HALF))

    def forward(self, attribute: Tensor) -> tuple[Tensor, Tensor]:
        """(N,32) -> match with each colour (N,10), with each row and column (N,2,10)."""
        return attribute @ self.colour_keys.T, torch.einsum("nk,ask->nas", attribute, self.places_keys)


class Net(nn.Module):
    """nets.CodedGrid with the attribute half read by matching."""

    def __init__(self, d: int, heads: int, layers: int, out: int, reader: str, pointer: bool) -> None:
        super().__init__()
        self.reader = reader
        self.body = nets.CodedGrid(d, heads, layers, HALF if reader == "look" else 2 * HALF, out)
        if reader == "look":
            self.places_in = nn.Parameter(torch.randn(3, d) * 0.1)
            self.gate = nn.Linear(d, 1) if pointer else None
            if pointer:
                nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)

    def forward(self, grid: Tensor, code: Tensor, keys: Keys) -> Tensor:
        body = self.body
        if self.reader == "plain":
            return body(grid, code)
        with torch.autocast(grid.device.type, enabled=False):            # one vector read by 100 cells: its gradient is a long sum, kept in 32 bits
            colour, place = keys(code[:, HALF:].float())
            rows, columns = place[:, 0, :, None].expand(-1, -1, nets.S), place[:, 1, None].expand(-1, nets.S, -1)
            fields = torch.stack([colour.gather(1, grid), rows.flatten(1), columns.flatten(1)], -1) @ self.places_in
        x, cond = body.colour(grid) + body.places() + fields, body.read(code[:, :HALF])
        for block in body.blocks:
            x = block(x, cond)
        x = body.norm(x)
        out = body.head(x)
        if self.gate is not None:                                        # background has no key to point at: an attribute is one of nine colours
            out = out.float() + self.gate(x).float() * torch.cat([torch.zeros_like(colour[:, :1]), colour[:, 1:]], 1)[:, None]
        return out


class Rows(nn.Module):
    """A vector for every use, and after `settle` a small book: uses whose vectors lie together read ONE entry, the mean of theirs.

    Every use keeps a vector of its own only to learn by: the network reads the entry, the gradient goes to the use's vector, and the vector is
    drawn to its entry. Two groups stay two entries only while they are further apart than the length of the noise that training adds to a
    code, the least distance the network can tell; there are never more than `most` entries."""

    def __init__(self, uses: int, size: int, most: int, start: float = 0.1) -> None:
        super().__init__()
        self.table, self.most = nn.Parameter(torch.randn(uses, size) * start), most
        self.register_buffer("entry", torch.zeros(uses, dtype=torch.long))
        self.register_buffer("book", torch.zeros(most, size))
        self.register_buffer("settled", torch.tensor(False))
        self.on = False                                                  # a plain copy of `settled`, so that no step waits for the device

    def forward(self, use: Tensor, noise: float = 0.0) -> Tensor:
        z = self.table[use]
        if self.on:
            z = z + (self.book[self.entry[use]] - z).detach()
        return z + noise * torch.randn_like(z) if noise else z

    def pull(self) -> Tensor:
        return (self.table - self.book[self.entry]).square().mean() if self.on else self.table.new_zeros(())

    @torch.no_grad()
    def means(self) -> None:
        """The entries again as the means of their members. Entries without a member are left out of everything."""
        count = torch.bincount(self.entry, minlength=self.most).clamp(min=1).float()
        self.book.copy_(torch.zeros_like(self.book).index_add_(0, self.entry, self.table) / count[:, None])

    @torch.no_grad()
    def settle(self, noise: float) -> int:
        """Group the vectors anew: the two groups whose means are nearest are joined (Ward's cost while over `most`), until all means are
        further apart than the noise is long and there are at most `most` of them. -> number of entries in use."""
        x = self.table.float().cpu().numpy().astype("float64")
        n, near = len(x), noise ** 2 * x.shape[1]
        mean, size, group, alive = x.copy(), np.ones(n), np.arange(n), np.ones(n, bool)
        square = (x ** 2).sum(1)
        cost = np.maximum(square[:, None] + square[None] - 2 * x @ x.T, 0) / 2       # Ward's cost of joining two groups of one
        np.fill_diagonal(cost, np.inf)
        while alive.sum() > 1:
            if alive.sum() > self.most:
                a, b = np.unravel_index(cost.argmin(), cost.shape)
            else:
                rows = np.flatnonzero(alive)
                apart = ((mean[rows, None] - mean[None, rows]) ** 2).sum(2)
                np.fill_diagonal(apart, np.inf)
                i, j = np.unravel_index(apart.argmin(), apart.shape)
                if apart[i, j] > near:
                    break
                a, b = rows[i], rows[j]
            mean[a] = (mean[a] * size[a] + mean[b] * size[b]) / (size[a] + size[b])
            size[a] += size[b]; alive[b] = False; group[group == b] = a
            row = ((mean - mean[a]) ** 2).sum(1) * size * size[a] / (size + size[a])
            row[~alive] = np.inf; row[a] = np.inf
            cost[a] = cost[:, a] = row
            cost[b] = cost[:, b] = np.inf
        names, entry = np.unique(group, return_inverse=True)
        self.entry.copy_(torch.from_numpy(entry.reshape(-1)).to(self.entry))
        self.means()
        self.settled.fill_(True); self.on = True
        return len(names)

    def used(self) -> Tensor:
        """The entries some use reads."""
        return self.entry.unique()


class Learner(nn.Module):
    def __init__(self, arm: str, rules: int, reader: str = "look", where_most: int = 32, what_most: int = 64, act_most: int = 32, attribute_most: int = 32) -> None:
        super().__init__()
        self.arm, self.rules, self.tied = arm, rules, arm in ("E", "E0")
        if self.tied:                                                    # uses 0..R-1 of the attributes are the WHAT halves, R..2R-1 the WHERE halves
            self.select, self.act, self.attribute = Rows(rules, HALF, where_most), Rows(rules, HALF, act_most), Rows(2 * rules, HALF, attribute_most)
        elif arm == "A":
            self.where, self.what = Rows(rules, 2 * HALF, where_most), Rows(rules, 2 * HALF, what_most)
        else:
            self.where, self.act, self.attribute = Rows(rules, 2 * HALF, where_most), Rows(rules, HALF, act_most), Rows(rules, HALF, attribute_most)
        self.selector, self.executor = Net(192, 6, 4, 1, reader, False), Net(256, 8, 4, nets.COLOURS, reader, True)
        self.keys = Keys()
        self.selector_keys = Keys() if arm == "E0" else None

    def books(self) -> dict[str, Rows]:
        return {n: m for n, m in self.named_modules() if isinstance(m, Rows)}

    def load_state_dict(self, *args, **more):
        out = super().load_state_dict(*args, **more)
        for book in self.books().values():
            book.on = bool(book.settled)
        return out

    def where_code(self, use: Tensor, lent: Tensor | None = None, noise: float = 0.0) -> Tensor:
        """The WHERE code of rules; `lent` (attribute uses) replaces the attribute half's source."""
        if not self.tied:
            return self.where(use, noise)
        return torch.cat([self.select(use, noise), self.attribute(use + self.rules if lent is None else lent, noise)], 1)

    def what_code(self, act: Tensor, attribute: Tensor, noise: float = 0.0) -> Tensor:
        """The WHAT code from the act of one rule and the attribute of another use. In arm A both must be the same rule."""
        if self.arm == "A":
            return self.what(act, noise)
        return torch.cat([self.act(act, noise), self.attribute(attribute, noise)], 1)

    def mark(self, x: Tensor, code: Tensor) -> Tensor:
        return self.selector(x, code, self.selector_keys or self.keys).squeeze(-1).float()

    def drawing(self, chosen: Tensor, code: Tensor) -> Tensor:
        return self.executor(chosen, code, self.keys).float()

    def select_loss(self, x: Tensor, mark: Tensor, code: Tensor) -> tuple[Tensor, Tensor]:
        z, there = self.mark(x, code), x != 0
        loss = F.binary_cross_entropy_with_logits(z, mark.float(), reduction="none") * there
        return loss.sum(1), (((z > 0) == mark) | ~there).all(1)

    def act_loss(self, x: Tensor, y: Tensor, mark: Tensor, code: Tensor) -> tuple[Tensor, Tensor]:
        z = self.drawing(nets.selected(x, mark), code)
        want = torch.where(nets.still(x, mark), torch.zeros_like(y), y)
        return F.cross_entropy(z.flatten(0, 1), want.flatten(), reduction="none").view(len(x), -1).sum(1), (z.argmax(-1) == want).all(1)

    def answer(self, x: Tensor, where: Tensor, what: Tensor) -> Tensor:
        mark = (self.mark(x, where) > 0) & (x != 0)
        return torch.where(nets.still(x, mark), x, self.drawing(nets.selected(x, mark), what).argmax(-1))


def size(model: nn.Module) -> int:
    """Parameters without the vectors of the uses, plus the entries a book may hold."""
    return sum(p.numel() for n, p in model.named_parameters() if not n.endswith("table")) + sum(b.book.numel() for b in model.books().values())
