"""Three learners of the single-rule world (scripts/rules/world.py), about the same size.

Split       two small networks and two code vectors a rule. The selector sees the grid and the rule's WHERE code and marks the objects to
            change; the executor sees only the marked objects and the rule's WHAT code and draws what they become. The rest of the grid
            stays. The selector learns from the mark that a pair itself shows (world.observed), the executor from the changed objects.
OneCode     one network and one code vector a rule: the whole grid and the code in, the whole output out.
InContext   no code: a network reads example pairs of a rule and a new input, and draws its output. Nothing is fitted for a new rule.
SplitInContext  no code either, but two such networks with the work divided as in Split: one reads which objects the examples changed and
            marks those of the new input, the other reads what became of them and draws what the marked ones become.

The code vectors of the known rules are trained with the networks (a table row a rule). They start small and a little noise is added in
training, so that rules that do alike can settle near each other and the space between them stays usable for new rules.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

S, CELLS, COLOURS = 10, 100, 10


class Attention(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.heads, self.q, self.kv, self.out = heads, nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def forward(self, x: Tensor, memory: Tensor | None = None) -> Tensor:
        b, n, d = x.shape
        memory = x if memory is None else memory
        q = self.q(x).view(b, n, self.heads, -1).transpose(1, 2)
        k, v = self.kv(memory).view(b, memory.shape[1], 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        return self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    """Pre-norm transformer layer. With `cond` its norms are scaled, shifted and gated by a condition vector; with `cross` it also
    reads a memory."""

    def __init__(self, d: int, heads: int, cond: int = 0, cross: bool = False) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d, elementwise_affine=not cond), nn.LayerNorm(d, elementwise_affine=not cond)
        self.attention, self.mlp = Attention(d, heads), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.modulate = nn.Linear(cond, 6 * d) if cond else None
        if cond:
            nn.init.zeros_(self.modulate.weight); nn.init.zeros_(self.modulate.bias)
            with torch.no_grad():                                       # the gates start at one: the layer starts as a plain one
                self.modulate.bias[2 * d: 3 * d] = 1.0; self.modulate.bias[5 * d:] = 1.0
        self.norm3, self.cross = (nn.LayerNorm(d), Attention(d, heads)) if cross else (None, None)

    def forward(self, x: Tensor, cond: Tensor | None = None, memory: Tensor | None = None) -> Tensor:
        if self.modulate is None:
            x = x + self.attention(self.norm1(x))
            if self.cross is not None:
                x = x + self.cross(self.norm3(x), memory)
            return x + self.mlp(self.norm2(x))
        a, b, g, c, e, h = self.modulate(cond)[:, None].chunk(6, dim=-1)
        x = x + g * self.attention(self.norm1(x) * (1 + a) + b)
        return x + h * self.mlp(self.norm2(x) * (1 + c) + e)


class Places(nn.Module):
    """A row vector plus a column vector for each of the 100 cells."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.row, self.column = nn.Parameter(torch.randn(S, 1, d) * 0.02), nn.Parameter(torch.randn(1, S, d) * 0.02)

    def forward(self) -> Tensor:
        return (self.row + self.column).flatten(0, 1)


class CodedGrid(nn.Module):
    """(N,100) grid and (N,k) code -> (N,100,out)."""

    def __init__(self, d: int, heads: int, layers: int, code: int, out: int, cond: int = 128) -> None:
        super().__init__()
        self.colour, self.places = nn.Embedding(COLOURS, d), Places(d)
        self.read = nn.Sequential(nn.Linear(code, cond), nn.SiLU(), nn.Linear(cond, cond), nn.SiLU())
        self.blocks = nn.ModuleList(Block(d, heads, cond) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, out)

    def forward(self, grid: Tensor, code: Tensor) -> Tensor:
        x, cond = self.colour(grid) + self.places(), self.read(code)
        for block in self.blocks:
            x = block(x, cond)
        return self.head(self.norm(x))


class Codes(nn.Module):
    """A row a rule. With `which` (rules,) set, rule r uses row which[r], so rules can share a code."""

    def __init__(self, rules: int, size: int, start: float = 0.1) -> None:
        super().__init__()
        self.table, self.which = nn.Parameter(torch.randn(rules, size) * start), None

    def forward(self, rule: Tensor, noise: float = 0.0) -> Tensor:
        z = self.table[rule if self.which is None else self.which[rule]]
        return z + noise * torch.randn_like(z) if noise else z

    def share(self, which: Tensor, count: int, first: int) -> None:
        """Rules with the same number in `which` (rules,), 0 to count - 1, get one row: the mean of the rows of those among the `first`
        rules, or of all of them when none is."""
        old = self.table.detach()
        weight = (torch.arange(len(which), device=which.device) < first).float()
        weight = torch.where(torch.zeros(count, device=which.device).index_add_(0, which, weight)[which] > 0, weight, torch.ones_like(weight))
        total = torch.zeros(count, device=which.device).index_add_(0, which, weight)
        rows = torch.zeros(count, old.shape[1], device=old.device, dtype=old.dtype).index_add_(0, which, old * weight[:, None]) / total[:, None]
        self.table, self.which = nn.Parameter(rows), which


def selected(x: Tensor, mark: Tensor) -> Tensor:
    """The grid with only the marked objects on it."""
    return torch.where(mark, x, torch.zeros_like(x))


def still(x: Tensor, mark: Tensor) -> Tensor:
    """The cells of the objects that are not marked."""
    return (x != 0) & ~mark


class Split(nn.Module):
    WHERE, WHAT = 32, 64

    def __init__(self, rules: int) -> None:
        super().__init__()
        self.where, self.what = Codes(rules, self.WHERE), Codes(rules, self.WHAT)
        self.selector = CodedGrid(192, 6, 4, self.WHERE, 1)
        self.executor = CodedGrid(256, 8, 4, self.WHAT, COLOURS)

    def select_loss(self, x: Tensor, mark: Tensor, code: Tensor) -> tuple[Tensor, Tensor]:
        """Loss of the mark in nats a grid (N,), and whether it is exactly right (N,). Only cells that hold an object count."""
        z, there = self.selector(x, code).squeeze(-1).float(), x != 0
        loss = F.binary_cross_entropy_with_logits(z, mark.float(), reduction="none") * there
        return loss.sum(1), (((z > 0) == mark) | ~there).all(1)

    def act_loss(self, x: Tensor, y: Tensor, mark: Tensor, code: Tensor) -> tuple[Tensor, Tensor]:
        """Loss of the changed objects' new cells in nats a grid (N,), and whether all are right (N,)."""
        z = self.executor(selected(x, mark), code).float()
        want = torch.where(still(x, mark), torch.zeros_like(y), y)
        return F.cross_entropy(z.flatten(0, 1), want.flatten(), reduction="none").view(len(x), -1).sum(1), (z.argmax(-1) == want).all(1)

    def pick(self, x: Tensor, where: Tensor) -> Tensor:
        """The mark of the objects a WHERE code chooses."""
        return (self.selector(x, where).squeeze(-1) > 0) & (x != 0)

    def draw(self, chosen: Tensor, what: Tensor) -> Tensor:
        """What a WHAT code makes of a grid that holds only the chosen objects."""
        return self.executor(chosen, what).argmax(-1)

    def answer(self, x: Tensor, where: Tensor, what: Tensor) -> tuple[Tensor, Tensor]:
        """The output grid and the mark, from the two codes alone."""
        mark = self.pick(x, where)
        return torch.where(still(x, mark), x, self.draw(selected(x, mark), what)), mark


class OneCode(nn.Module):
    SIZE = Split.WHERE + Split.WHAT

    def __init__(self, rules: int) -> None:
        super().__init__()
        self.code = Codes(rules, self.SIZE)
        self.net = CodedGrid(256, 8, 6, self.SIZE, COLOURS)

    def loss(self, x: Tensor, y: Tensor, code: Tensor) -> tuple[Tensor, Tensor]:
        z = self.net(x, code).float()
        return F.cross_entropy(z.flatten(0, 1), y.flatten(), reduction="none").view(len(x), -1).sum(1), (z.argmax(-1) == y).all(1)

    def answer(self, x: Tensor, code: Tensor) -> Tensor:
        return self.net(x, code).argmax(-1)


class InContext(nn.Module):
    """Each example pair is read on its own; the new input then reads all of them, so the number of examples is free."""

    def __init__(self, d: int = 256, heads: int = 8, reading: int = 3, answering: int = 4, out: int = COLOURS) -> None:
        super().__init__()
        self.before, self.after, self.query = nn.Embedding(COLOURS, d), nn.Embedding(COLOURS, d), nn.Embedding(COLOURS, d)
        self.places = Places(d)
        self.reading = nn.ModuleList(Block(d, heads) for _ in range(reading))
        self.read_norm = nn.LayerNorm(d)
        self.answering = nn.ModuleList(Block(d, heads, cross=True) for _ in range(answering))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, out)

    def forward(self, ex: Tensor, ey: Tensor, qx: Tensor) -> Tensor:
        """examples (B,n,100), new inputs (B,q,100) -> (B,q,100,10)."""
        b, n, q = ex.shape[0], ex.shape[1], qx.shape[1]
        m = (self.before(ex) + self.after(ey) + self.places()).flatten(0, 1)
        for block in self.reading:
            m = block(m)
        m = self.read_norm(m).view(b, 1, n * CELLS, -1).expand(-1, q, -1, -1).flatten(0, 1)
        x = (self.query(qx) + self.places()).flatten(0, 1)
        for block in self.answering:
            x = block(x, memory=m)
        return self.head(self.norm(x)).view(b, q, CELLS, -1)


class SplitInContext(nn.Module):
    """Two widths of the two halves, about the same size in all: finding the objects from examples is much harder than drawing them, so
    `wide_split_in_context` gives most of its parameters to the selector."""

    def __init__(self, selector: int = 168, executor: int = 184) -> None:
        super().__init__()
        self.selector, self.executor = InContext(selector, 6 if selector == 168 else 8, out=1), InContext(executor, 8)

    def halves(self, ex: Tensor, ey: Tensor, marks: Tensor, qx: Tensor, mark: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Examples with the marks their pairs show, and new inputs -> mark logits (B,q,100), the drawing (B,q,100,10), the mark it was
        drawn from: the given one, else the selector's."""
        z = self.selector(ex, marks.long(), qx).squeeze(-1)
        mark = (z > 0) & (qx != 0) if mark is None else mark
        return z, self.executor(selected(ex, marks), torch.where(still(ex, marks), torch.zeros_like(ey), ey), selected(qx, mark)), mark

    def forward(self, ex: Tensor, ey: Tensor, qx: Tensor) -> Tensor:
        """As InContext: scores (B,q,100,10) whose largest is the answer."""
        import world
        _, drawn, mark = self.halves(ex, ey, world.observed(ex, ey), qx)
        return F.one_hot(torch.where(still(qx, mark), qx, drawn.argmax(-1)), COLOURS).float()


class Views:
    """Other ways to look at a grid (N,100), one view a grid (N,): 0 is the grid as it is, 1 to 7 are its turns and flips, 8 to 43 the
    grid with two of the nine colours swapped. `on` shows a grid in a view, `off` takes a grid of the view back."""

    def __init__(self, device="cpu") -> None:
        index = torch.arange(CELLS).view(S, S)
        turns = [grid.rot90(k).flatten() for grid in (index, index.flip(1)) for k in range(4)]
        swaps = []
        for a in range(1, COLOURS):
            for b in range(a + 1, COLOURS):
                c = torch.arange(COLOURS); c[a], c[b] = b, a
                swaps.append(c)
        self.cells = torch.stack(turns + [index.flatten()] * len(swaps)).to(device)
        self.colour = torch.stack([torch.arange(COLOURS)] * len(turns) + swaps).to(device)
        self.back = self.cells.argsort(1)
        self.names = ["as it is"] + [f"{'flipped, ' if i > 3 else ''}turned by {90 * (i % 4)}" for i in range(1, 8)] + [f"colours {a} and {b} swapped" for a in range(1, COLOURS) for b in range(a + 1, COLOURS)]

    def __len__(self) -> int:
        return len(self.cells)

    def on(self, grid: Tensor, view: Tensor) -> Tensor:
        return self.colour[view].gather(1, grid.gather(1, self.cells[view]))

    def off(self, grid: Tensor, view: Tensor) -> Tensor:
        return self.colour[view].gather(1, grid).gather(1, self.back[view])          # a swap undoes itself

    def mark_on(self, mark: Tensor, view: Tensor) -> Tensor:
        return mark.gather(1, self.cells[view])

    def mark_off(self, mark: Tensor, view: Tensor) -> Tensor:
        return mark.gather(1, self.back[view])

    def at_random(self, *grids: Tensor) -> tuple[Tensor, ...]:
        """Groups (B,n,100) of grids that belong together, each group turned or flipped at random and its nine colours permuted."""
        b, device = len(grids[0]), grids[0].device
        cells = self.cells[torch.randint(8, (b,), device=device)][:, None]
        colour = torch.cat([torch.zeros(b, 1, dtype=torch.long, device=device), 1 + torch.rand(b, COLOURS - 1, device=device).argsort(1)], 1)[:, None]
        return tuple(colour.expand(-1, g.shape[1], -1).gather(2, g.gather(2, cells.expand(-1, g.shape[1], -1))) for g in grids)


KINDS = {"split": Split, "one_code": OneCode, "in_context": lambda rules: InContext(), "split_in_context": lambda rules: SplitInContext(), "wide_split_in_context": lambda rules: SplitInContext(224, 112)}


def build(kind: str, rules: int) -> nn.Module:
    return KINDS[kind](rules)


def size(model: nn.Module) -> int:
    """Parameters without the code tables."""
    return sum(p.numel() for n, p in model.named_parameters() if not n.endswith("table"))
