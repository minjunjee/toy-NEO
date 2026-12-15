"""Hard EM by the episode: the codes of an episode's pairs are chosen together, as one small theory. Registered as
MODELS["neo_carc_theory"].

MODELS["neo_arc_em"] chooses the code of a pair by running codes on that pair (or the program of a task on its own pairs), and
has to be told which pairs show one operation: without that it gives codes to mixtures of operations, because a penalty on a
pair's program length does not make a code a part other pairs reuse. Here nothing is told about a pair. What is used is that the
pairs of a batch row come from one episode, so the same few rules produced all of them.

E step, no gradient, per episode of n pairs:
  1. every code is run on every pair;
  2. the episode's pool is the `pool` codes that are among the two best codes of the most pairs (with the early price on
     much-used codes and the bonus for unused ones of neo_arc_em, and one pool place given to a random code with probability
     `explore`);
  3. every ordered pair and triple of different pool codes is run on every pair, only a grid passing from a step to the next
     (sequences that repeat a code are not theories and are not run);
  4. a theory is an ordered triple of different pool codes. A pair's cost under a theory is the lowest cell cross-entropy among
     the theory's codes, its pairs of codes in the theory's order, and the whole triple, plus `longer` nats for every code after
     the first. The theory with the lowest cost summed over the episode's pairs is chosen, and every pair gets the sequence that
     gave its cost.
M step: the executor is trained on every pair with its sequence, end to end through the decoded grids.

So a pair that shows two transformations has to be explained with the codes that explain the episode's simpler pairs, which is
what makes a code a part. A batch that carries `program` (the transformations of every pair are named, DATASETS["named_programs"])
skips the E step: a name is a code and only the M step runs. With `step_context` "current" a step's context is the grid it starts from, not the
pair's first input: nothing but the decoded grid then passes between steps (with the first input in view a later step can learn
what to do from which step came before, and a sequence never seen together fails). The programmer is not used: at test time the codes of an episode are found the same way
(scripts/carc/theory.py) and which of them apply to an object is the prior's job (scripts/carc/prior.py).
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from core.registry import MODELS
from models.neo_arc import NEOArcOutput
from models.neo_arc_em import NEOArcEM


class NEOCarcTheory(NEOArcEM):
    def __init__(self, *args, pool: int = 4, longer: float = 0.5, explore: float = 0.25, step_context: str = "input",
                 code_length: float = 0.0, length_from: int = 0, length_alpha: float = 0.1, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pool, self.longer, self.explore_pool = pool, longer, explore
        # from step `length_from` a theory also pays `code_length` times the length of each code it actually uses, -log of the
        # code's share of all use so far (a Chinese-restaurant prior: much-used codes are cheap), so the episodes that show the
        # same rule are drawn to one code; the price that spreads codes and the bonus that revives unused ones are off from then
        self.code_length, self.length_from, self.length_alpha = code_length, length_from, length_alpha
        self.step_context = step_context            # what a step sees next to its grid: the pair's first input at every step, or the grid itself

    @torch.no_grad()
    def attempt(self, grid: Tensor, context: Tensor, code: Tensor, goal: Tensor) -> tuple[Tensor, Tensor]:
        """(R,S,S) grids, contexts, (R,) codes, (R,S,S) goals -> the grids the codes make and their cell cross-entropy summed over the cells."""
        made, cost = [], []
        for start in range(0, len(grid), self.rows):
            piece = slice(start, start + self.rows)
            logits = self.run_code(self.encoder(grid[piece]), context[piece], code[piece]).float()
            cost.append(F.cross_entropy(logits.flatten(0, 2), goal[piece].flatten(), reduction="none").view(logits.shape[0], -1).sum(dim=1))
            made.append(logits.argmax(dim=-1))
        return torch.cat(made), torch.cat(cost)

    def learn(self, xf: Tensor, cf: Tensor, program: Tensor, length: Tensor) -> Tensor:
        """The M step: every pair run with its sequence of codes, end to end through the decoded grids -> the last step's logits."""
        state = self.encoder(xf)
        logits = None
        for t in range(program.shape[1]):
            on = length > t
            if not on.any():
                break
            made = self.run_code(state[on], cf[on], program[on, t])
            logits = made if logits is None else logits.index_put((torch.nonzero(on).flatten(),), made.to(logits.dtype))
            if t + 1 < program.shape[1] and (length > t + 1).any():
                state = state.index_put((torch.nonzero(on).flatten(),), self.through_grid(made).to(state.dtype))
                if self.step_context == "current":                       # the next step sees nothing of the first input: only the grid just made
                    cf = cf.index_put((torch.nonzero(on).flatten(),), made.argmax(dim=-1).detach())
        return logits

    def given(self, batch: dict) -> NEOArcOutput:
        """Pairs whose sequence of codes is given (`program`: the transformations are named): the M step alone."""
        xf, yf, cf, program = (batch[k].flatten(0, 1) for k in ("inputs", "outputs", "contexts", "program"))
        length = (program >= 0).sum(dim=1)
        logits = self.learn(xf, cf, program.clamp(min=0), length)
        with torch.no_grad():
            right = (logits.argmax(dim=-1) == yf).flatten(1).all(dim=1)
            zero = logits.new_zeros(())
            self.last = {"em_whole_verified": right.float().mean(), "em_verified_length": length.float().mean(),
                         "em_one_step_exact": right[length == 1].float().mean() if (length == 1).any() else zero,
                         "em_longer_exact": right[length > 1].float().mean() if (length > 1).any() else zero}
        m, device = len(xf), xf.device
        return NEOArcOutput([logits], yf, torch.zeros(m, dtype=torch.bool, device=device), logits.new_zeros(()), self.book.weight.detach().norm(dim=-1).mean(),
                            torch.ones(m, dtype=torch.bool, device=device))

    def forward(self, batch: dict, step: int = 0) -> NEOArcOutput:
        if not self.training:
            return super().forward(batch, step)
        if "program" in batch:
            return self.given(batch)
        x, y, ctx = batch["inputs"], batch["outputs"], batch["contexts"]
        b, n, size = x.shape[0], x.shape[1], x.shape[-1]
        k, p, device = self.size, min(self.pool, self.size), x.device
        xf, yf, cf = x.flatten(0, 1), y.flatten(0, 1), ctx.flatten(0, 1)
        m = b * n
        with torch.no_grad():
            every = torch.arange(k, device=device)
            _, alone = self.attempt(xf.repeat_interleave(k, dim=0), cf.repeat_interleave(k, dim=0), every.repeat(m), yf.repeat_interleave(k, dim=0))
            alone = alone.view(b, n, k)
            lengthy = self.code_length > 0 and step >= self.length_from
            if lengthy:
                share = (self.usage / self.usage.sum().clamp(min=1e-8) + self.length_alpha / k) / (1 + self.length_alpha)
                code_len = -share.log()                                                                        # (K,) nats
                self.bonus.zero_()
                priced = alone + self.code_length * code_len + self.jitter * torch.rand_like(alone)
            else:
                priced = alone + self.price_scale(step) * (self.usage * k - 1.0) - self.bonus + self.jitter * torch.rand_like(alone)
            rank = priced.argsort(dim=2).argsort(dim=2)
            votes = (rank < 2).float().sum(dim=1) - 1e-3 * priced.mean(dim=1) / priced.mean().clamp(min=1e-6)       # (B,K)
            codes = votes.topk(p, dim=1).indices                                                                   # (B,p)
            swap = torch.rand(b, device=device) < self.explore_pool
            codes[:, -1] = torch.where(swap, torch.randint(k, (b,), device=device), codes[:, -1])
            per_pair = codes[:, None, :].expand(b, n, p).reshape(m, p)                                             # (M,p)
            grow = lambda t, times: t[:, None].expand(-1, times, *t.shape[1:]).reshape(-1, *t.shape[1:])           # noqa: E731
            g1, c1 = self.attempt(grow(xf, p), grow(cf, p), per_pair.reshape(-1), grow(yf, p))
            g1, c1 = g1.view(m, p, size, size), c1.view(m, p)
            # only sequences of different codes are theories, so only those are run: p(p-1) pairs and p(p-1)(p-2) triples of pool places
            two = [(i, j) for i in range(p) for j in range(p) if i != j]
            three = [(q, i, j, l) for q, (i, j) in enumerate(two) for l in range(p) if l not in (i, j)]
            first2, second2 = (torch.tensor([t[z] for t in two], device=device) for z in (0, 1))
            g2, v2 = self.attempt(g1[:, first2].flatten(0, 1), grow(cf, len(two)), per_pair[:, second2].reshape(-1), grow(yf, len(two)))
            g2, v2 = g2.view(m, len(two), size, size), v2.view(m, len(two))
            from2, third3 = (torch.tensor([t[z] for t in three], device=device) for z in (0, 3))
            _, v3 = self.attempt(g2[:, from2].flatten(0, 1), grow(cf, len(three)), per_pair[:, third3].reshape(-1), grow(yf, len(three)))
            v3 = v3.view(m, len(three))
            big = torch.full((), float("inf"), device=device)
            c2 = big.expand(m, p, p).clone()
            c2[:, first2, second2] = v2 + self.longer
            c3 = big.expand(m, p, p, p).clone()
            c3[:, torch.tensor([t[1] for t in three], device=device), torch.tensor([t[2] for t in three], device=device), third3] = v3 + 2 * self.longer
            eye = torch.eye(p, dtype=torch.bool, device=device)
            ways = torch.stack([c1[:, :, None, None].expand(m, p, p, p), c1[:, None, :, None].expand(m, p, p, p), c1[:, None, None, :].expand(m, p, p, p),
                                c2[:, :, :, None].expand(m, p, p, p), c2[:, :, None, :].expand(m, p, p, p), c2[:, None, :, :].expand(m, p, p, p), c3], dim=-1)   # (M,p,p,p,7)
            best_way = ways.min(dim=-1)
            same = eye[:, :, None] | eye[:, None, :] | eye[None, :, :]
            total = best_way.values.view(b, n, p, p, p).sum(dim=1).masked_fill(same, float("inf"))                 # (B,p,p,p)
            if lengthy:
                # the length of the codes a theory actually uses: a place counts when some pair's cheapest way runs it
                way_all = best_way.indices.view(b, n, p, p, p)
                uses = [torch.isin(way_all, torch.tensor(w, device=device)).any(dim=1) for w in ((0, 3, 4, 6), (1, 3, 5, 6), (2, 4, 5, 6))]
                pool_len = code_len[codes]                                                                     # (B,p)
                total = total + self.code_length * (uses[0] * pool_len[:, :, None, None] + uses[1] * pool_len[:, None, :, None] + uses[2] * pool_len[:, None, None, :])
            theory = total.flatten(1).argmin(dim=1)                                                               # (B,)
            ta, tb, tc = theory // (p * p), (theory // p) % p, theory % p
            rows = torch.arange(m, device=device)
            ea, eb, ec = (t.repeat_interleave(n) for t in (ta, tb, tc))
            way = best_way.indices[rows, ea, eb, ec]                                                              # (M,) which of the seven
            slots = torch.tensor([[0, -1, -1], [1, -1, -1], [2, -1, -1], [0, 1, -1], [0, 2, -1], [1, 2, -1], [0, 1, 2]], device=device)[way]    # (M,3) places in the theory
            chosen = torch.stack([ea, eb, ec], dim=1)                                                             # (M,3) pool places of the theory
            place = torch.where(slots >= 0, chosen.gather(1, slots.clamp(min=0)), torch.full_like(slots, -1))
            program = torch.where(place >= 0, per_pair.gather(1, place.clamp(min=0)), torch.full_like(place, -1)) # (M,3) codes, -1 past the end
            length = (program >= 0).sum(dim=1)
            firsts = torch.bincount(program[program >= 0], minlength=k).float()
            self.usage.mul_(self.usage_decay).add_((1 - self.usage_decay) * firsts / firsts.sum().clamp(min=1))
            if not lengthy:
                dead = self.usage < self.dead_share / k
                self.bonus.copy_(torch.where(dead, (self.bonus + self.bonus_step).clamp(max=self.bonus_cap), torch.zeros_like(self.bonus)))
        logits = self.learn(xf, cf, program, length)
        with torch.no_grad():
            right = (logits.argmax(dim=-1) == yf).flatten(1).all(dim=1)
            self.last = {"em_one_step_exact": right[length == 1].float().mean() if (length == 1).any() else logits.new_zeros(()),
                         "em_whole_verified": right.float().mean(), "em_verified_length": length.float().mean(),
                         "em_length_one": (length == 1).float().mean(), "em_length_two": (length == 2).float().mean(), "em_length_three": (length == 3).float().mean(),
                         "em_codes_in_use": (self.usage > 0.1 / k).float().sum(), "em_usage_max": self.usage.max() * k, "em_price": logits.new_tensor(self.price_scale(step)),
                         "em_theory_cost": total.flatten(1).min(dim=1).values.mean() / n}
        code_norm = self.book.weight.detach().norm(dim=-1).mean()
        return NEOArcOutput([logits], yf, torch.zeros(m, dtype=torch.bool, device=device), logits.new_zeros(()), code_norm, torch.ones(m, dtype=torch.bool, device=device))


MODELS["neo_carc_theory"] = NEOCarcTheory
