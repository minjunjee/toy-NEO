"""NEO for ARC with the settings that raised transfer in the grid world: the code of a step is chosen by execution (hard EM),
not by where the programmer's vector falls. Registered as MODELS["neo_arc_em"].

MODELS["neo_arc_l2t"] gives a step the codebook code nearest to the programmer's proposal and trains everything through that
choice, so which pairs share a code is decided by the programmer's vectors. In the grid world that mixed primitives that look
alike to the programmer, and the best model there (models/neo_em.py with tasks of two pairs and an early price) decided it by
running the codes. This model carries that recipe over, part by part:

Episodes that show one operation (train files in `one_step_sources`: one statement of a solution program, with several pairs
that share it). E step, no gradient: the executor runs every code of the codebook (or `candidates` of them: the ones the
programmer prefers plus random ones) on the first `e_pairs` pairs of the episode (2, as the grid world's tasks of two pairs; 0 for
all); a code's loss is its cell cross-entropy summed over the cells and over those pairs, so a code is chosen for what it does on
more than one input. With `e_screen` = s every code is run on the first pair and only the s codes that fit it best are run on the
other pairs: the choice is the same unless the best code is not among the s best on the first pair, at about half the executions. Early in training a code used more than its
even share costs `em_price` nats per multiple (held for `price_hold` steps, zero from `price_off`), so operations the executor
cannot tell apart yet are spread over codes before they can pile onto one; a code nothing chooses gets cheaper step by step
(`dead_share`, `bonus_step`, `bonus_cap`). M step: the executor is trained on the episode's pairs with the chosen code (the code
vector learns as the executor's conditioning input), and the programmer is trained to name that code: cross-entropy over a
softmax of `programmer_scale` times the cosine similarity between its proposal and every code. A pair's proposal is the mean of
the other pairs' proposals, as in neo_arc_l2t. The programmer gets no gradient from the executor.

Whole tasks (every other train file). The executor is not trained on a long program end to end (in the grid world that broke two
seeds of three). The program is the one the programmer names step by step, only a grid passing from a step to the next
(`reencode`, always on here). When some length reproduces every pair of the episode the program is verified by execution, and
only then the episode is trained: the executor on that program up to the shortest verified length, and the programmer on naming
its codes. An episode no program of known codes reproduces is left out; such tasks are what the wake's new codes and the sleep
are for (scripts/arc/wake_block.py).

Dreams (`dream_share` of the whole-task episodes from step `dream_from`). The episode's outputs are replaced by what a random
program of one to `steps` codes in use (drawn by their share of first places) makes of its inputs, run by the executor without
gradient. The programmer is trained to name the code of every step from the grid before it and the dream's last grid; the
executor is not trained on dreams. A step that changes no grid of the episode is not taught, and a dream whose last grids equal
the inputs for more than half the pairs is dropped. This is how the programmer learns to plan several steps without a label.

In evaluation mode the model is used as neo_arc_l2t is (scripts/arc/l2t_eval.py, wake_block.py): `compose` gives a proposal the
code it names, the most similar one by cosine, and a vector that is a code of the codebook names itself.

Not carried over: the grid world model froze a pretrained state encoder and decoder; here they are an embedding per cell and a
linear head and are trained with the rest.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from core.registry import MODELS
from models.neo_arc import NEOArcOutput
from models.neo_arc_l2t import NEOArcL2T


class NEOArcEM(NEOArcL2T):
    def __init__(self, *args, candidates: int = 0, programmer_scale: float = 10.0, em_price: float = 2.0, price_hold: int = 3000,
                 price_off: int = 8000, dead_share: float = 0.1, bonus_step: float = 0.05, bonus_cap: float = 20.0, jitter: float = 1.0e-3,
                 usage_decay: float = 0.99, rows: int = 4096, e_pairs: int = 2, e_screen: int = 0, dream_share: float = 0.0, dream_from: int = 0, **kwargs) -> None:
        kwargs["reencode"] = True
        super().__init__(*args, **kwargs)
        if self.book is None or self.groups != 1:
            raise ValueError("neo_arc_em needs one codebook: codebook > 0, groups 1")
        self.candidates, self.programmer_scale, self.em_price, self.price_hold, self.price_off = candidates, programmer_scale, em_price, price_hold, price_off
        self.dead_share, self.bonus_step, self.bonus_cap, self.jitter, self.usage_decay, self.rows = dead_share, bonus_step, bonus_cap, jitter, usage_decay, rows
        self.dream_share, self.dream_from, self.e_pairs, self.e_screen = dream_share, dream_from, e_pairs, e_screen
        self.ready.fill_(True)                                             # the codebook is not put on the programmer's vectors
        self.register_buffer("bonus", torch.zeros(self.size))
        patch = getattr(self.encoder, "patch", 1)
        if patch > 1:                                                      # states are patches: the context is read by patches too
            self.context = type(self.encoder)(11, self.encoder.mix.out_features, patch)
            nn.init.zeros_(self.context.mix.weight)
            nn.init.zeros_(self.context.mix.bias)
        self.patched = patch > 1
        self.last: dict = {}

    # --- parts used in both modes
    def with_context(self, state: Tensor, context: Tensor) -> Tensor:
        if self.patched:
            return state + self.context(context).to(state.dtype)
        return super().with_context(state, context)

    def through_grid(self, logits: Tensor) -> Tensor:
        clean = self.encoder(logits.argmax(dim=-1))
        soft = self.encoder(torch.softmax(logits.float(), dim=-1))
        return clean.detach() + (soft - soft.detach()).to(clean.dtype)

    def similarity(self, proposal: Tensor) -> Tensor:
        """(M,D) proposals -> (M,K) cosine similarity to every code."""
        return F.normalize(proposal.float(), dim=-1) @ F.normalize(self.book.weight.float(), dim=-1).T

    def compose(self, code: Tensor) -> Tensor:
        """(M,D) proposals -> (M,1,D): the code each proposal names."""
        index = self.similarity(code).argmax(dim=-1)
        self.last_indices = index[:, None]
        return self.book.weight[index][:, None].float()

    def run_code(self, current: Tensor, context: Tensor, index: Tensor) -> Tensor:
        """(M,L,d) states, contexts, (M,) code indices -> logits of the grid the code makes."""
        return self.decoder(self.executor(self.with_context(current, context), self.book.weight[index][:, None].to(current.dtype)))

    def price_scale(self, step: int) -> float:
        if step <= self.price_hold:
            return self.em_price
        return self.em_price * max(0.0, 1.0 - (step - self.price_hold) / max(1, self.price_off - self.price_hold))

    # --- the E step
    @torch.no_grad()
    def try_codes(self, source: Tensor, goal: Tensor, tried: Tensor) -> Tensor:
        """States with context (P,L,d), target grids (P,S,S), codes to try per pair (P,m) -> (P,m) cell cross-entropy summed over
        the cells, in nats. Run in pieces of `rows` executions of the same size (the last piece wraps around)."""
        p, m = tried.shape
        pair = torch.arange(p, device=tried.device).repeat_interleave(m)
        code = tried.flatten()
        total, out = p * m, []
        table = self.book.weight.detach()
        piece = min(self.rows, total)
        for start in range(0, total, piece):
            take = torch.arange(start, start + piece, device=tried.device) % total
            logits = self.decoder(self.executor(source[pair[take]], table[code[take]][:, None].to(source.dtype))).float()
            cells = F.cross_entropy(logits.flatten(0, 2), goal[pair[take]].flatten(), reduction="none")
            out.append(cells.view(piece, -1).sum(dim=1))
        return torch.cat(out)[:total].view(p, m)

    def forward(self, batch: dict, step: int = 0) -> NEOArcOutput:
        if not self.training:
            return super().forward(batch, step)
        self.at.fill_(step)
        self.aux = None
        x, y = batch["inputs"], batch["outputs"]                          # (B,N,S,S)
        b, n = x.shape[:2]
        device = x.device
        mask = batch.get("mask")
        there = torch.ones(b, n, device=device) if mask is None else mask.float()
        here = there.bool()
        flat_x, flat_y = x.flatten(0, 1), y.flatten(0, 1)
        context = batch["contexts"].flatten(0, 1) if "contexts" in batch else flat_x
        count = there.sum(dim=1, keepdim=True)
        size, steps = self.size, self.max_steps
        single = torch.zeros(b, dtype=torch.bool, device=device)
        if self.one_step_sources and "source" in batch:
            single = torch.isin(batch["source"], torch.tensor(self.one_step_sources, device=device))
        spread = lambda v: v.repeat_interleave(n)                           # noqa: E731  per episode -> per pair

        # dreams: a random program of codes in use, run on the inputs of some whole-task episodes
        dream = torch.zeros(b, dtype=torch.bool, device=device)
        dream_codes = torch.zeros(b, steps, dtype=torch.long, device=device)
        dream_length = torch.zeros(b, dtype=torch.long, device=device)
        moved = torch.zeros(b, steps, dtype=torch.bool, device=device)
        across = torch.arange(n, device=device)[None]
        whole_rows = torch.nonzero(~single).flatten()                      # episodes that are whole tasks
        whole_pairs = (whole_rows[:, None] * n + across).flatten()
        if self.dream_share > 0 and step >= self.dream_from and len(whole_rows):
            with torch.no_grad():
                w = len(whole_rows)
                wanted = torch.rand(w, device=device) < self.dream_share
                lengths = torch.randint(1, steps + 1, (w,), device=device)
                codes = torch.multinomial(self.usage.float().clamp(min=1e-8), w * steps, replacement=True).view(w, steps)
                x_w, c_w, here_w = flat_x[whole_pairs], context[whole_pairs], here[whole_rows]
                grid, last = x_w, x_w
                changed = torch.zeros(w, steps, dtype=torch.bool, device=device)
                for t in range(steps):
                    made = self.run_code(self.encoder(grid), c_w, spread(codes[:, t])).argmax(dim=-1)
                    changed[:, t] = ((made != grid).flatten(1).any(dim=1).view(w, n) & here_w).any(dim=1)
                    last = torch.where(spread(lengths == t + 1)[:, None, None], made, last)
                    grid = made
                differs = ((last != x_w).flatten(1).any(dim=1).view(w, n) & here_w).float().sum(dim=1) >= 0.5 * here_w.float().sum(dim=1)
                wanted = wanted & differs
                dream[whole_rows], dream_codes[whole_rows], dream_length[whole_rows], moved[whole_rows] = wanted, codes, lengths, changed
                flat_y = flat_y.clone()
                flat_y[whole_pairs] = torch.where(spread(wanted)[:, None, None], last, flat_y[whole_pairs])

        # the program, step by step; episodes of one operation stop after the first step
        active = torch.arange(b, device=device)
        pairs = torch.arange(b * n, device=device)
        cur, tgt, ctx, th, cnt = self.encoder(flat_x), self.encoder(flat_y), context, there, count
        grids, naming = [], []
        executed = torch.zeros(b, steps, dtype=torch.long, device=device)   # the code every step was run with
        named = torch.zeros(b, steps, dtype=torch.long, device=device)      # the programmer's own names
        em = torch.zeros(b, dtype=torch.long, device=device)
        agrees = torch.zeros((), device=device)
        for t in range(steps):
            if t == 1:
                if len(whole_rows) == 0:
                    break
                active, pairs = whole_rows, whole_pairs
                cur, tgt, ctx, th, cnt = cur[pairs], tgt[pairs], ctx[pairs], th[active], cnt[active]
            own = self.proposals(cur, tgt, ctx).view(len(active), n, -1) * th[..., None]
            others = (own.sum(dim=1, keepdim=True) - own) / (cnt - 1).clamp(min=1)[..., None]        # the other pairs' mean
            similarity = self.similarity(others.flatten(0, 1))                                        # (pairs,K)
            with torch.no_grad():
                prefers = self.similarity(own.sum(dim=1) / cnt)                                      # (episodes,K): the whole episode's proposal
                chosen = prefers.argmax(dim=-1)                                                      # the code the programmer names
                named[active, t] = chosen
                if t == 0 and single.any():
                    rows = torch.nonzero(single).flatten()
                    if self.candidates and self.candidates < size:
                        near = prefers[rows].topk(self.candidates // 2, dim=1).indices
                        tried = torch.cat([near, torch.randint(size, (len(rows), self.candidates - near.shape[1]), device=device)], dim=1)
                    else:
                        tried = torch.arange(size, device=device).expand(len(rows), size)
                    e = min(self.e_pairs, n) if self.e_pairs else n                                  # pairs of an episode the codes are tried on
                    cost = lambda codes: self.price_scale(step) * (self.usage[codes] * size - 1.0) - self.bonus[codes]   # noqa: E731
                    def tried_on(first: int, last: int, codes: Tensor) -> Tensor:                    # pairs first..last-1 of every episode, summed
                        tested = (rows[:, None] * n + across[:, first:last]).flatten()
                        loss = self.try_codes(self.with_context(cur[tested], ctx[tested]), flat_y[tested], codes.repeat_interleave(last - first, dim=0))
                        return (loss.view(len(rows), last - first, -1) * there[rows][:, first:last, None]).sum(dim=1)
                    if self.e_screen and e > 1 and tried.shape[1] > self.e_screen:
                        # every code on the first pair; only the `e_screen` codes that fit it best are run on the other pairs
                        loss = tried_on(0, 1, tried)
                        keep = (loss + cost(tried)).topk(self.e_screen, dim=1, largest=False).indices
                        tried = tried.gather(1, keep)
                        loss = loss.gather(1, keep) + tried_on(1, e, tried)
                    else:
                        loss = tried_on(0, e, tried)
                    loss = loss + cost(tried) + self.jitter * torch.rand_like(loss)
                    best = tried.gather(1, loss.argmin(dim=1, keepdim=True)).squeeze(1)
                    agrees = (chosen[rows] == best).float().mean()
                    em[rows] = best
                    chosen = torch.where(single, em, chosen)
                    firsts = torch.bincount(best, minlength=size).float() / len(rows)
                    self.usage.mul_(self.usage_decay).add_((1 - self.usage_decay) * firsts)
                    dead = self.usage < self.dead_share / size
                    self.bonus.copy_(torch.where(dead, (self.bonus + self.bonus_step).clamp(max=self.bonus_cap), torch.zeros_like(self.bonus)))
                chosen = torch.where(dream[active] & (dream_length[active] > t), dream_codes[active, t], chosen)
                executed[active, t] = chosen
            named_loss = F.cross_entropy(self.programmer_scale * similarity, spread(chosen), reduction="none")
            naming.append((pairs, named_loss))
            if t == 0:                                                      # the executor learns from the first step here
                first_logits = self.run_code(cur, ctx, spread(chosen))
                grid = first_logits.argmax(dim=-1)
                grids.append(grid)
            else:                                                           # later steps only make the grids; the stopped episodes keep their first
                with torch.no_grad():
                    grid = self.run_code(cur, ctx, spread(chosen)).argmax(dim=-1)
                    grids.append(grids[0].index_copy(0, pairs, grid))
            with torch.no_grad():
                cur = self.encoder(grid)                                    # only a grid passes to the next step
        while len(grids) < steps:
            grids.append(grids[0])

        with torch.no_grad():
            exact = torch.stack([(g == flat_y).flatten(1).all(dim=1).view(b, n).logical_or(~here).all(dim=1) for g in grids], dim=1)   # (B,T)
            whole = ~single & ~dream
            verified = whole & exact.any(dim=1)
            first = exact.float().argmax(dim=1)                                                       # the shortest verified length - 1
            length = torch.where(verified, first, torch.zeros_like(first))
            learns = single | verified                                                                # episodes the executor is trained on
            at = torch.arange(steps, device=device)[None]
            taught_dream = dream[:, None] & (at < dream_length[:, None]) & moved
            teach = (single[:, None] & (at == 0)) | taught_dream | (verified[:, None] & (at <= first[:, None]))
            weight = teach.float().repeat_interleave(n, dim=0) * there.flatten()[:, None]            # (M,T)
        self.last_lengths = length + 1
        # a verified program longer than one step is run again with the gradient, the grid passing straight through
        chosen_logits = first_logits
        longer = torch.nonzero(verified & (first > 0)).flatten()
        if len(longer):
            again = (longer[:, None] * n + across).flatten()
            state, ends, final = self.encoder(flat_x[again]), spread(first[longer]), None
            for t in range(int(first[longer].max()) + 1):
                logits = self.run_code(state, context[again], spread(executed[longer, t]))
                final = logits if final is None else torch.where((ends == t)[:, None, None, None], logits, final)
                state = self.through_grid(logits)
            chosen_logits = first_logits.index_copy(0, again, final.to(first_logits.dtype))
        total = torch.zeros((), device=device)
        for t, (where, named_loss) in enumerate(naming):
            share = weight[where, t]
            if bool((share > 0).any()):                                     # a step nobody is taught at is left out of the graph
                total = total + (named_loss * share).sum()
        programmer_loss = total / weight.sum().clamp(min=1.0)
        valid = there.flatten().bool() & spread(learns)
        with torch.no_grad():
            self.last = {
                "em_programmer": programmer_loss.detach(), "em_programmer_agrees": agrees, "em_price": self.price_scale(step),
                "em_codes_in_use": (self.usage > 0.1 / size).float().sum(), "em_usage_max": self.usage.max() * size,
                "em_one_step_exact": exact[single, 0].float().mean() if single.any() else torch.zeros((), device=device),
                "em_whole_verified": verified.float().sum() / whole.float().sum().clamp(min=1.0),
                "em_verified_length": (first[verified].float().mean() + 1) if verified.any() else torch.zeros((), device=device),
                "em_dreams": dream.float().mean(),
                "em_dream_named": (named == dream_codes)[taught_dream].float().mean() if taught_dream.any() else torch.zeros((), device=device),
                "em_whole_codes_named": named[whole].unique().numel() if whole.any() else 0,
            }
        code_norm = self.book.weight.detach().norm(dim=-1).mean()
        return NEOArcOutput([chosen_logits], flat_y, torch.zeros(len(flat_y), dtype=torch.bool, device=device), programmer_loss, code_norm, valid)


MODELS["neo_arc_em"] = NEOArcEM
