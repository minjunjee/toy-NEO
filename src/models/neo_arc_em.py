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
(`dead_share`, `bonus_step`, `bonus_cap`). With `protect_sources` (the train files that are a memory of earlier tasks), a code the
memory's episodes choose in a batch is held: an episode from another file may take it only when it already reproduces that
episode's pairs to within `reuse_nats` per pair, else it gets a code the memory does not use. M step: the executor is trained on the episode's pairs with the chosen code (the code
vector learns as the executor's conditioning input), and the programmer is trained to name that code: cross-entropy over a
softmax of `programmer_scale` times the cosine similarity between its proposal and every code. A pair's proposal is the mean of
the other pairs' proposals, as in neo_arc_l2t. The programmer gets no gradient from the executor.

Whole tasks (every other train file). The executor is not trained on a long program end to end (in the grid world that broke two
seeds of three). The program is the one the programmer names step by step, only a grid passing from a step to the next
(`reencode`, always on here). When some length reproduces every pair of the episode the program is verified by execution, and
only then the episode is trained: the executor on that program up to the shortest verified length, and the programmer on naming
its codes. An episode no program of known codes reproduces is left out; such tasks are what the wake's new codes and the sleep
are for (scripts/arc/wake_block.py). With `whole_as_one` such an episode is not left out but taken as one operation: its code is
chosen by execution as for the one-step episodes and the executor learns the whole task under that code. That is the rule the
sleep applies to the memory's tasks (a new resource where known codes fail), moved into training; the first runs without it
left the executor unable to do anything but one-step operations, and a new code fitted with the weights frozen reproduced the
pairs of 5 evaluation tasks of 210 (2026-12-14). It did not work: 256 codes cannot tell 7,350 tasks apart, whole tasks taken as one
operation were reproduced 0 to 2% of the time in training and the one-step operations lost 7 points.

With `whole_beam` > 0 a whole task gets what an episode of one operation gets, a choice by execution, but of a program and not
of one code (`find_programs`): a beam of programs, extended by the codes the programmer prefers and by a few random ones, is
run on the episode's pairs; the shortest program that reproduces every pair is chosen, or else the one that comes closest. The
executor is trained on that program end to end (the grid passing straight through between steps) and the programmer on naming
its codes. A sequence of codes has the capacity one code lacks, and which sequence a task gets is decided by what the sequences
do. Every tried episode is trained, verified or not.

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
                 usage_decay: float = 0.99, rows: int = 4096, e_pairs: int = 2, e_screen: int = 0, whole_as_one: bool = False, whole_beam: int = 0, whole_branch: int = 4, whole_random: int = 2, dream_share: float = 0.0, dream_from: int = 0, protect_sources: list | None = None, reuse_nats: float = 2.0, chain_replay: float = 0.0, chain_sources: list | None = None, der_alpha: float = 0.0, freeze_used_codes: bool = False,
                 ewc_path: str | None = None, ewc_lambda: float = 0.0, **kwargs) -> None:
        kwargs["reencode"] = True
        super().__init__(*args, **kwargs)
        if self.book is None or self.groups != 1:
            raise ValueError("neo_arc_em needs one codebook: codebook > 0, groups 1")
        self.candidates, self.programmer_scale, self.em_price, self.price_hold, self.price_off = candidates, programmer_scale, em_price, price_hold, price_off
        self.dead_share, self.bonus_step, self.bonus_cap, self.jitter, self.usage_decay, self.rows = dead_share, bonus_step, bonus_cap, jitter, usage_decay, rows
        self.dream_share, self.dream_from, self.e_pairs, self.e_screen, self.whole_as_one = dream_share, dream_from, e_pairs, e_screen, whole_as_one
        self.whole_beam, self.whole_branch, self.whole_random = whole_beam, whole_branch, whole_random
        self.protect_sources, self.reuse_nats = list(protect_sources or []), reuse_nats
        # chained replay: on the memory's episodes the frozen copy of the model the sleep started from runs one held code and then
        # another; the model learns to make the copy's end grid from the copy's middle grid, so a code keeps what it did on grids
        # other codes make (the drift of shared executors between phases). `chain_sources`: the memory's train files (default
        # protect_sources, or memory_sources of the selector model)
        self.chain_replay, self.chain_sources = chain_replay, list(chain_sources) if chain_sources else None
        # standard continual-learning baselines (the selector model calls them): der_alpha, the mean squared error between the logits
        # of one step and those of the copy the sleep started from, on the memory's rows (DER++ with replay); freeze_used_codes, the
        # code vectors in use when the sleep starts stay as they are; ewc_path and ewc_lambda, lambda/2 * sum F (w - w*)^2 with the
        # Fisher diagonal and anchor written by scripts/carc/fisher.py
        self.der_alpha, self.freeze_used_codes, self.ewc_path, self.ewc_lambda = der_alpha, freeze_used_codes, ewc_path, ewc_lambda
        if hasattr(self.executor, "table") and self.executor.table is None:
            # an executor with a low-rank change per code (EXECUTORS["lora_code"]) finds the code's index in the codebook
            object.__setattr__(self.executor, "table", lambda: self.book.weight)
        self.ready.fill_(True)                                             # the codebook is not put on the programmer's vectors
        self.register_buffer("bonus", torch.zeros(self.size))
        patch = getattr(self.encoder, "patch", 1)
        if patch > 1:                                                      # states are patches: the context is read by patches too
            self.context = type(self.encoder)(11, self.encoder.mix.out_features, patch)
            nn.init.zeros_(self.context.mix.weight)
            nn.init.zeros_(self.context.mix.bias)
        self.patched = patch > 1
        self.last: dict = {}

    def memory_files(self) -> list:
        return self.chain_sources or getattr(self, "memory_sources", None) or self.protect_sources

    def start_copy(self):
        """A frozen copy of the model as the sleep found it, taken at the first training step and kept outside the state_dict. The
        compiled forwards (trainer, compile parts) are attributes bound to this model, so they are left out of the copy."""
        if not hasattr(self, "_start_model"):
            import copy
            held = {}
            for name in ("programmer", "executor", "selector"):
                part = getattr(self, name, None)
                if part is not None and "forward" in part.__dict__:
                    held[name] = part.__dict__.pop("forward")
            selector = self.__dict__.pop("_start_selector", None)
            teacher = copy.deepcopy(self)
            for name, f in held.items():
                getattr(self, name).__dict__["forward"] = f
            if selector is not None:
                object.__setattr__(self, "_start_selector", selector)
            object.__setattr__(self, "_start_model", teacher.eval().requires_grad_(False))
        return self._start_model

    def hold_codes(self) -> None:
        """freeze_used_codes: at the first step the codes in use are noted; their vectors are put back before every step and their
        gradient is zeroed."""
        if not self.freeze_used_codes:
            return
        if not hasattr(self, "_frozen_codes"):
            rows = self.usage > 0.1 / self.size
            object.__setattr__(self, "_frozen_codes", (rows, self.book.weight.detach()[rows].clone()))
            self.book.weight.register_hook(lambda g: g.masked_fill(self._frozen_codes[0][:, None], 0.0))
        rows, saved = self._frozen_codes
        with torch.no_grad():
            self.book.weight[rows] = saved.to(self.book.weight.dtype)

    def ewc_penalty(self) -> Tensor:
        if not (self.ewc_path and self.ewc_lambda):
            return self.book.weight.new_zeros(())
        if not hasattr(self, "_ewc"):
            saved = torch.load(self.ewc_path, map_location=self.book.weight.device)
            object.__setattr__(self, "_ewc", saved)
        named = dict(self.named_parameters())
        total = self.book.weight.new_zeros((), dtype=torch.float32)
        for name, f in self._ewc["fisher"].items():
            if name in named:
                total = total + (f * (named[name].float() - self._ewc["anchor"][name]) ** 2).sum()
        return 0.5 * self.ewc_lambda * total

    @staticmethod
    def chain_partners(codes: Tensor) -> Tensor:
        """For every memory row, the code of a random other memory row with a different code; -1 when there is none."""
        out = torch.full_like(codes, -1)
        for i in range(len(codes)):
            other = torch.nonzero(codes != codes[i]).flatten()
            if len(other):
                out[i] = codes[other[torch.randint(len(other), (1,), device=codes.device)]]
        return out

    def chain_loss(self, layers: Tensor, context: Tensor, code_a: Tensor, code_b: Tensor) -> Tensor:
        """The copy runs code a then code b; the model runs code b on the copy's middle grid and learns the copy's end grid."""
        t = self.start_copy()
        with torch.no_grad():
            middle = t.run_code(t.encoder(layers), context, code_a).argmax(dim=-1)
            end = t.run_code(t.encoder(middle), context, code_b).argmax(dim=-1)
        logits = self.run_code(self.encoder(middle), context, code_b)
        return F.cross_entropy(logits.float().flatten(0, -2), end.flatten())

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

    @torch.no_grad()
    def find_programs(self, x: Tensor, goal: Tensor, ctx: Tensor, th: Tensor, cnt: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The E step of a whole task: programs are tried by execution and the one that explains the task best is returned.

        x, goal, ctx (r*n,S,S): the inputs, outputs and contexts of r episodes of n pairs; th (r,n) which pairs are there; cnt (r,1).
        A beam of `whole_beam` programs per episode. At every step each program is extended by the `whole_branch` codes the
        programmer prefers for its current grids (the grids of the episode's pairs, read together), a program's score is the sum of
        the log-preferences of its codes, the best `whole_beam - whole_random` extensions are kept and `whole_random` more are drawn
        at random (a random program in the beam, a random code), and all kept programs are run. A program that reproduces every pair
        is verified. Returned per episode: the program chosen (r,T), the index of its last step (r,), and whether it is verified.
        The shortest verified program wins (the highest score among several); with none, the program and length whose summed cell
        cross-entropy times mdl^length is smallest among all that were run."""
        r, n = th.shape
        steps, size, side, device = self.max_steps, self.size, x.shape[-1], x.device
        target = self.encoder(goal)
        rows = torch.arange(r, device=device)[:, None]
        grid = x.view(r, 1, n, side, side)
        score = torch.zeros(r, 1, device=device)
        program = torch.zeros(r, 1, 0, dtype=torch.long, device=device)
        best = torch.zeros(r, steps, dtype=torch.long, device=device)
        ends = torch.zeros(r, dtype=torch.long, device=device)
        least = torch.full((r,), float("inf"), device=device)
        verified = torch.zeros(r, dtype=torch.bool, device=device)
        present = th.bool()
        for t in range(steps):
            w = grid.shape[1]
            each = lambda a, width: a.view(r, 1, n, *a.shape[1:]).expand(r, width, n, *a.shape[1:]).flatten(0, 2)   # noqa: E731
            own = self.proposals(self.encoder(grid.flatten(0, 2)), each(target, w), each(ctx, w)).view(r, w, n, -1) * th[:, None, :, None]
            prefer = F.log_softmax(self.programmer_scale * self.similarity((own.sum(dim=2) / cnt[:, None]).flatten(0, 1)), dim=-1).view(r, w, size)
            top = prefer.topk(min(self.whole_branch, size), dim=2)
            total = (score[..., None] + top.values).flatten(1)                                   # (r, w*branch)
            pick = total.topk(min(max(self.whole_beam - self.whole_random, 1), total.shape[1]), dim=1)
            parent, code, kept = pick.indices // top.values.shape[2], top.indices.flatten(1).gather(1, pick.indices), pick.values
            if self.whole_random:
                any_parent = torch.randint(w, (r, self.whole_random), device=device)
                any_code = torch.randint(size, (r, self.whole_random), device=device)
                parent, code = torch.cat([parent, any_parent], dim=1), torch.cat([code, any_code], dim=1)
                kept = torch.cat([kept, score.gather(1, any_parent) + prefer[rows, any_parent, any_code]], dim=1)
            w = parent.shape[1]
            logits = self.run_code(self.encoder(grid[rows, parent].flatten(0, 2)), each(ctx, w), code[..., None].expand(r, w, n).flatten())
            made = logits.argmax(dim=-1).view(r, w, n, side, side)
            wanted = goal.view(r, 1, n, side, side).expand(r, w, n, side, side)
            loss = F.cross_entropy(logits.float().flatten(0, 2), wanted.flatten(), reduction="none").view(r, w, n, -1).sum(dim=-1)
            loss = (loss * th[:, None]).sum(dim=-1)                                              # (r,w): summed over the cells and the pairs
            exact = ((made == wanted).flatten(3).all(dim=-1) | ~present[:, None]).all(dim=-1)   # (r,w)
            program = torch.cat([program[rows, parent], code[..., None]], dim=2)
            found = exact.any(dim=1) & ~verified
            value = loss * self.mdl ** (t + 1)
            closest = value.argmin(dim=1)
            closer = (value.gather(1, closest[:, None]).squeeze(1) < least) & ~verified & ~found
            choice = torch.where(found, torch.where(exact, kept, torch.full_like(kept, float("-inf"))).argmax(dim=1), closest)
            update = found | closer
            best[update, : t + 1] = program[update, choice[update]]
            ends[update] = t
            least = torch.where(closer, value.gather(1, closest[:, None]).squeeze(1), least)
            verified = verified | found
            grid, score = made, kept
        return best, ends, verified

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

        across = torch.arange(n, device=device)[None]
        pairs_of = lambda rows: (rows[:, None] * n + across).flatten()      # noqa: E731  episodes -> their pairs
        one_rows, whole_rows = torch.nonzero(single).flatten(), torch.nonzero(~single).flatten()
        zero = torch.zeros((), device=device)
        chain_extra = zero
        length = torch.zeros(b, dtype=torch.long, device=device)            # the supervised step of every episode
        learns = single.clone()                                            # episodes the executor is trained on
        logits_out, targets_out, valid_out = [], [], []
        naming, weights = [], []                                           # the programmer's losses and their weights, piece by piece
        report = {"held_codes": zero, "agrees": zero, "one_exact": zero, "whole_as_one_exact": zero, "verified": zero, "verified_length": zero, "dreams": zero, "dream_named": zero,
                  "whole_codes": 0, "whole_exact": zero}

        # 1. whole tasks. A fixed share of them are dreams; the others are tried with the programmer's own program, without gradient
        dreaming = self.dream_share > 0 and step >= self.dream_from
        dreams = int(round(self.dream_share * len(whole_rows))) if dreaming else 0
        order = whole_rows[torch.randperm(len(whole_rows), device=device)]
        dream_rows, try_rows = order[:dreams], order[dreams:]
        if len(try_rows):
            r, at = len(try_rows), pairs_of(try_rows)
            ctx, th, cnt, goal = context[at], there[try_rows], count[try_rows], flat_y[at]
            if self.whole_beam:
                program, first, verified = self.find_programs(flat_x[at], goal, ctx, th, cnt)
                report["verified"] = verified.float().mean()
                report["verified_length"] = first.float().mean() + 1
                report["whole_codes"] = program.unique().numel()
            with torch.no_grad():
                cur, tgt = self.encoder(flat_x[at]), self.encoder(goal)
                exact = torch.zeros(r, steps, dtype=torch.bool, device=device)
                if not self.whole_beam:
                    program = torch.zeros(r, steps, dtype=torch.long, device=device)
                for t in range(steps if not self.whole_beam else 0):
                    own = self.proposals(cur, tgt, ctx).view(r, n, -1) * th[..., None]
                    program[:, t] = self.similarity(own.sum(dim=1) / cnt).argmax(dim=-1)           # the code the programmer names
                    grid = self.run_code(cur, ctx, spread(program[:, t])).argmax(dim=-1)
                    exact[:, t] = ((grid == goal).flatten(1).all(dim=1).view(r, n) | ~th.bool()).all(dim=1)
                    cur = self.encoder(grid)                                # only a grid passes to the next step
                if not self.whole_beam:
                    verified = exact.any(dim=1)
                    first = exact.float().argmax(dim=1)                     # the shortest verified length - 1
                    report["verified"] = verified.float().mean()
                    report["verified_length"] = (first[verified].float().mean() + 1) if verified.any() else zero
                    report["whole_codes"] = program.unique().numel()
        if not len(try_rows):
            verified = torch.zeros(0, dtype=torch.bool, device=device)
        if self.whole_as_one and len(try_rows) and bool((~verified).any()):
            # a task no program of known codes reproduces is taken as one operation: its code is chosen by execution below
            one_rows = torch.cat([one_rows, try_rows[~verified]])
            learns[try_rows[~verified]] = True
        # 2. episodes of one operation: the code is chosen by execution, the executor and the programmer learn it
        if len(one_rows):
            at = pairs_of(one_rows)
            cur, tgt, ctx, th, cnt = self.encoder(flat_x[at]), self.encoder(flat_y[at]), context[at], there[one_rows], count[one_rows]
            own = self.proposals(cur, tgt, ctx).view(len(one_rows), n, -1) * th[..., None]
            others = (own.sum(dim=1, keepdim=True) - own) / (cnt - 1).clamp(min=1)[..., None]        # the other pairs' mean
            similarity = self.similarity(others.flatten(0, 1))                                        # (pairs,K)
            with torch.no_grad():
                prefers = self.similarity(own.sum(dim=1) / cnt)                                      # (episodes,K): the whole episode's proposal
                if self.candidates and self.candidates < size:
                    near = prefers.topk(self.candidates // 2, dim=1).indices
                    tried = torch.cat([near, torch.randint(size, (len(one_rows), self.candidates - near.shape[1]), device=device)], dim=1)
                else:
                    tried = torch.arange(size, device=device).expand(len(one_rows), size)
                e = min(self.e_pairs, n) if self.e_pairs else n                                      # pairs of an episode the codes are tried on
                cost = lambda codes: self.price_scale(step) * (self.usage[codes] * size - 1.0) - self.bonus[codes]   # noqa: E731
                source = self.with_context(cur, ctx).view(len(one_rows), n, *cur.shape[1:])
                goal = flat_y[at].view(len(one_rows), n, *flat_y.shape[1:])

                def tried_on(first: int, last: int, codes: Tensor) -> Tensor:                        # pairs first..last-1 of every episode, summed
                    loss = self.try_codes(source[:, first:last].flatten(0, 1), goal[:, first:last].flatten(0, 1), codes.repeat_interleave(last - first, dim=0))
                    return (loss.view(len(one_rows), last - first, -1) * th[:, first:last, None]).sum(dim=1)
                if self.e_screen and e > 1 and tried.shape[1] > self.e_screen:
                    # every code on the first pair; only the `e_screen` codes that fit it best are run on the other pairs
                    loss = tried_on(0, 1, tried)
                    keep = (loss + cost(tried)).topk(self.e_screen, dim=1, largest=False).indices
                    tried = tried.gather(1, keep)
                    loss = loss.gather(1, keep) + tried_on(1, e, tried)
                else:
                    loss = tried_on(0, e, tried)
                raw = loss
                loss = loss + cost(tried) + self.jitter * torch.rand_like(loss)
                best = tried.gather(1, loss.argmin(dim=1, keepdim=True)).squeeze(1)
                if self.protect_sources and "source" in batch:
                    # a code the memory's episodes choose is held: another episode may take it only when it already reproduces that
                    # episode (reuse), never to be bent into something else; otherwise it gets a code the memory does not use
                    memory = torch.isin(batch["source"][one_rows], torch.tensor(self.protect_sources, device=device))
                    if memory.any() and (~memory).any():
                        held = torch.zeros(size, dtype=torch.bool, device=device)
                        held[best[memory]] = True
                        taken = held[tried] & (raw > self.reuse_nats * e) & ~memory[:, None]
                        taken = taken & ~taken.all(dim=1, keepdim=True)          # an episode every code is barred from keeps its own best
                        loss = loss.masked_fill(taken, float("inf"))
                        best = tried.gather(1, loss.argmin(dim=1, keepdim=True)).squeeze(1)
                        report["held_codes"] = held.float().sum()
                report["agrees"] = (prefers.argmax(dim=-1) == best).float().mean()
                firsts = torch.bincount(best, minlength=size).float() / len(one_rows)
                self.usage.mul_(self.usage_decay).add_((1 - self.usage_decay) * firsts)
                dead = self.usage < self.dead_share / size
                self.bonus.copy_(torch.where(dead, (self.bonus + self.bonus_step).clamp(max=self.bonus_cap), torch.zeros_like(self.bonus)))
            logits = self.run_code(cur, ctx, spread(best))
            if self.chain_replay and "source" in batch and self.memory_files():
                memory = torch.isin(batch["source"][one_rows], torch.tensor(self.memory_files(), device=device))
                if int(memory.sum()) >= 2:
                    partner = self.chain_partners(best[memory])
                    ok = partner >= 0
                    if ok.any():
                        rows_m = at.view(len(one_rows), n)[memory][ok]                       # (G,n) pair rows
                        live = th[memory][ok].bool().flatten()
                        chain_extra = chain_extra + self.chain_replay * self.chain_loss(flat_x[rows_m.flatten()][live], context[rows_m.flatten()][live],
                                                                                         best[memory][ok].repeat_interleave(n)[live], partner[ok].repeat_interleave(n)[live])
                        report["chain_replay"] = chain_extra.detach()
            logits_out.append(logits); targets_out.append(flat_y[at]); valid_out.append(th.flatten().bool())
            naming.append(F.cross_entropy(self.programmer_scale * similarity, spread(best), reduction="none")); weights.append(th.flatten())
            with torch.no_grad():
                done = ((logits.argmax(dim=-1) == flat_y[at]).flatten(1).all(dim=1).view(-1, n) | ~th.bool()).all(dim=1).float()
                shown = int(single.sum())                                   # the episodes that show one operation come first
                report["one_exact"] = done[:shown].mean() if shown else zero
                report["whole_as_one_exact"] = done[shown:].mean() if len(done) > shown else zero

        if len(dream_rows):
            d, at = len(dream_rows), pairs_of(dream_rows)
            x_d, ctx, here_d = flat_x[at], context[at], here[dream_rows]
            with torch.no_grad():                                           # a random program of codes in use, run on the inputs
                lengths = torch.randint(1, steps + 1, (d,), device=device)
                codes = torch.multinomial(self.usage.float().clamp(min=1e-8), d * steps, replacement=True).view(d, steps)
                grid, last, before = x_d, x_d, []
                moved = torch.zeros(d, steps, dtype=torch.bool, device=device)
                for t in range(steps):
                    before.append(grid)
                    made = self.run_code(self.encoder(grid), ctx, spread(codes[:, t])).argmax(dim=-1)
                    moved[:, t] = ((made != grid).flatten(1).any(dim=1).view(d, n) & here_d).any(dim=1)
                    last = torch.where(spread(lengths == t + 1)[:, None, None], made, last)
                    grid = made
                differs = ((last != x_d).flatten(1).any(dim=1).view(d, n) & here_d).float().sum(dim=1) >= 0.5 * here_d.float().sum(dim=1)
                taught = differs[:, None] & (torch.arange(steps, device=device)[None] < lengths[:, None]) & moved        # (d,T)
                current = self.encoder(torch.stack(before, dim=1).flatten(0, 1))                  # (d*n*T, L, dim): the grid before every step
            # the programmer names every step's code from the grid before it and the dream's last grid; no executor is trained
            target = self.encoder(last).repeat_interleave(steps, dim=0)
            own = self.proposals(current, target, ctx.repeat_interleave(steps, dim=0)).view(d, n, steps, -1) * here_d[:, :, None, None]
            cnt = here_d.float().sum(dim=1)[:, None, None, None]
            others = (own.sum(dim=1, keepdim=True) - own) / (cnt - 1).clamp(min=1)
            similarity = self.similarity(others.flatten(0, 2)).view(d, n, steps, -1)
            label = codes[:, None, :].expand(d, n, steps)
            naming.append(F.cross_entropy(self.programmer_scale * similarity.flatten(0, 2), label.flatten(), reduction="none"))
            weights.append((taught[:, None, :] & here_d[:, :, None]).float().flatten())
            with torch.no_grad():
                names = self.similarity((own.sum(dim=1) / cnt[:, 0]).flatten(0, 1)).argmax(dim=-1).view(d, steps)
                report["dreams"] = differs.float().sum() / b
                report["dream_named"] = (names == codes)[taught].float().mean() if taught.any() else zero
        taken = torch.ones_like(verified) if self.whole_beam else verified     # with a beam the best program found is learned, verified or not
        if bool(taken.any()):
            # the chosen program is run again with the gradient, the grid passing straight through: the executor learns it up to its
            # length and the programmer learns to name its codes
            rows = try_rows[taken]
            at = pairs_of(rows)
            ctx, th, cnt, goal, ends, codes = context[at], there[rows], count[rows], flat_y[at], first[taken], program[taken]
            state, tgt, final = self.encoder(flat_x[at]), self.encoder(goal), None
            for t in range(int(ends.max()) + 1):
                own = self.proposals(state, tgt, ctx).view(len(rows), n, -1) * th[..., None]
                others = (own.sum(dim=1, keepdim=True) - own) / (cnt - 1).clamp(min=1)[..., None]
                naming.append(F.cross_entropy(self.programmer_scale * self.similarity(others.flatten(0, 1)), spread(codes[:, t]), reduction="none"))
                weights.append(th.flatten() * spread(ends >= t).float())
                logits = self.run_code(state, ctx, spread(codes[:, t]))
                final = logits if final is None else torch.where(spread(ends == t)[:, None, None, None], logits, final)
                state = self.through_grid(logits)
            logits_out.append(final); targets_out.append(goal); valid_out.append(th.flatten().bool())
            length[rows] = ends
            learns[rows] = True
            with torch.no_grad():
                report["whole_exact"] = ((final.argmax(dim=-1) == goal).flatten(1).all(dim=1).view(-1, n) | ~th.bool()).all(dim=1).float().mean()

        self.last_lengths = length + 1
        weight = torch.cat(weights) if weights else zero[None]
        programmer_loss = (torch.cat(naming) * weight).sum() / weight.sum().clamp(min=1.0) if naming else zero
        programmer_loss = programmer_loss + chain_extra
        if logits_out:
            logits, targets, valid = torch.cat([lg.float() for lg in logits_out]), torch.cat(targets_out), torch.cat(valid_out)
        else:                                                               # nothing for the executor to learn from in this batch
            logits = torch.zeros(1, *flat_y.shape[1:], 11, device=device)
            targets, valid = flat_y[:1], torch.zeros(1, dtype=torch.bool, device=device)
        self.last = {
            "em_programmer": programmer_loss.detach(), "em_programmer_agrees": report["agrees"], "em_price": self.price_scale(step),
            "em_codes_in_use": (self.usage > 0.1 / size).float().sum(), "em_usage_max": self.usage.max() * size,
            "em_one_step_exact": report["one_exact"], "em_whole_as_one_exact": report["whole_as_one_exact"],
            "em_whole_verified": report["verified"], "em_verified_length": report["verified_length"], "em_whole_exact": report["whole_exact"],
            "em_dreams": report["dreams"], "em_dream_named": report["dream_named"], "em_whole_codes_named": report["whole_codes"],
            "trained_share": (there.flatten().bool() & spread(learns)).float().mean(), "em_held_codes": report["held_codes"],
            "em_chain_replay": chain_extra.detach(),
        }
        code_norm = self.book.weight.detach().norm(dim=-1).mean()
        return NEOArcOutput([logits], targets, torch.zeros(len(targets), dtype=torch.bool, device=device), programmer_loss, code_norm, valid)

MODELS["neo_arc_em"] = NEOArcEM
