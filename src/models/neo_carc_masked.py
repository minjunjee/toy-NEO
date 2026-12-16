"""Hard EM on whole grids with a learned mask of what a step attends to, in place of the rule that cuts grids into objects.
Registered as MODELS["neo_carc_masked"].

MODELS["neo_arc_em"] on Compositional-ARC is given, by a rule (scripts/carc/prepare_carc.py), the object of a grid that changed.
Here nothing is cut by a rule. A selector reads the grid and a few other inputs of the same episode and gives every cell a
weight m in [0,1]. The step then
  sees only what is selected:  state = m * E(x) + (1 - m) * E(background);
  leaves the rest where it was: where the executor's output says background, the cell takes what was not selected,
      p = (1 - p_bg) * p_out + p_bg * ((1 - m) * onehot(x) + m * p_out).
The selector is trained by nothing but the cell cross-entropy of the output and a small cost on selected cells (`sparsity`):
no mask is ever given, neither a change mask nor connected components. `decide` adds a cost on weights between 0 and 1,
rising from step `decide_from` over `decide_over` steps (from the start it pushes every weight to 1 before a mask has formed).
With `hard`, the step and the recomposition use the cells whose weight is above one half, as at test time, with the gradient of
the soft weights (straight through): trained with soft weights, the executor saw 0.9 of a cell where the test shows all of it.
With `hard_fixed` the same cut cells are used but no gradient reaches the selector: for a short second stage started from a model
trained with soft weights, so the executor adapts to the test-time input once the selector has formed (straight through from
the start let one seed stop selecting the changing object). With `cut_target` the step is trained on the output the test compares
with: the cells the selector left out are cleared, nothing is laid back. Why a mask should form: an object that stays is copied
exactly by leaving it unselected, which costs nothing, and an object that moves has to be selected or its old place is laid
back over the answer.

Episodes are pairs that show one transformation (DATASETS["carc_groups"]); the code of an episode is chosen by execution over
the whole codebook, as in neo_arc_em, with the recomposed output. At test time the mask is made hard and the selected part is
what the model's steps run on (scripts/carc/eval_systematicity.py --selector).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from core.registry import MODELS
from models.neo_arc import NEOArcOutput
from models.neo_arc_em import NEOArcEM


class Selector(nn.Module):
    """(N,S,S) grids and (N,K,S,S) other inputs of their episodes -> (N,S,S) logits of the cells a step attends to."""

    def __init__(self, size: int, width: int = 64, heads: int = 4, layers: int = 2) -> None:
        super().__init__()
        self.own, self.other = nn.Embedding(11, width), nn.Embedding(11, width)
        self.place = nn.Parameter(torch.zeros(size * size, width))
        nn.init.normal_(self.place, std=0.02)
        block = lambda: nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)  # noqa: E731
        self.views = nn.TransformerEncoder(block(), 1, enable_nested_tensor=False)       # one cell seen in the grid and in the other inputs
        self.cells = nn.TransformerEncoder(block(), layers, enable_nested_tensor=False)  # the cells of the grid
        self.head = nn.Linear(width, 1)
        nn.init.constant_(self.head.bias, 2.0)                                           # start by selecting everything

    def forward(self, grid: Tensor, others: Tensor) -> Tensor:
        n, size = grid.shape[0], grid.shape[-1]
        seen = torch.cat([self.own(grid.flatten(1))[:, :, None], self.other(others.flatten(2)).transpose(1, 2)], dim=2)   # (N,L,1+K,w)
        cell = self.views(seen.flatten(0, 1))[:, 0].view(n, size * size, -1) + self.place
        return self.head(self.cells(cell)).view(n, size, size)


class NEOCarcMasked(NEOArcEM):
    def __init__(self, *args, sparsity: float = 0.02, decide: float = 0.0, decide_from: int = 0, decide_over: int = 4000, selector_width: int = 64, hard: bool = False, hard_fixed: bool = False, cut_target: bool = False, context_zero: bool = False, keep_masks: float = 0.0, memory_sources: list | None = None, dream_old: float = 0.0, dream_keep: float = 0.0, dream_rows: float = 0.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.dream_old, self.dream_keep = dream_old, dream_keep     # replay with no stored group of earlier phases (see forward)
        self.dream_rows = dream_rows                                # replay with no memory, as memory groups (dream_groups)
        self.sparsity, self.decide, self.decide_from, self.decide_over, self.hard, self.hard_fixed = sparsity, decide, decide_from, decide_over, hard, hard_fixed
        self.cut_target, self.context_zero = cut_target, context_zero
        self.keep_masks = keep_masks          # with a memory (`protect_sources`): its groups keep the masks of the selector the sleep started from
        self.memory_sources = list(memory_sources) if memory_sources else None   # which train files are the memory for keep_masks; default protect_sources
        self.selector = Selector(self.decoder.spatial[0] if hasattr(self.decoder, "spatial") else kwargs["decoder"]["spatial"][0], selector_width)

    @torch.no_grad()
    def dream_groups(self, x: Tensor, y: Tensor, others: Tensor, batch: dict):
        """Replay with no memory, as memory groups. For a share `dream_rows` of the batch's groups, the copy the sleep started from cuts
        the same inputs with its own selector, runs the object through one code it used (usage above 0.1/K when the sleep started), one
        code per group, and lays the rest of the grid back; its outputs become the targets of extra groups marked as memory (source 1).
        These groups then go through the E step and the code usage as stored groups do, so an old transformation can move to another
        code when a new kind takes its code, and the codes they choose stay in use for the next sleep. With dream_old the copy's logits
        were pulled on whatever code it had used, and a new kind that took that code (all 16 were in use after phase 1) learned it on
        soft cuts while the old behaviour held on hard cuts: phase 2 made no mirror code (12-17 06:53)."""
        t = self.start_copy()
        if not hasattr(self, "_old_codes"):
            object.__setattr__(self, "_old_codes", torch.nonzero(t.usage > 0.1 / self.size).flatten())
        old = self._old_codes
        b, n = x.shape[0], x.shape[1]
        nd = int(round(b * self.dream_rows))
        if nd == 0 or len(old) == 0:
            return x, y, others, batch
        xd, od = x[:nd], others[:nd]
        xf = xd.flatten(0, 1)
        hard = (t.select(xf, od.repeat_interleave(n, dim=0)) > 0.5).float()
        layer = torch.where((hard > 0) & (xf != 0), xf, torch.zeros_like(xf))
        ctx = torch.zeros_like(layer) if self.context_zero else xf
        code = old[torch.randint(len(old), (nd,), device=x.device)].repeat_interleave(n)
        yd = t.recompose(t.run_code(t.encoder(layer), ctx, code), hard, xf).argmax(dim=-1).view_as(xd)
        batch = dict(batch)
        if "source" in batch:
            src = batch["source"]
            batch["source"] = torch.cat([src, torch.ones(nd, dtype=src.dtype, device=src.device)])
        return torch.cat([x, xd]), torch.cat([y, yd.to(y.dtype)]), torch.cat([others, od]), batch

    def select(self, grid: Tensor, others: Tensor) -> Tensor:
        """The weight of every cell, in [0,1]."""
        return torch.sigmoid(self.selector(grid, others).float())

    def recompose(self, logits: Tensor, m: Tensor, grid: Tensor) -> Tensor:
        """Logits of a step (R,S,S,V), weights (R,S,S), the whole input (R,S,S) -> log-probabilities with the unselected part laid back."""
        p = torch.softmax(logits.float(), dim=-1)
        stays = (1 - m)[..., None] * F.one_hot(grid, p.shape[-1]).float() + m[..., None] * p
        background = p[..., :1]
        return torch.log(((1 - background) * p + background * stays).clamp(min=1e-8))

    def forward(self, batch: dict, step: int = 0) -> NEOArcOutput:
        if not self.training:
            return super().forward(batch, step)
        self.hold_codes()
        x, y, others = batch["inputs"], batch["outputs"], batch["supports"]
        if self.dream_rows:
            x, y, others, batch = self.dream_groups(x, y, others, batch)
        b, n, size = x.shape[0], x.shape[1], x.shape[-1]
        k, device = self.size, x.device
        xf, yf = x.flatten(0, 1), y.flatten(0, 1)
        soft = self.select(xf, others.repeat_interleave(n, dim=0))                                    # (M,S,S)
        keep = soft.new_zeros(())
        mem_src = self.memory_sources or self.protect_sources
        if self.keep_masks and mem_src and "source" in batch:
            # the selector is shared by every kind, as the executor is; on the memory's groups its cut is held near the cut of
            # the selector this sleep started from (a copy taken at the first step, outside the state_dict), so learning a new kind
            # cannot move how the objects of the old kinds are picked
            if not hasattr(self, "_start_selector"):
                import copy
                object.__setattr__(self, "_start_selector", copy.deepcopy(self.selector).eval().requires_grad_(False))
            memory = torch.isin(batch["source"].to(x.device), torch.tensor(mem_src, device=x.device)).repeat_interleave(n)
            if memory.any():
                with torch.no_grad():
                    before = torch.sigmoid(self._start_selector(xf[memory], others.repeat_interleave(n, dim=0)[memory]).float())
                now = soft[memory].float().clamp(1e-6, 1 - 1e-6)                                      # cross-entropy written out: the fused one refuses autocast
                keep = self.keep_masks * -(before * now.log() + (1 - before) * (1 - now).log()).mean()
        # with `hard` a step sees exactly what it sees at test time, the cells above one half, and the gradient passes as if it were soft
        if self.hard_fixed:                      # the selector is left as it is; the step learns from exactly what it sees at test time
            m = (soft.detach() > 0.5).float()
        else:
            m = ((soft > 0.5).float() + soft - soft.detach()) if self.hard else soft
        mix = m.flatten(1)[..., None]
        if self.cut_target:                      # the output the test compares with: what the selector left out is cleared, nothing is laid back
            yf = torch.where((xf != 0) & (m.detach() < 0.5), torch.zeros_like(yf), yf)
            compose = lambda logits, weights, grid: torch.log_softmax(logits.float(), dim=-1)  # noqa: E731
        else:
            compose = self.recompose
        state = mix * self.encoder(xf) + (1 - mix) * self.encoder(torch.zeros_like(xf))
        source = self.with_context(state.to(self.encoder(xf).dtype), torch.zeros_like(xf) if self.context_zero else xf)   # with `context_zero` a step sees nothing of the original input
        with torch.no_grad():                                                                         # E step: every code, on the recomposed output
            rows = len(xf)
            code = torch.arange(k, device=device).repeat(rows)
            grow = lambda t: t.repeat_interleave(k, dim=0)                                            # noqa: E731
            cost = []
            for start in range(0, rows * k, self.rows):
                piece = slice(start, start + self.rows)
                src = grow(source.detach())[piece]
                logits = self.decoder(self.executor(src, self.book.weight[code[piece]][:, None].to(src.dtype)))
                logp = compose(logits, grow(m.detach())[piece], grow(xf)[piece])
                cost.append(F.nll_loss(logp.flatten(0, 2), grow(yf)[piece].flatten(), reduction="none").view(logp.shape[0], -1).sum(dim=1))
            cost = torch.cat(cost).view(b, n, k).sum(dim=1)                                           # (B,K)
            raw = cost
            cost = cost + self.price_scale(step) * (self.usage * k - 1.0) - self.bonus + self.jitter * torch.rand_like(cost)
            best = cost.argmin(dim=1)
            if self.protect_sources and "source" in batch:
                # as in neo_arc_em: a code the memory's groups choose is held; another group may take it only when it already
                # reproduces that group to within `reuse_nats` per pair, otherwise it gets a code the memory does not use
                memory = torch.isin(batch["source"].to(device), torch.tensor(self.protect_sources, device=device))
                if memory.any() and (~memory).any():
                    held = torch.zeros(k, dtype=torch.bool, device=device)
                    held[best[memory]] = True
                    taken = held[None, :] & (raw > self.reuse_nats * n) & ~memory[:, None]
                    taken = taken & ~taken.all(dim=1, keepdim=True)              # a group every code is barred from keeps its own best
                    best = cost.masked_fill(taken, float("inf")).argmin(dim=1)
            firsts = torch.bincount(best, minlength=k).float() / b
            self.usage.mul_(self.usage_decay).add_((1 - self.usage_decay) * firsts)
            dead = self.usage < self.dead_share / k
            self.bonus.copy_(torch.where(dead, (self.bonus + self.bonus_step).clamp(max=self.bonus_cap), torch.zeros_like(self.bonus)))
        logits = self.decoder(self.executor(source, self.book.weight[best.repeat_interleave(n)][:, None].to(source.dtype)))
        logp = compose(logits, m, xf)
        there = xf != 0
        selected = (soft * there).sum() / there.sum().clamp(min=1)
        between = (soft * (1 - soft) * there).sum() / there.sum().clamp(min=1)                       # 0 when every cell is selected or not
        with torch.no_grad():
            right = (logp.argmax(dim=-1) == yf).flatten(1).all(dim=1)
            changed = (xf != yf) & there                                                              # cells of the input that the output changes
            kept = (xf == yf) & there
            self.last = {"em_one_step_exact": right.float().mean(), "em_codes_in_use": (self.usage > 0.1 / k).float().sum(), "em_price": logp.new_tensor(self.price_scale(step)),
                         "mask_selected": selected.detach(), "mask_on_changed": (m * changed).sum() / changed.sum().clamp(min=1), "mask_on_kept": (m * kept).sum() / kept.sum().clamp(min=1),
                         "mask_undecided": (((m > 0.1) & (m < 0.9)) & there).float().sum() / there.sum().clamp(min=1), "mask_keep": keep.detach()}
        chain = soft.new_zeros(())
        if self.chain_replay and "source" in batch and self.memory_files():
            # chained replay (neo_arc_em.chain_loss) on the memory's groups: the object the selector picks, run through the group's code
            # and then another memory group's code by the copy the sleep started from; the model runs the second code on that middle grid
            memg = torch.isin(batch["source"].to(device), torch.tensor(self.memory_files(), device=device))
            if int(memg.sum()) >= 2:
                partner = self.chain_partners(best[memg])
                ok = partner >= 0
                if ok.any():
                    gi = torch.nonzero(memg).flatten()[ok]
                    rows_m = (gi[:, None] * n + torch.arange(n, device=device)).flatten()
                    layer = torch.where((soft.detach()[rows_m] > 0.5) & (xf[rows_m] != 0), xf[rows_m], torch.zeros_like(xf[rows_m]))
                    ctx = torch.zeros_like(layer) if self.context_zero else xf[rows_m]
                    chain = self.chain_replay * self.chain_loss(layer, ctx, best[gi].repeat_interleave(n), partner[ok].repeat_interleave(n))
            self.last["chain_replay"] = chain.detach()
        der = soft.new_zeros(())
        if self.der_alpha and "source" in batch and self.memory_files():
            # DER++ on the memory's rows: the logits of one step with the group's code are pulled to those of the copy the sleep started from
            memg = torch.isin(batch["source"].to(device), torch.tensor(self.memory_files(), device=device))
            if memg.any():
                gi = torch.nonzero(memg).flatten()
                rows_m = (gi[:, None] * n + torch.arange(n, device=device)).flatten()
                layer = torch.where((soft.detach()[rows_m] > 0.5) & (xf[rows_m] != 0), xf[rows_m], torch.zeros_like(xf[rows_m]))
                ctx = torch.zeros_like(layer) if self.context_zero else xf[rows_m]
                t = self.start_copy()
                code_m = best[gi].repeat_interleave(n)
                with torch.no_grad():
                    target = t.run_code(t.encoder(layer), ctx, code_m).float()
                der = self.der_alpha * F.mse_loss(self.run_code(self.encoder(layer), ctx, code_m).float(), target)
            self.last["der"] = der.detach()
        dream = soft.new_zeros(())
        if self.dream_old:
            # replay with no memory: no group of an earlier phase is stored. The copy the sleep started from cuts this batch's own inputs
            # with its selector and runs the object through a code it used (usage above 0.1/K when the sleep started; no labels of the
            # transformations), one code drawn per group; the model's logits for the same object and code are pulled to the copy's
            # (as DER++ does on stored groups). With dream_keep the selector's cut of these inputs is also held near the copy's cut.
            t = self.start_copy()
            if not hasattr(self, "_old_codes"):
                object.__setattr__(self, "_old_codes", torch.nonzero(t.usage > 0.1 / k).flatten())
            old = self._old_codes
            if len(old):
                with torch.no_grad():
                    before = t.select(xf, others.repeat_interleave(n, dim=0))
                    layer = torch.where((before > 0.5) & (xf != 0), xf, torch.zeros_like(xf))
                    ctx = torch.zeros_like(layer) if self.context_zero else xf
                    code_d = old[torch.randint(len(old), (b,), device=device)].repeat_interleave(n)
                    target = t.run_code(t.encoder(layer), ctx, code_d).float()
                dream = self.dream_old * F.mse_loss(self.run_code(self.encoder(layer), ctx, code_d).float(), target)
                if self.dream_keep:
                    now = soft.float().clamp(1e-6, 1 - 1e-6)
                    dream = dream + self.dream_keep * -(before * now.log() + (1 - before) * (1 - now).log()).mean()
            self.last["dream_old"] = dream.detach()
        ewc = self.ewc_penalty()
        if self.ewc_lambda:
            self.last["ewc"] = ewc.detach()
        code_norm = self.book.weight.detach().norm(dim=-1).mean()
        rows = len(xf)
        return NEOArcOutput([logp], yf, torch.zeros(rows, dtype=torch.bool, device=device), self.sparsity * selected + self.decide * min(1.0, max(0.0, (step - self.decide_from) / max(1, self.decide_over))) * between + keep + chain + der + dream + ewc, code_norm, torch.ones(rows, dtype=torch.bool, device=device))


MODELS["neo_carc_masked"] = NEOCarcMasked
