"""Writes the changes of PLAN.md into plan/tree/src, a copy of sequence/b/src (the installed bank tree plus the two-grids patch). Every old text has to be there exactly once."""
from pathlib import Path
B = Path(__file__).resolve().parent / "tree/src"
def edit(name, *pairs):
    t = (B / name).read_text()
    for old, new in pairs:
        assert t.count(old) == 1, (name, t.count(old), old[:90])
        t = t.replace(old, new)
    (B / name).write_text(t)

edit("common.py",
("""BESIDE = 1000  # added to the number""", """# What the added steps are. off: two_grids.py's own. list: halves of the ARC training tasks' programs, each asked alone, with the chosen cells written down between them (parts_practice.py).
# told: the control, the same rules in one go from picture to answer, never an answer with marks. Both use a token more: 14, an empty cell of a marking.
# MDLARC_NEO_PARTS_SHARE: the share that these steps have in the loss of the answers, whatever their number of tokens; the other sequences keep their weights among themselves.
PARTS = os.environ.get("MDLARC_NEO_PARTS", "off")
PARTS_SHARE = float(os.environ.get("MDLARC_NEO_PARTS_SHARE", "0"))
EMPTY_TOKEN_ID = 14
if PARTS not in ("off", "list", "told") or (PARTS != "off") != (0 < PARTS_SHARE < 1) or (PARTS != "off" and not TWO_GRIDS):
    raise ValueError("MDLARC_NEO_PARTS is off, list or told; list and told need MDLARC_NEO_TWO_GRIDS, a number of steps a batch, and MDLARC_NEO_PARTS_SHARE between 0 and 1.")
if PARTS != "off":
    VOCAB_SIZE = 15
BESIDE = 1000  # added to the number"""),
("""    if value not in range(10):
        raise ValueError(f"Grid values""", """    if value not in range(10) and not (value == EMPTY_TOKEN_ID and PARTS != "off"):
        raise ValueError(f"Grid values"""),
("""        from two_grids import sequence as step
        added += [""", """        if PARTS != "off":
            from parts_practice import sequence as step
        else:
            from two_grids import sequence as step
        added += ["""),
("""        plan["exec_layout"]["early"] = torch.repeat_interleave(torch.tensor(asked_early), seq_lengths.long())[plan["exec_rows"]]
""", """        plan["exec_layout"]["early"] = torch.repeat_interleave(torch.tensor(asked_early), seq_lengths.long())[plan["exec_rows"]]
    steps_here = min(len(views), getattr(dataset, "two_grids", 0))                     # they stand last
    if PARTS != "off" and steps_here:
        plan = prefix_layout["code_once_plan"]
        answers = seq_lengths.long() - sep_indices.long() - 1
        weight = torch.ones(batch_size)
        weight[-steps_here:] = PARTS_SHARE / (1 - PARTS_SHARE) * float(answers[:-steps_here].sum()) / float(answers[-steps_here:].sum())
        plan["exec_layout"]["weight"] = torch.repeat_interleave(weight, seq_lengths.long())[plan["exec_rows"]]
"""),
)

edit("tinytransformer.py",
("""        super().__init__()
        self.config = config
        # Training-loss option""", """        super().__init__()
        wanted = config
        if config.vocab_size == 15:                             # MDLARC_NEO_PARTS: built with the 14 tokens of every other run and widened at the end, so that all other weights start the same for a given seed
            config = dataclasses.replace(config, vocab_size=14)
        self.config = config
        # Training-loss option"""),
("""        # Cache structural mask metadata by device, capacity, and KV block.
        self._decode_block_mask_cache: Dict[tuple, object] = {}
""", """        if wanted.vocab_size != config.vocab_size:
            self.config = wanted
            for table in (self.token_embedding, self.lm_head, *self.lm_head_mtp):
                old = table.weight.detach()                     # the empty cell starts as the mean of the ten colours
                table.weight = nn.Parameter(torch.cat((old, old[:10].mean(0, keepdim=True))))
                setattr(table, "num_embeddings" if isinstance(table, nn.Embedding) else "out_features", 15)

        # Cache structural mask metadata by device, capacity, and KV block.
        self._decode_block_mask_cache: Dict[tuple, object] = {}
"""),
("""        return_token_counts: bool = False,
    ):
        \"\"\"Offsets 2..K share""", """        return_token_counts: bool = False,
        weight: Optional[torch.Tensor] = None,
    ):
        \"\"\"Offsets 2..K share"""),
("""                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
            count = valid.sum()
""", """                ignore_index=IGNORE_INDEX,
                reduction="sum" if weight is None else "none",
            )
            count = valid.sum()
            if weight is not None:                              # MDLARC_NEO_PARTS: a mean in which every query has the weight of its sequence
                raw, count = (raw * weight).sum(), (valid * weight).sum()
"""),
("""        num_output_tokens = valid_output.sum()

        output_loss = (raw_losses * valid_output).sum() / num_output_tokens.clamp(min=1)
        mtp_loss = None
        mtp_losses = None
        mtp_token_counts = None
        if compute_mtp_loss:
            mtp_loss, mtp_losses, mtp_token_counts = self._compute_mtp_loss(
                hidden_states, targets, valid_output, cu_seqlens=cu_seqlens, return_token_counts=True,
            )
""", """        weight = None if prefix_layout is None else prefix_layout.get("weight")     # MDLARC_NEO_PARTS: what a token of every sequence counts in the loss
        counted = valid_output if weight is None else valid_output * weight
        num_output_tokens = counted.sum()

        output_loss = (raw_losses * counted).sum() / num_output_tokens.clamp(min=1)
        mtp_loss = None
        mtp_losses = None
        mtp_token_counts = None
        if compute_mtp_loss:
            mtp_loss, mtp_losses, mtp_token_counts = self._compute_mtp_loss(
                hidden_states, targets, valid_output, cu_seqlens=cu_seqlens, return_token_counts=True, weight=weight,
            )
"""),
("""targets, valid_output if early is None else valid_output & early, num_output_tokens)""", """targets, counted if early is None else counted * early, num_output_tokens)"""),
)

edit("build.py",
("""    TWO_GRIDS,
    SPLICED,
""", """    TWO_GRIDS,
    PARTS,
    PARTS_SHARE,
    SPLICED,
"""),
("""                from two_grids import recorded as steps
                if checkpoint.get("two_grids") != steps(TWO_GRIDS):
                    raise ValueError(f"The checkpoint was trained with steps on two grids {checkpoint.get('two_grids')}, this run asks for {steps(TWO_GRIDS)}; set MDLARC_NEO_TWO_GRIDS as it was.")
            if not is_eval and TWO_GRIDS:
                from two_grids import steps
                steps()
                dataset.two_grids = TWO_GRIDS
                print(f"Two grids: {TWO_GRIDS} steps that read a second grid beside the input are added to every training batch (two_grids.py).")
""", """                if PARTS != "off":
                    from parts_practice import recorded as steps
                else:
                    from two_grids import recorded as steps
                if checkpoint.get("two_grids") != steps(TWO_GRIDS):
                    raise ValueError(f"The checkpoint was trained with steps on two grids {checkpoint.get('two_grids')}, this run asks for {steps(TWO_GRIDS)}; set MDLARC_NEO_TWO_GRIDS, MDLARC_NEO_PARTS and MDLARC_NEO_PARTS_SHARE as they were.")
            if not is_eval and PARTS != "off":
                if int(os.environ.get("WORLD_SIZE", "1")) > 1:
                    raise NotImplementedError("MDLARC_NEO_PARTS trains on one GPU only.")
                from parts_practice import steps
                steps()
                dataset.two_grids = TWO_GRIDS
                print(f"Parts: {TWO_GRIDS} questions about halves of ARC rules ({PARTS}) are added to every training batch, {PARTS_SHARE:g} of the answers' loss (parts_practice.py).")
            elif not is_eval and TWO_GRIDS:
                from two_grids import steps
                steps()
                dataset.two_grids = TWO_GRIDS
                print(f"Two grids: {TWO_GRIDS} steps that read a second grid beside the input are added to every training batch (two_grids.py).")
"""),
)
edit("train.py",
("""        from two_grids import recorded as steps
""", """        from common import PARTS
        if PARTS != "off":
            from parts_practice import recorded as steps
        else:
            from two_grids import recorded as steps
"""),
)
