"""A trained NEO on ARC, or Looped mdlARC under the same switches, loaded for measuring: the network and packed batches through it.

The MDLARC_NEO_... switches of the run have to stand in the environment before `load`. Used by mdl_programs.py and mdl_program_use.py.
"""
from __future__ import annotations

import sys
from pathlib import Path


def load(code: Path, checkpoint: Path):
    """The run's own code and network. Returns its module `common`, the model on the GPU in evaluation mode, and the checkpoint."""
    import torch
    sys.path.insert(0, str(code))
    import common
    import tinytransformer as tt
    from build import build_checkpoint_config
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["sequence_format"] != common.sequence_format_for_attention("pair_group"):
        raise SystemExit(f"the checkpoint was trained as {saved['sequence_format']}; set the environment of that run")
    model = tt.TinyTransformer(build_checkpoint_config(saved))
    model.load_state_dict(saved["model_state"])
    tt.CODE_PASSES = "split"
    return common, model.cuda().eval(), saved


def sequence(common, pairs: list, target: dict, longest: int, view: int = 0, colours=None, **about) -> dict:
    """One question as the network reads it. The last pairs are left out until it fits."""
    while True:
        tokens, sep = common.encode_context(pairs, target, view, colours)
        if len(tokens) <= longest or len(pairs) == 1:
            return dict(about, tokens=tokens, sep=sep, pairs=len(pairs), places=common.compute_positions_3d(tokens[None])[0])
        pairs = pairs[:-1]


def batches(questions: list, most: int) -> list:
    """The questions in lists of nearly equal length, none longer than `most` tokens if padded to its longest."""
    out = [[]]
    for q in sorted(questions, key=lambda q: len(q["tokens"])):
        if out[-1] and (len(out[-1]) + 1) * len(q["tokens"]) > most:
            out.append([])
        out[-1].append(q)
    return out


def forward(model, batch: list, autocast: bool = True, **asked) -> dict:
    import torch
    ends = [0]
    for q in batch:
        ends.append(ends[-1] + len(q["tokens"]))
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=autocast):
        return model(input_ids=torch.cat([q["tokens"] for q in batch]).cuda(), example_ids=torch.zeros(len(batch), dtype=torch.long).cuda(),
                     sep_indices=torch.tensor([q["sep"] for q in batch], dtype=torch.int32).cuda(), positions_3d=torch.cat([q["places"] for q in batch]).cuda(),
                     cu_seqlens=torch.tensor(ends, dtype=torch.int32).cuda(), max_seqlen=max(len(q["tokens"]) for q in batch), compute_mtp_loss=False, **asked)
