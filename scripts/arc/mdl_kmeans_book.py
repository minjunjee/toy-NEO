"""Gives a finished run of NEO without a codebook (MDLARC_NEO_PROGRAM=vectors) a codebook afterwards, by k-means, so that it can be
scored like a run that learned one (MDLARC_NEO_PROGRAM=codes).

The codes are put on the run's own step vectors of the demonstration pairs of all tasks, the pairs it was trained on, in 8 orientations and
4 colourings: the reading of `mdl_programs.py read`. As in the learned codebook, one book serves all six steps, the running mean of
each step is off the vectors, and vectors and codes have length 1. Nothing else of the run changes, and no answer of a test pair is used.

    mdl_kmeans_book.py --checkpoint <run>/pretrain/tiny.pt --reading runs_mdlarc/programs/<run>.npz --codes 512 --out <new>/tiny.pt
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def k_means(vectors: torch.Tensor, k: int, seed: int, rounds: int = 60) -> tuple[torch.Tensor, list]:
    """Codes of length 1 on vectors of length 1 by cosine, started from vectors drawn far apart (k-means++). A code left without
    vectors moves to the vector that its own code describes worst."""
    draw = torch.Generator(device=vectors.device).manual_seed(seed)
    codes = vectors[torch.randint(len(vectors), (1,), generator=draw, device=vectors.device)]
    apart = 1 - vectors @ codes[0]
    for _ in range(k - 1):
        pick = torch.multinomial(apart.clamp(min=0), 1, generator=draw)
        codes = torch.cat((codes, vectors[pick]))
        apart = torch.minimum(apart, 1 - vectors @ codes[-1])
    near = []
    for _ in range(rounds):
        cosine, chosen = (vectors @ codes.t()).max(dim=1)
        near.append(float(cosine.mean()))
        total = torch.zeros_like(codes).index_add_(0, chosen, vectors)
        empty = (torch.bincount(chosen, minlength=k) == 0).nonzero().flatten()
        codes = F.normalize(total, dim=-1)
        if len(empty):
            codes[empty] = vectors[cosine.argsort()[: len(empty)]]
    return codes, near


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reading", type=Path, required=True)
    parser.add_argument("--codes", type=int, default=512)
    parser.add_argument("--vectors", type=int, default=262144, help="so many of the reading's vectors, drawn at random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = saved["model_state"]
    if "program.read" not in state or "program.codes" in state:
        raise SystemExit("the checkpoint must hold a program without a codebook")
    vectors = np.load(args.reading)["vectors"]
    if vectors.shape[2:] != (state["program.read"].shape[0], state["program.read"].shape[2]):
        raise SystemExit(f"the reading holds {vectors.shape}, not this run's step vectors")
    flat = torch.from_numpy(vectors).reshape(-1, vectors.shape[-1])
    flat = F.normalize(flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(args.seed))[: args.vectors]], dim=-1)
    codes, near = k_means(flat, args.codes, args.seed)
    # The format name of a checkpoint says what program it holds; the loader compares it with the switches of the environment.
    name, size = saved["sequence_format"], vectors.shape[-1]
    if not name.endswith(f"_program_vectors{size}"):
        raise SystemExit(f"unexpected format {name}")
    saved["sequence_format"] = name.replace(f"_program_vectors{size}", f"_program_codes{args.codes}x{size}")
    state["program.codes"], state["program.usage"] = codes.clone(), torch.full((args.codes,), 1.0 / args.codes)
    for key in ("optimizer_state", "scheduler_state"):
        saved.pop(key, None)
    saved["kmeans_book"] = dict(checkpoint=str(args.checkpoint), reading=str(args.reading), codes=args.codes, vectors=len(flat), seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, args.out)
    print(f"{args.codes} codes on {len(flat)} vectors: mean cosine to the nearest {near[0]:.4f} at the start, {near[-1]:.4f} at the end; {args.out}")


if __name__ == "__main__":
    main()
