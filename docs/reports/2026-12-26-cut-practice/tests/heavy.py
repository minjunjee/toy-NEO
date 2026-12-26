"""Copied into the trial's src by memory.sh: hands the saved batches to the training and says after each how much memory it took."""
import os, torch
def batches():
    kept, said = torch.load(os.environ["HEAVY"], weights_only=False), []; gib = lambda n: round(n / 2 ** 30, 2)  # noqa: E731
    for n in range(len(kept) + 2):
        if n >= 2: k = kept[n - 2][0]; print("heavy epoch %d batch %d | ordinary %d practice %d longest %d questions %d | all %d |" % (*k, k[2] + k[3]), "allocated", gib(torch.cuda.max_memory_allocated()), "reserved so far", gib(torch.cuda.max_memory_reserved()), flush=True)
        if n >= 1: torch.cuda.reset_peak_memory_stats() if n >= 2 else None
        yield kept[min(n, len(kept) - 1)][1]
    os._exit(0)
