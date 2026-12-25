"""With RESERVE_GIB=<n> and this folder in PYTHONPATH, a training process of launch_run.py (the one with --train-stage) takes n GiB of its card into its own allocator as soon as CUDA is up and
gives nothing back: other jobs see the memory taken, and the training allocates out of it. Nothing of the training changes: no random number is drawn and no tensor is kept.
Used at full size on 25 December, 22:01 KST. A second program that held the memory from outside (hold.py, 21:57) let the training itself run out of memory: it gives back once a second, the training takes faster."""
import os, sys
if os.environ.get("RESERVE_GIB") and "--train-stage" in sys.orig_argv:
    import threading, time
    def reserve(gib):
        while "torch" not in sys.modules or not getattr(sys.modules["torch"], "cuda", None) or not hasattr(sys.modules["torch"].cuda, "is_initialized"): time.sleep(0.05)
        import torch
        while not torch.cuda.is_initialized(): time.sleep(0.02)
        while gib > 0:
            try:
                block = torch.empty(gib * 2 ** 30, dtype=torch.uint8, device="cuda"); del block
                print(f"reserved {gib} GiB for this training: {torch.cuda.memory_reserved() / 2 ** 30:.1f} GiB in its allocator", flush=True); return
            except torch.OutOfMemoryError: gib -= 2
        print("nothing could be reserved", flush=True)
    threading.Thread(target=reserve, args=(int(os.environ["RESERVE_GIB"]),), daemon=True).start()
