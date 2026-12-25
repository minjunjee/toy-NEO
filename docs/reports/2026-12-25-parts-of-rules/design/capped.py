"""capped.py <GiB> <script> [arguments]   runs a script with a cap on its GPU memory"""
import runpy, sys, torch
g = float(sys.argv[1]); torch.cuda.set_per_process_memory_fraction(g / (torch.cuda.get_device_properties(0).total_memory / 2**30)); sys.argv = sys.argv[2:]
try: runpy.run_path(sys.argv[0], run_name="__main__")
finally: print("GiB reserved at most", round(torch.cuda.max_memory_reserved() / 2**30, 2), flush=True)
