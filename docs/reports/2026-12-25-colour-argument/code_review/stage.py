import torch, sys, runpy; torch.cuda.set_per_process_memory_fraction(0.055)
sys.argv = sys.argv[1:]; sys.path.insert(0, "."); runpy.run_path(sys.argv[0], run_name="__main__")
