"""How the executor's cost grows with the grid and with the number of steps (processor, 8 threads, 8 grids at once, best of 3).   python -B cost.py"""
import time, torch, net
torch.set_num_threads(8)
for n in (10, 15, 20, 30):
    net.N = n; row = []
    for k in (1, 2, 4):
        M = net.Neo("marks", k, 4, 128, 128, 4, 2, 4, vq=True).eval(); x = torch.randint(0, 10, (8, n * n)); z = torch.nn.functional.one_hot(torch.zeros(8, k, dtype=torch.long), 128).float(); b = 1e9
        with torch.no_grad():
            for _ in range(3): t = time.time(); M.run(z, x, states=[]); b = min(b, time.time() - t)
        row.append(b)
    print(f"{n}x{n}: " + ", ".join(f"{k} steps {1000 * b / 8:.0f} ms a grid" for k, b in zip((1, 2, 4), row)), flush=True)
