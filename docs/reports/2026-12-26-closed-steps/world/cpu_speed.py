import torch, time, sys
from net import *
torch.set_num_threads(8)
for d, B, bf in ((96, 64, True), (96, 64, False), (64, 64, True)):
    M = Neo("marks", 2, 4, 128, d, 4, 2, 4, vq=True); x = torch.randint(0, 10, (B, 100))
    for b in list(M.reader) + list(M.exe): b.compile()
    for i in range(6):
        if i == 2: t = time.time()
        with torch.autocast("cpu", torch.bfloat16, enabled=bf):
            v = M.vectors(x.repeat(3, 1), x.repeat(3, 1)); e = v.view(3, B, 2, -1).mean(0).float()
            o = M.run(torch.zeros(2 * B, 2, 128), x.repeat(2, 1), train=True, e=e.repeat(2, 1, 1)); l = F.cross_entropy(o.flatten(0, 1), x.repeat(2, 1).flatten())
        l.backward()
    print(d, B, bf, (time.time() - t) / 4, "s a step", flush=True)
