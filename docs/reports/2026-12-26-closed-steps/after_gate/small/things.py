"""labels of the separate coloured things of every training input -> data/things.npz"""
import numpy as np, torch, torch.nn.functional as F
w = np.load("data/world.npz"); x = torch.from_numpy(w["train_x"]).view(-1, 1, 10, 10); on = (x > 0) & (x < 10)
l = (torch.arange(1, 101).view(1, 1, 10, 10) * on).float()
for _ in range(60):
    n = F.max_pool2d(l, 3, 1, 1) * on
    if (n == l).all(): break
    l = n
l = l.view(-1, 100).long(); has = torch.zeros(len(l), 101, dtype=torch.long).scatter_(1, l, 1); has[:, 0] = 0
rank = has.cumsum(1) * has; lab = rank.gather(1, l).to(torch.uint8); cnt = has.sum(1).to(torch.uint8)
np.savez_compressed("data/things.npz", lab=lab.numpy().reshape(-1, 5, 100), cnt=cnt.numpy().reshape(-1, 5)); print(lab.shape, cnt.float().mean(), cnt.max())
