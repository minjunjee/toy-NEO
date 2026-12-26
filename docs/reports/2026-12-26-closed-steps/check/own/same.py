import sys, torch; sys.path.insert(0, "../same_world")
import os; os.environ["X"]="1"
from ownnet import Net
import measure, numpy as np
from net import Neo
torch.set_num_threads(8)
for f in sys.argv[1:]:
    c = torch.load(f, map_location="cpu"); a = c["args"]; M = Neo(a["arm"], a["k"], a["loops"], a["book"], a["d"], 4, a["layers"], a["read_layers"], vq=True, apart=a["apart"], ink=a["ink"]); M.load_state_dict(c["model"], strict=False); M.eval(); N = Net(f)
    w = np.load("../same_world/data/world.npz"); x = torch.from_numpy(w["new_x"][::40]).flatten(2).long(); y = torch.from_numpy(w["new_y"][::40]).flatten(2).long()
    p, q = M.read(x[:, :3], y[:, :3]), N.read(x[:, :3], y[:, :3]); u, v = M.carry(q, x[:, 3]), N.carry(q, x[:, 3]); print(f.split("/")[-1], "same codes", (p == q).float().mean().item(), "same answers", (u == v).all(-1).float().mean().item(), len(x))
