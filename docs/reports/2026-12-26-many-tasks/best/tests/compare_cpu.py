import sys, torch
a, b = (torch.load(f, weights_only=False) for f in sys.argv[1:3])
def same(x, y, at=""):
    if isinstance(x, torch.Tensor): assert x.dtype == y.dtype and torch.equal(x, y), at; return x.numel()
    if isinstance(x, dict): assert x.keys() == y.keys(), at; return sum(same(x[k], y[k], f"{at}.{k}") for k in x)
    if isinstance(x, (list, tuple)): assert len(x) == len(y), at; return sum(same(p, q, f"{at}[{i}]") for i, (p, q) in enumerate(zip(x, y)))
    assert x == y, (at, x, y); return 1
print({k: same(a[k], b[k], k) for k in a}, "values the same to the last bit: every loss of", len(a["losses"]), "batches, gradients of the first", len(a["gradients"]), "updates, all weights after", len(a["lr"]), "updates, the log, the random state")
