"""usage: same.py <a.pt> <b.pt> [table]   every number, tensor and list of the two is the same; with `table` the table of the third position may be longer"""
import sys, torch
a, b = (torch.load(p, weights_only=False) for p in sys.argv[1:3]); longer = "table" in sys.argv; n = dict(tensors=0, numbers=0, other=0)
def same(x, y, at):
    assert type(x) == type(y), (at, type(x), type(y))
    if isinstance(x, torch.Tensor):
        n["tensors"] += 1; n["numbers"] += x.numel()
        if longer and at.startswith("tables/") and "_z_" in at: y = y[: len(x)]
        assert x.dtype == y.dtype and x.shape == y.shape and (torch.equal(x, y)), (at, x.shape, y.shape, float((x.double() - y.double()).abs().max()) if x.shape == y.shape else "")
    elif isinstance(x, dict):
        assert list(x) == list(y), (at, set(x) ^ set(y)); [same(x[k], y[k], f"{at}/{k}" if at else str(k)) for k in x]
    elif isinstance(x, (list, tuple)):
        assert len(x) == len(y), at; [same(p, q, f"{at}/{i}") for i, (p, q) in enumerate(zip(x, y))]
    else: n["other"] += 1; assert x == y, (at, x, y)
same(a, b, ""); print("THE SAME:", n)
