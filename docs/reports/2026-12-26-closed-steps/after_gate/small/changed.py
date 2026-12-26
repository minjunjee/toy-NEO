"""What changed, read from a pair by one fixed rule, the same for every task: the things (connected cells of one colour) that hold a changed cell; if only empty cells changed, the things of the new colour that touch a changed cell, or else the things that changed cells touch most.
No rule, no chosen cell and no name goes in. Grids (B, 100) on the 10x10 canvas, 0 empty, 10 outside."""
import torch, torch.nn.functional as F

def spread(l, same, n=12):
    """smallest label of the connected cells of one colour (8 neighbours)"""
    B = len(l); l = l.view(B, 10, 10); x = same.view(B, 10, 10); big = 10 ** 6
    P = F.pad(x, (1, 1, 1, 1), value=-1)
    nb = [(a, b) for a in (0, 1, 2) for b in (0, 1, 2) if (a, b) != (1, 1)]
    ok = [P[:, a:a + 10, b:b + 10] == x for a, b in nb]
    for _ in range(n):
        Q = F.pad(l, (1, 1, 1, 1), value=big)
        for o, (a, b) in zip(ok, nb): l = torch.where(o, torch.minimum(l, Q[:, a:a + 10, b:b + 10]), l)
    return l.flatten(1)

@torch.no_grad()
@torch.no_grad()
def changed_things(x, y):
    with torch.autocast(x.device.type, enabled=False): return _changed(x, y)

def _changed(x, y):
    B = len(x); x, y = x.long(), y.long(); ink = (x > 0) & (x < 10); ch = x != y
    lab = spread(torch.arange(100, device=x.device).expand(B, -1).clone(), torch.where(ink, x, -2 - 0 * x))
    lab = torch.where(ink, lab, 100)
    def things(cells):                                       # all cells of the things that hold one of `cells`
        hit = torch.zeros(B, 101, device=x.device).scatter_add_(1, lab, (cells & ink).float()) > 0
        return hit.gather(1, lab) & ink
    held = things(ch)
    count = F.conv2d(ch.float().view(B, 1, 10, 10), torch.ones(1, 1, 3, 3, device=x.device), padding=1).flatten(1)       # changed cells around a cell
    per = lambda v: torch.zeros(B, 101, device=x.device).scatter_add_(1, lab, v * ink).gather(1, lab)                    # summed over its thing
    near = per((count > 0).float()) / per(torch.ones_like(count)).clamp(min=1) * ink                                    # share of the thing's cells that a changed cell touches
    new = torch.zeros(B, 11, device=x.device).scatter_add_(1, y, (ch & ~ink).float()) > 0                                # colours that came into empty cells
    alike = (near > 0) & new.gather(1, x)                                                                              # a touching thing of that colour: it grew or was copied
    most = near >= 0.75 * near.amax(1, keepdim=True).clamp(min=1e-6)
    touch = torch.where(alike.any(1, keepdim=True), alike, most & (near > 0))
    return torch.where((ch & ink).any(1, keepdim=True), held, touch)
