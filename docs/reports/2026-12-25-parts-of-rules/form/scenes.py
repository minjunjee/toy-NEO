"""Pictures for the small world: 8 x 8 grids with 4 to 6 separate objects, 14 ways to choose some of the objects and 13 things to do with the chosen ones.
    python scenes.py <world seed> <how many pictures to learn from> <how many to test on> <out.pt>
A picture is kept as (object placements, colours). For every choice the chosen objects are worked out from the objects' properties. For every choice x action the answer is worked out and a
bit says whether a pair (picture, answer) tells the rule: no other of the 182 rules gives the same answer on this picture, and the answer differs from the picture. Runs on the CPU."""
import sys, numpy as np, torch
SIDE, MOST, N = 8, 6, 64
CHOICES = ["largest", "smallest", "blue ones", "red ones", "green ones", "touching the rim", "topmost", "bottommost", "leftmost", "rightmost", "tallest", "widest", "full rectangles", "of a colour that occurs once"]
ACTIONS = ["erase", "keep only", "paint red", "paint 4", "paint 6", "grey out the others", "move down", "move left", "frame", "ray down", "fill the rows", "mirror to the other side", "copy to the right"]
C, A = len(CHOICES), len(ACTIONS)
BLUE, RED, GREEN, GREY, FRAME, MARK = 1, 2, 3, 7, 8, 9                          # object colours are 1 to 7; 8 only comes from frames, rays and rows, 9 only marks chosen things in one of the arms


def placements():
    """Every shape at every place, as a 64-bit mask, with its properties."""
    r = np.random.default_rng(0); shapes = set()
    for h in range(1, 5):
        for w in range(1, 5):
            if h * w <= 9: shapes.add((h, w, tuple([1] * (h * w))))                 # full rectangles and lines
    shapes |= {(3, 3, (1, 1, 1, 1, 0, 1, 1, 1, 1)), (3, 4, (1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1)), (4, 3, (1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1))}
    while len(shapes) < 260:
        cells = {(0, 0)}
        for _ in range(int(r.integers(2, 8))): a = list(cells)[r.integers(len(cells))]; d = [(0, 1), (1, 0), (0, -1), (-1, 0)][r.integers(4)]; cells.add((a[0] + d[0], a[1] + d[1]))
        t, l = min(c[0] for c in cells), min(c[1] for c in cells); h, w = max(c[0] for c in cells) - t + 1, max(c[1] for c in cells) - l + 1
        if h <= 4 and w <= 4: shapes.add((h, w, tuple(int((i + t, j + l) in cells) for i in range(h) for j in range(w))))
    rows, weight = [], []
    for h, w, m in sorted(shapes):
        size = sum(m); spots = [(i, j) for i in range(SIDE - h + 1) for j in range(SIDE - w + 1)]; full = size == h * w
        for i, j in spots:
            on = [(i + a) * SIDE + j + b for a in range(h) for b in range(w) if m[a * w + b]]; mask = sum(1 << c for c in on)
            near = {(c // SIDE + a) * SIDE + c % SIDE + b for c in on for a in (-1, 0, 1) for b in (-1, 0, 1) if 0 <= c // SIDE + a < SIDE and 0 <= c % SIDE + b < SIDE}
            rows.append((mask, sum(1 << c for c in near), size, h, w, i, i + h - 1, j, j + w - 1, int(i == 0 or j == 0 or i + h == SIDE or j + w == SIDE), int(full))); weight.append((3.0 if full else 1.0) / len(spots) / (1 + .5 * size))
    sg = lambda v: np.array([x - (1 << 64) if x >= 1 << 63 else x for x in v], dtype=np.int64)
    rows = list(zip(*rows)); return dict(mask=sg(rows[0]), near=sg(rows[1]), props=np.array(rows[2:], dtype=np.int16).T, weight=np.array(weight) / sum(weight))


def unpack(m): return ((m[..., None] >> torch.arange(N, device=m.device)) & 1).bool()  # 64-bit masks -> cells


def act(a, g, sel):
    """Action number a on grids g (n, 64) with the chosen cells sel (n, 64)."""
    n = len(g); z = torch.zeros_like(g); G, M = g.view(n, SIDE, SIDE), sel.view(n, SIDE, SIDE)
    if a == 0: return torch.where(sel, z, g)
    if a == 1: return torch.where(sel, g, z)
    if a in (2, 3, 4): return torch.where(sel, torch.full_like(g, (RED, 4, 6)[a - 2]), g)
    if a == 5: return torch.where(~sel & (g > 0), torch.full_like(g, GREY), g)
    rest = torch.where(M, torch.zeros_like(G), G)
    if a in (6, 7, 11):
        if a == 6: m2, c2 = torch.zeros_like(M), torch.zeros_like(G); m2[:, 1:], c2[:, 1:] = M[:, :-1], G[:, :-1]
        elif a == 7: m2, c2 = torch.zeros_like(M), torch.zeros_like(G); m2[:, :, :-1], c2[:, :, :-1] = M[:, :, 1:], G[:, :, 1:]
        else: m2, c2 = M.flip(2), G.flip(2)
        return torch.where(m2, c2, rest).view(n, N)
    if a == 12:                                                                # a copy one cell to the right, only where nothing stands
        m2, c2 = torch.zeros_like(M), torch.zeros_like(G); m2[:, :, 1:], c2[:, :, 1:] = M[:, :, :-1], G[:, :, :-1]; return torch.where(m2 & (G == 0), c2, G).view(n, N)
    if a == 8: near = torch.nn.functional.max_pool2d(M[:, None].float(), 3, 1, 1)[:, 0] > 0; return torch.where(near & (G == 0), torch.full_like(G, FRAME), G).view(n, N)
    if a == 9: below = M.long().cummax(1).values.bool(); return torch.where(below & (G == 0), torch.full_like(G, FRAME), G).view(n, N)
    if a == 10: return torch.where(M.any(2, keepdim=True) & (G == 0), torch.full_like(G, FRAME), G).view(n, N)
    raise ValueError(a)


def grids(mask, colour):                                                       # (n, 6) masks and colours -> (n, 64) grid
    return (unpack(mask) * colour[..., None].long()).sum(1)


def cells_of(mask, bits):                                                      # chosen objects as bits -> chosen cells
    on = ((bits[:, None].long() >> torch.arange(MOST, device=mask.device)) & 1).bool(); return (unpack(mask) & on[..., None]).any(1)


def make(n, seed, looks, P):
    r = np.random.default_rng(seed); many = r.choice([4, 5, 6], n, p=[.12, .33, .55]); place = np.full((n, MOST), -1, dtype=np.int32); taken = np.zeros(n, dtype=np.int64)
    for k in range(MOST):
        for _ in range(25):
            i = np.nonzero((place[:, k] < 0) & (k < many))[0]
            if not len(i): break
            p = r.choice(len(P["mask"]), len(i), p=P["weight"]); ok = (P["near"][p] & taken[i]) == 0; place[i[ok], k] = p[ok]; taken[i[ok]] |= P["mask"][p[ok]]
    full = ((place >= 0).sum(1) == many); place, many = place[full], many[full]; n = len(place); there = place >= 0; order = np.argsort(r.random((n, MOST)) + 10 * ~there, 1); place = np.take_along_axis(place, order, 1); there = place >= 0
    theme = r.integers(0, C, n); cum = looks.cumsum(1); colour = (r.random((n, MOST))[..., None] > cum[theme][:, None]).sum(-1).clip(0, 6) + 1; colour = np.where(there, colour, 0)
    p = np.where(there, place, 0); size, h, w, top, bottom, left, right, rim, rect = (np.where(there, P["props"][p, j], -99) for j in range(9)); bits = 1 << np.arange(MOST)
    def best(v, sign):                                                         # the one with the largest value, nothing if two share it
        v = np.where(there, sign * v.astype(int), -999); m = v.max(1, keepdims=True); on = v == m; return np.where(on.sum(1) == 1, (on * bits).sum(1), 0)
    some = lambda on: ((on & there) * bits).sum(1); once = (colour[:, :, None] == colour[:, None]).sum(2) == 1
    picks = np.stack([best(size, 1), best(size, -1), some(colour == BLUE), some(colour == RED), some(colour == GREEN), some(rim == 1), best(top, -1), best(bottom, 1), best(left, -1), best(right, 1), best(h, 1), best(w, 1), some(rect == 1), some(once)], 1)
    everything = some(there); picks = np.where(picks == everything[:, None], 0, picks); mask = np.where(there, P["mask"][p], 0)
    return dict(mask=torch.from_numpy(mask), colour=torch.from_numpy(colour.astype(np.uint8)), picks=torch.from_numpy(picks.astype(np.uint8)), many=torch.from_numpy(many.astype(np.uint8)), theme=torch.from_numpy(theme.astype(np.uint8)))


def telling(s):
    """(n, 14, 13) bits: a pair of this picture under this rule tells the rule."""
    g0 = torch.Generator().manual_seed(1); R = torch.randint(-(1 << 62), 1 << 62, (N, 10), generator=g0); R[:, 0] = 0; out = []
    for i in range(0, len(s["mask"]), 4096):
        m, g = s["mask"][i:i + 4096], grids(s["mask"][i:i + 4096], s["colour"][i:i + 4096]); n = len(g); at = torch.arange(N); h0 = R[at, g].sum(1); H = torch.zeros(n, C, A, dtype=torch.long); ok = s["picks"][i:i + 4096] > 0
        for c in range(C):
            sel = cells_of(m, s["picks"][i:i + 4096, c])
            for a in range(A): H[:, c, a] = R[at, act(a, g, sel)].sum(1)
        H = torch.where(ok[..., None], H, torch.arange(C * A).view(1, C, A)).view(n, -1); v, o = H.sort(1); same = v[:, 1:] == v[:, :-1]; dup = torch.zeros_like(v, dtype=torch.bool); dup[:, 1:] |= same; dup[:, :-1] |= same
        out.append((~torch.zeros_like(dup).scatter(1, o, dup) & (H != h0[:, None])).view(n, C, A) & ok[..., None])
    return torch.cat(out)


if __name__ == "__main__":
    seed, n1, n2, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; torch.set_num_threads(24); P = placements(); r = np.random.default_rng(1000 + seed)
    looks = np.full((C, 7), .25 / 4)                                            # every choice has a look of its own: three of the seven colours make 75% of its objects, as the pictures of an ARC task look alike
    for c in range(C):
        fav = r.permutation(7)[:3]
        if c in (2, 3, 4) and c - 2 not in fav: fav[0] = c - 2
        looks[c] = .25 / 4; looks[c, fav] = .25
    res = {"looks": torch.from_numpy(looks)}
    for name, n, sd in (("learn", n1, 10 * seed + 1), ("test", n2, 10 * seed + 2)):
        s = make(n, sd, looks, P); s["tells"] = telling(s); res[name] = s; print(name, len(s["mask"]), "objects", np.bincount(s["many"].numpy()), "a pair tells its rule: by choice", (100 * s["tells"].float().mean((0, 2))).int().tolist(), "by action", (100 * s["tells"].float().mean((0, 1))).int().tolist(), flush=True)
    a = {tuple(v) for v in torch.cat((res["test"]["mask"], res["test"]["colour"].long()), 1).sort(1).values[:20000].tolist()}; b = {tuple(v) for v in torch.cat((res["learn"]["mask"], res["learn"]["colour"].long()), 1).sort(1).values.tolist()}
    print("of 20,000 test pictures also in the learning pool:", len(a & b)); torch.save(res, out)
