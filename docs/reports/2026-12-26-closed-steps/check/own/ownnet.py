"""A second implementation of the trained networks: plain functions on the stored weights, nothing imported from world/. CPU, float32."""
import math, torch, torch.nn.functional as F

EMPTY, OUTSIDE = 0, 10


class Net:
    def __init__(self, path, device="cpu"):
        c = torch.load(path, map_location=device); self.a = c["args"]
        self.w = {k.replace("_orig_mod.", ""): v.float() for k, v in c["model"].items()}
        a = self.a; self.arm, self.k, self.loops, self.book, self.d = a["arm"], a["k"], a["loops"], a["book"], a["d"]; self.h = 4; self.dev = device
        self.unit = F.normalize(self.w["codes"], dim=-1); self.blocks = lambda part: sorted({int(k.split(".")[1]) for k in self.w if k.startswith(part + ".")})
        self.reader, self.exe = self.blocks("reader"), self.blocks("exe"); self.has_marks = self.arm == "marks"; self.angle = {}
        half = self.book // self.k; self.allowed = torch.zeros(self.k, self.book, device=device)
        if a.get("apart"):
            self.allowed -= 9
            for p in range(self.k): self.allowed[p, p * half:(p + 1) * half] = 0

    def rms(self, x, name): return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6) * self.w[name + ".g"]

    def turn(self, side):
        """angle of every cell: the first eight frequencies follow the row, the other eight the column"""
        if side not in self.angle:
            n = self.d // self.h // 4; f = torch.tensor([30.0 ** (-i / n) for i in range(n)], device=self.dev)
            rows = torch.tensor([r for r in range(side) for _ in range(side)], device=self.dev).float(); cols = torch.tensor([c for _ in range(side) for c in range(side)], device=self.dev).float()
            self.angle[side] = torch.cat([rows[:, None] * f, cols[:, None] * f], 1)
        return self.angle[side]

    def block(self, x, p):
        w = self.w; B, T, D = x.shape; side = int(math.isqrt(T)); hd = D // self.h; ang = self.turn(side)
        qkv = self.rms(x, p + ".n1") @ w[p + ".q.weight"].T; q, k, v = qkv.split(D, -1)
        shape = lambda t: t.reshape(B, T, self.h, hd).transpose(1, 2); q, k, v = shape(q), shape(k), shape(v)
        def rot(t): re, im = t[..., :hd // 2], t[..., hd // 2:]; return torch.cat([re * ang.cos() - im * ang.sin(), re * ang.sin() + im * ang.cos()], -1)
        att = torch.softmax(rot(q) @ rot(k).transpose(-1, -2) / math.sqrt(hd), -1)
        x = x + (att @ v).transpose(1, 2).reshape(B, T, D) @ w[p + ".o.weight"].T
        u = self.rms(x, p + ".n2") @ w[p + ".up.weight"].T; a, b = u.split(u.shape[-1] // 2, -1); ch = a.shape[-1]
        a = F.conv2d(a.transpose(1, 2).reshape(B, ch, side, side), w[p + ".dw.weight"], w[p + ".dw.bias"], padding=1, groups=ch).reshape(B, ch, T).transpose(1, 2)
        return x + (F.silu(a) * b) @ w[p + ".down.weight"].T

    def lin(self, x, p): y = x @ self.w[p + ".weight"].T; return y + self.w[p + ".bias"] if p + ".bias" in self.w else y

    @torch.no_grad()
    def read(self, x, y):
        """x, y (B, shown, cells) -> (B, k) codes: every demonstration alone, mean of the vectors, nearest code"""
        B, S, T = x.shape; x, y = x.reshape(-1, T).long(), y.reshape(-1, T).long(); h = self.w["ein.weight"][x] + self.w["eout.weight"][y]
        for i in self.reader: h = self.block(h, f"reader.{i}")
        h = self.rms(h, "rn"); q = self.w["ask"]; att = torch.softmax(q[None] @ self.lin(h, "rk").transpose(1, 2), -1); v = att @ self.lin(h, "rv") + q
        v = self.lin(F.silu(self.lin(self.rms(v, "rm.0"), "rm.1")), "rm.3").reshape(B, S, self.k, -1).mean(1)
        return (F.normalize(v - self.w["centre"], dim=-1) @ self.unit.T + self.allowed).argmax(-1)

    def loop(self, h, c, n):
        for _ in range(n):
            h = h + c[:, None]
            for i in self.exe: h = self.block(h, f"exe.{i}")
        return self.lin(self.rms(h, "on"), "out") if n else h

    def embed(self, g, m):
        h = self.w["grid.weight"].T[g]
        return h + m[..., None].float() * self.w["mark.weight"][:, 0] if self.has_marks else h

    def step(self, g, m, code, place):
        """one closed step: whole-number grid and yes/no marks in, the same out"""
        o = self.loop(self.embed(g, m), math.sqrt(self.w["codes"].shape[1]) * self.unit[code] @ self.w["write"][0], self.loops)
        l = o[..., :11] + self.w["copy"] * F.one_hot(g, 11); g2 = l.argmax(-1)
        if not self.has_marks: return g2, m
        u = o[..., 11] > 0
        if self.a.get("ink"): u = (o[..., 11] - 30.0 * ((g2 == EMPTY) | (g2 == OUTSIDE))) > 0
        return g2, u

    @torch.no_grad()
    def carry(self, codes, x, states=None):
        """codes (B, k), x (B, cells) -> answers (B, cells)"""
        g = x.long(); m = torch.zeros_like(g, dtype=torch.bool); s = math.sqrt(self.w["codes"].shape[1])
        if self.arm in ("grid", "marks"):
            for t in range(self.k):
                g, m = self.step(g, m, codes[:, t], t)
                if states is not None: states.append((g, m))
            return g
        h = self.w["grid.weight"].T[g]
        if self.arm == "once": o = self.loop(h, sum(s * self.unit[codes[:, t]] @ self.w["write"][t] for t in range(self.k)), self.k * self.loops)
        else:
            for t in range(self.k):
                c = s * self.unit[codes[:, t]] @ self.w["write"][0]
                for _ in range(self.loops):
                    h = h + c[:, None]
                    for i in self.exe: h = self.block(h, f"exe.{i}")
            o = self.lin(self.rms(h, "on"), "out")
        return (o[..., :11] + self.w["copy"] * F.one_hot(g, 11)).argmax(-1)


def parts(f, n, size=40): return torch.cat([f(slice(i, min(n, i + size))) for i in range(0, n, size)])
