"""One task by hand, half a minute: 00d62c1b fills the holes of green rings with yellow (4), a5313dff fills the closed black areas of red drawings with blue (1). What tells their pairs apart, what every place names, and what the executor does with it.

    ./run.sh <run> example.py
"""
from net import *
A, B, kept = "00d62c1b", "a5313dff", []
swap = lambda c, d: [d if k == c else c if k == d else k for k in range(10)]  # noqa: E731
program.register_forward_pre_hook(lambda _, given: kept.append(F.rms_norm(given[0].detach().float(), (program.width,))))
cos = lambda a, b: float(F.cosine_similarity(a, b, dim=0))  # noqa: E731
print(NAME, "epoch", SAVED["epoch"])
sizes = [(t, p) for t in TASKS for p in OWN[t][:1]]; read([p for _, p in sizes]); every = torch.cat(kept); mean = every.mean(0); print(f"  one pair of each of the 400 tasks: the mean end state has {float(mean.norm() / every.norm(dim=1).mean()):.2f} of a state's length")
usual = program.usual if getattr(program, "usual", None) is not None else mean
for t, c in ((A, 4), (B, 1)):
    for d in (3, 7):
        w = swap(c, d); kept.clear(); p = read([both(q, w) for q in OWN[t]]); print(f"  {t}, colour {c} called {d}: places 1 to 6 name", [["-" if k == NONE else k for k in x["picks"].tolist()] for x in p] if COLOUR else "no place", "| codes of the first pair", p[0]["codes"].tolist())
states = []
for t, w in ((A, swap(4, 3)), (B, swap(1, 7))): kept.clear(); read([both(OWN[t][0], w)]); states.append(kept[0][0])
a, b = states; print(f"  their first pairs, yellow called 3 and blue called 7: cosine of the two end states {cos(a, b):.3f}, after taking off what all pairs share {cos(a - usual, b - usual):.3f}")
if COLOUR:
    with torch.no_grad():
        _, likely, _ = program.pick(torch.stack(states), F.rms_norm(model.token_embedding.weight[:10].float(), (program.width,)))
        plain = [F.normalize(torch.einsum("w,swc->sc", s, program.ask.float()), dim=-1)[5] for s in states]; print(f"  cosine of what place 6 asks for the two pairs, had nothing been taken off: {cos(*plain):.3f}")
    for name, l in (("the yellow pair", likely[0, 5]), ("the blue pair", likely[1, 5])): print(f"  place 6 for {name}: none {float(l[NONE]):.2f},", ", ".join(f"{int(k)}: {float(l[k]):.2f}" for k in l[:10].argsort(descending=True)[:3]))
    w = swap(4, 3); p = read([both(q, w) for q in OWN[A]]); back = torch.tensor(w + [NONE])
    for name, change, colour in (("3 translated to 4", lambda x: back[x], 4), ("not translated", lambda x: x, 4), ("every place silent", lambda x: torch.full_like(x, NONE), 4), ("red (2) put in for yellow, the answer painted red", lambda x: torch.where(x == 3, 2, back[x]), 2)):
        told = with_picks(p, change); print(f"  16 new grids of {A} in the ordinary colouring, {name}: right", sum(right([(told, q["input"], paint(q["output"], swap(4, colour) if colour != 4 else list(range(10)))) for q in NEW[A]])))
