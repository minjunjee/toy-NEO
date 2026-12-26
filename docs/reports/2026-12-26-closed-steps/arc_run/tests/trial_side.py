"""trial_side.py <whole|half> <file> <tasks>   final/arc/trial.py (for "half" with the changes of half.py, joined as gate.py joins them) on fixed questions: its batch, weights, losses and gradients -> file. SMOKE=cpu: on the processor. compare_trial.py reads it."""
import os, sys; os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
WAY, OUT, MANY = sys.argv[1], sys.argv[2], int(sys.argv[3]); A = os.path.abspath(os.path.dirname(os.path.abspath(__file__)) + "/../../final/arc"); sys.argv = ["trial.py", "paste", "1"]; os.chdir(A)
__file__ = A + "/trial.py"; src = open(__file__).read(); src = src[:src.index('if __name__ == "__main__":')]; cut_ = lambda t: t[:t.rindex('if __name__ == "__main__":')]
if WAY == "half":
    text = cut_(open(A + "/half.py").read()); a, b_ = text.index("def swap("), text.index("exec(compile("); exec(text[a:b_]); BOTH = text[text.index("def both("):]
src = src.replace("tiny.epoch150.pt", "tiny.epoch200.pt"); exec(compile(src, A + "/trial.py", "exec"))
if WAY == "half": exec(BOTH)
if DEV == "cuda": torch.cuda.set_per_process_memory_fraction(8 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
build_all(); m.train(); s.train(); r = random.Random(3); picked = r.sample(range(len(D["train"])), MANY); q = batch([D["train"][t] for t in picked], r, True, True, ask=2)
with torch.no_grad(): s.mark.weight.normal_(0, .05, generator=torch.Generator(DEV).manual_seed(1)); s.cell.weight.normal_(0, .05, generator=torch.Generator(DEV).manual_seed(2)); s.guess.weight.normal_(0, .05, generator=torch.Generator(DEV).manual_seed(3))        # so that no head is zero
out = dict(picked=picked, batch=q, steps={k: v.cpu().clone() for k, v in s.state_dict().items()}, runs=[])
for tries, u in ((0, .05), (6, .5)):
    for p in [*m.parameters(), *s.parameters()]: p.grad = None
    torch.manual_seed(11); b = ready(cuda(pickle.loads(pickle.dumps(q))))
    with amp(): l, v, h, parts = losses(b, tries, u)
    l.backward(); out["runs"].append(dict(tries=tries, u=u, loss=float(l), parts=parts.cpu(), v=v.detach().cpu(), h=h.cpu(), centre=s.centre.cpu().clone(), grads={**{k: p.grad.cpu().clone() for k, p in m.named_parameters() if p.grad is not None}, **{"lists." + k: p.grad.cpu().clone() for k, p in s.named_parameters() if p.grad is not None}}))
    s.after(v.detach(), h); out["runs"][-1].update(codes=s.codes.detach().cpu().clone(), use=s.use.cpu().clone()); say(WAY, "tries", tries, "loss", float(l), parts.tolist())
torch.save(out, OUT)
