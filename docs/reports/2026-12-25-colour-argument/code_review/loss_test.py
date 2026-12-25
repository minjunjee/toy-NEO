"""train.py puts the loss together again with a faded weight of the later tokens. Its own epoch function is run for two updates of two minibatches each; the gradients it leaves are compared with those of a loss I add up myself,
and the price of naming a colour, made large, has to be in the gradient, in the loss it logs and in the codebook's log line, for the ordinary and for the added sequences."""
import sys
from setup import *
args, (model, dataset, loader, *_ ) = built(sys.argv[1], d_model=96, n_heads=4, d_ff=192, batch_size=6, dropout=0.0, embedding_dropout=0.0, attention_dropout=0.0)
import common, train
torch.cuda.set_per_process_memory_fraction(0.055); torch.manual_seed(3); model.cuda(); program = model.program
with torch.no_grad():
    for n, p in model.named_parameters():
        if not n.startswith("program."): p.add_(0.05 * torch.randn_like(p))
batches = list(epoch(loader, 40, 4)); c = model.config
class Loader(list): batch_sampler = None
def train_grads(price):
    program.price = price; grads, lines = [], []
    class Still(torch.optim.SGD):
        def step(self, *a): grads.append({n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None})
    keep = {k: v.clone() for k, v in model.state_dict().items()}
    import io; out = io.StringIO()
    train.train_one_epoch(model, Loader(batches), Still(model.parameters(), lr=0.0), torch.device("cuda"), 0.0, gradient_accumulation_steps=2, epoch=300, steps_per_epoch=4, total_epochs=330, log_handle=out, log_location="file")
    model.load_state_dict(keep); return grads, out.getvalue()
def by_hand(price):
    program.price = price; got = []
    keep = {k: v.clone() for k, v in model.state_dict().items()}
    for two in (batches[:2], batches[2:]):
        model.zero_grad()
        for k, b in enumerate(two):
            at = batches.index(b) if False else (0 if two is batches[:2] else 2) + k
            at = k + (2 if got else 0)
            with torch.autocast("cuda", torch.bfloat16): o = model(**{key: b[key].cuda() if torch.is_tensor(b[key]) else b[key] for key in ("input_ids", "example_ids", "sep_indices", "positions_3d", "cu_seqlens", "max_seqlen", "dihedral_ids", "prefix_layout")})
            fade = train._mtp_loss_multiplier((300 + at / 4) / 330, (0.8, 0.9, 1.0)); w = c.mtp_weight * fade
            total = o["output_loss"] + w * o["mtp_loss"] + c.loop_exit_weight * o["loop_exit_loss"]
            names = o["code_colour"]; states = None
            total = total + o["code_loss"]
            for key in ("practice_loss", "added_loss", "added_code_loss"):
                if o.get(key) is not None: total = total + o[key]
            if o.get("added_mtp_loss") is not None: total = total + w * o["added_mtp_loss"]
            (total / 2).backward(); program.count(o["code_raw"], o["code_chosen"], 2); model.train()
        got.append({n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None})
    model.load_state_dict(keep); return got
def gap(a, b): return max(float((x[n] - y[n]).norm() / (y[n].norm() + 1e-6)) for x, y in zip(a, b) for n in y)
free, log0 = train_grads(0.0); again, _ = train_grads(0.0); dear, log1 = train_grads(50.0); mine = by_hand(50.0)
print("switches:", common.SPLICED, common.SPLICED_ADD, common.PRACTICE, "| parameters", len(dear[0]))
print(f"train.py against my own sum, price 50: worst relative gap {gap(dear, mine):.3f}; train.py against itself {gap(free, again):.3f}; price 50 against price 0: {gap(dear, free):.1f}")
print("gradient of the key of none, price 0 and 50:", [round(float(g["program.none"].norm()), 5) for g in free], [round(float(g["program.none"].norm()), 3) for g in dear])
pick = lambda s, *words: [" ".join(w for w in l.split() if w.split("=")[0] in words) for l in s.splitlines() if "codebook" in l or "total_loss" in l][-2:]  # noqa: E731
print("log, price 0: ", pick(log0, "loss", "total_loss", "none", "same_colour", "colours")); print("log, price 50:", pick(log1, "loss", "total_loss", "none", "same_colour", "colours"))
# the price alone, of the ordinary pairs and of the added ones, against my own count
program.price = 0.0; b = batches[0]; f = {}
for price in (0.0, 50.0):
    program.price = price; seen = []
    was = program.pick; program.pick = lambda *a: seen.append(was(*a)) or seen[-1]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): f[price] = model(**{key: b[key].cuda() if torch.is_tensor(b[key]) else b[key] for key in ("input_ids", "example_ids", "sep_indices", "positions_3d", "cu_seqlens", "max_seqlen", "dihedral_ids", "prefix_layout")})
    program.pick = was
each = 50.0 * (1 - seen[0][1][..., 10]).mean(1); plan = b["prefix_layout"]["code_once_plan"]; added = plan.get("added_pairs"); added = torch.zeros(len(each), dtype=torch.bool) if added is None else added; added = added.cuda()
many = (~added).sum()
print(f"price in code_loss {float(f[50.0]['code_loss'] - f[0.0]['code_loss']):.4f}, by hand {float(each[~added].sum() / many):.4f}" + (f"; in added_code_loss {float(f[50.0]['added_code_loss'] - f[0.0]['added_code_loss']):.4f}, by hand {common.SPLICED_ADD_WEIGHT * float(each[added].sum() / many):.4f}" if bool(added.any()) else ""))
