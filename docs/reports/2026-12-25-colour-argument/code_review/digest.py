"""A fingerprint of every thing the loader hands over, batch after batch, and of the network it starts from."""
import hashlib, sys
from setup import *
args, (model, dataset, loader, *_ ) = built(sys.argv[1], d_model=48, n_heads=4, d_ff=64, run=sys.argv[2])
import common
def feed(h, v, name=""):
    if torch.is_tensor(v): h.update(name.encode() + str(v.dtype).encode() + str(tuple(v.shape)).encode() + v.numpy().tobytes())
    elif isinstance(v, dict): [feed(h, v[k], name + "/" + str(k)) for k in sorted(v)]
    else: h.update((name + repr(v)).encode())
def big(v): return v.numel() if torch.is_tensor(v) else 0
h, n, most_tokens, most_pairs = hashlib.sha256(), 0, (0, 0), (0, 0)
loader.batch_sampler.drop_last = True
for e in map(int, sys.argv[3].split(",")):
    for b in epoch(loader, e, int(sys.argv[4])):
        feed(h, b); n += 1; p = len(b["prefix_layout"]["code_once_plan"]["pair_sequence"]); most_tokens = max(most_tokens, (big(b["input_ids"]), p)); most_pairs = max(most_pairs, (p, big(b["input_ids"])))
w = hashlib.sha256(); [w.update(k.encode() + v.numpy().tobytes()) for k, v in sorted(model.state_dict().items()) if k.split(".")[-1] not in ("ask", "key", "none")]
r = hashlib.sha256(torch.rand(4).numpy().tobytes())
print(n, "batches", h.hexdigest()[:16], "| start weights", w.hexdigest()[:16], "| random state after building", r.hexdigest()[:8], "| most tokens, pairs", most_tokens, most_pairs, "|", common.GROUP_SEQUENCE_FORMAT[-40:])
