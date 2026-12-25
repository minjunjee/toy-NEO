"""GPU 1. What do the questions' pairs do to the running mean, and through it to the codes that ordinary pairs get? The control's own weights at an epoch, real batches with 8 questions; no gradient.   centre.py <epoch file> <batches>"""
import json, os, sys; from pathlib import Path; sys.dont_write_bytecode = True
C, RUN, D = Path(__file__).resolve().parent, "neo_on_arc_rearc_all6_s42", Path("/data/minjun_dev/toy-NEO"); W = D / "arc/external/mdl_work" / RUN; T = C.parent / "tree"
os.environ.update(json.loads((W / f"specs/neo/{RUN}.environment.json").read_text()), MDLARC_NEO_BANK="8", MDLARC_NEO_BANK_WEIGHT="0.5"); sys.path.insert(0, str(T / "mdlARC_neo_bank_beside/src"))
import torch, common, tinytransformer as tt; from torch.nn.functional import normalize; from build import build_checkpoint_config
torch.cuda.set_per_process_memory_fraction(0.07); saved = torch.load(sys.argv[1], map_location="cpu", weights_only=False); cfg = build_checkpoint_config(saved); model = tt.TinyTransformer(cfg); model.load_state_dict(saved["model_state"]); model.cuda().eval(); p = model.program; raws = {"ordinary": [], "bank": []}
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    for batch in torch.load(C / "tmp/batches.pt", weights_only=False)[:int(sys.argv[2])]:
        for kind, got in raws.items():
            seqs = [s for s in batch if s[3] == kind]
            for i in range(0, len(seqs), 4):
                part = seqs[i: i + 4]; ids = torch.cat([s[0] for s in part]); cu = torch.tensor([0] + [len(s[0]) for s in part]).cumsum(0).int()
                got.append(model(ids.cuda(), torch.zeros((len(part), 2), dtype=torch.int32).cuda(), dihedral_ids=torch.zeros(len(part), dtype=torch.int32).cuda(), sep_indices=torch.tensor([s[2] for s in part], dtype=torch.int32).cuda(), positions_3d=torch.cat([s[1] for s in part]).cuda(), cu_seqlens=cu.cuda(), max_seqlen=int(cu.diff().max()))["code_raw"].float())
a, q = (torch.cat(v).float() for v in raws.values()); book = normalize(p.codes.float(), dim=-1); choose = lambda v, c: (normalize(v - c, dim=-1) @ book.T).argmax(-1); share = len(q) / (len(a) + len(q)); own = a.mean(0); mixed = (1 - share) * own + share * q.mean(0)  # noqa: E731

def spread(c): n = torch.bincount(c.flatten(), minlength=len(book)).double(); x = n[n > 0] / n.sum(); return float(torch.exp(-(x * x.log()).sum()))
print(Path(sys.argv[1]).name, "| pairs", len(a), len(q), f"questions' share {share:.2f} | the mean moves by", round(float((mixed - own).norm(dim=-1).mean() / (a - own).norm(dim=-1).mean()), 3), "of the usual distance of a pair from it | codes of ordinary pairs that change with it", round(float((choose(a, own) != choose(a, mixed)).float().mean()), 3),
      "| the saved mean against the ordinary one, codes that change", round(float((choose(a, own) != choose(a, p.centre)).float().mean()), 3), "| evenly used codes: ordinary pairs alone", round(spread(choose(a, p.centre))), "with the questions'", round(spread(torch.cat([choose(a, p.centre), choose(q, p.centre)]))))
