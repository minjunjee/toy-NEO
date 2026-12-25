"""test_decode.py <off|list> <out.pt>   The evaluation's own prompts and its own greedy decoding with the finished run's weights, on the CPU. list: the network with the token "empty" (row = mean of the ten colours,
whose score can never be above the best colour's), so the answers have to be the same as with off. Prompts only: no answer of any task is read."""
import json, os, sys, time; sys.dont_write_bytecode = True
arm, out = sys.argv[1:3]; H = os.path.dirname(os.path.abspath(__file__)); E = "/data/minjun_dev/toy-NEO/arc/external"; RUN = "neo_on_arc_base_spliced_off_bank_all6_s42"; T0 = time.time()
env = json.load(open(f"{E}/mdl_work/{RUN}/specs/neo/{RUN}.environment.json")); env.update(CUDA_VISIBLE_DEVICES="")
if arm != "off": env.update(MDLARC_NEO_PARTS=arm, MDLARC_NEO_PARTS_SHARE="0.14", MDLARC_NEO_TWO_GRIDS="24")
os.environ.update(env); sys.path[:0] = [H + "/tree/src", H + "/../sequence"]
from pathlib import Path
import torch; torch.set_num_threads(4); torch.compile = lambda fn, **k: fn
import build, common, evaluate, tinytransformer as tt, stand_in
c = torch.load(f"/data/minjun_dev/toy-NEO/runs_mdlarc/{RUN.replace('_', '-')}-d384-e330/pretrain/tiny.pt", map_location="cpu", weights_only=False); st = c["model_state"]
if arm != "off":
    c["config"]["vocab_size"] = 15
    for k in [k for k, v in st.items() if v.dim() == 2 and v.size(0) == 14 and ("token_embedding" in k or "lm_head" in k)]: st[k] = torch.cat((st[k], st[k][:10].mean(0, keepdim=True)))
m = tt.TinyTransformer(build.build_checkpoint_config(c)); m.load_state_dict(st); m.float().eval(); stand_in.install(tt, m); print(arm, "tokens in the output layer", m.lm_head.weight.shape[0], round(time.time() - T0), "s", flush=True)
ds = common.ARCExampleDataset(Path(f"{E}/mdl_work/{RUN}/assets/challenges.json") if os.path.exists(f"{E}/mdl_work/{RUN}/assets/challenges.json") else Path(f"{E}/mdl_work/neo_on_arc_base_s42/assets/challenges.json"), splits=("test",), attention_pattern="pair_group", inference_demo_policy="leave_one_out", augmentation_sampling_mode="context_palette", seed=42, max_augments=80)
a = evaluate._build_inference_attempts(ds, "test", sorted(ds.test_pairs_by_task)[:120], None, 4, True); q = sorted(a, key=lambda x: len(x.prompt))[:48]
with torch.no_grad(): got = evaluate.batched_greedy_generate(m, [x.prompt for x in q], [x.task_embedding_ids for x in q], torch.device("cpu"), max_new_tokens=130, cached_positions=[x.positions for x in q], dihedral_ids=[x.dihedral_index for x in q], temperature=0.0)
torch.save(dict(prompts=[(x.task_id, list(map(int, x.prompt)), x.dihedral_index) for x in q], got=got), out); print("prompts", len(q), "tokens", sum(len(x.prompt) for x in q), round(time.time() - T0), "s", type(got), flush=True)
