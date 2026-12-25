"""usage: real.py <tree/src> <two grids> <out.pt>   A trained checkpoint on ordinary questions, on the CPU: decoded tokens and prompt logits. Prompts only, no answer is read."""
import json, os, sys; sys.dont_write_bytecode = True
src, two, out = sys.argv[1:4]; H = os.path.dirname(os.path.abspath(__file__)); E = "/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_s42"
os.environ.update(json.load(open(E + "/specs/neo/neo_on_arc_base_spliced_off_s42.environment.json")), CUDA_VISIBLE_DEVICES="", MDLARC_NEO_TWO_GRIDS=two); sys.path[:0] = [src, H]
from pathlib import Path
import torch; torch.set_num_threads(8)
import build, common, evaluate, stand_in, tinytransformer as tt
c = torch.load("/data/minjun_dev/toy-NEO/runs_mdlarc/neo-on-arc-base-spliced-off-s42-d384-e330/pretrain/tiny.pt", map_location="cpu", weights_only=False)
torch.manual_seed(0); m = tt.TinyTransformer(build.build_checkpoint_config(c)); build._load_model_state(m, c, c["embedding_task_ids"]); stand_in.install(tt, m); m.eval()
ds = common.ARCExampleDataset(Path(E + "/assets/challenges.json"), splits=("test",), attention_pattern="pair_group", inference_demo_policy="leave_one_out", augmentation_sampling_mode="context_palette", seed=42, max_augments=80)
asked = sorted(evaluate._build_inference_attempts(ds, "test", sorted(ds.test_pairs_by_task)[:200], None, 1, True), key=lambda a: len(a.prompt))[20:52]; ids = [a.task_embedding_ids for a in asked]
pre = evaluate._prefill_prompts(m, [a.prompt for a in asked], ids, torch.device("cpu"), max_new_tokens=60, dihedral_ids=[a.dihedral_index for a in asked])
got = evaluate.batched_greedy_generate(m, [a.prompt for a in asked], ids, torch.device("cpu"), max_new_tokens=60, cached_positions=[a.positions for a in asked], dihedral_ids=[a.dihedral_index for a in asked], temperature=0.0)
torch.save(dict(logits=pre.outputs["logits"], decoded=got), out); print(len(asked), "questions")
