#!/bin/bash
# mdlarc_neo_run.sh <name> <GPU 0-3> <cross: all|end> <tail k> <demo reads: pair+target|pair> <code: layerwise|once> [epochs] [batch] [accumulation] [skip evals 0|1] [training seed]
# One training and evaluation of the RE-ARC-free author setting (specs/data_squeeze/arc1_d384x6.json) in the modified copy
# mdlARC_neo_tail under the given NEO constraints:
#   cross end, tail k    the target pair reads only the last k tokens of each demonstration pair (k = 1: the end token alone)
#   demo reads pair      a demonstration pair reads itself alone
#   code once            those last k tokens are run to the end of the stack first and read as fixed vectors at every layer
# The evaluation is plain votes over 80 views. Epochs, batch size and accumulation default to the spec's (330, 32, 2). The training
# seed defaults to the spec's 42; the evaluation keeps its own seed 42, so every run is decoded on the same views.
# all 1 pair+target layerwise is the unconstrained model (the copy then computes exactly what the original repository does).
set -e
[ "$2" -ge 0 ] && [ "$2" -le 3 ] || { echo "GPU 0 to 3 only"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; W=$E/mdl_work/$1
[ -d $W ] && { echo "$W exists"; exit 1; }
rsync -a --exclude runs --exclude assets --exclude __pycache__ $E/mdlARC_neo_tail/ $W/
ln -sfn $E/mdlARC/assets_tmp $W/assets_tmp
mkdir -p $W/specs/neo
$E/venv_mdl211/bin/python - "$1" "${7:-330}" "${8:-32}" "${9:-2}" "${10:-0}" "${11:-42}" <<'PY'
import json, sys
from pathlib import Path
E = Path("/data/minjun_dev/toy-NEO/arc/external"); name, epochs, batch, accumulate, skip = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] == "1"
d = json.loads((E / "mdlARC/specs/data_squeeze/arc1_d384x6.json").read_text())
d["run_name"] = name.replace("_", "-") + f"-d384-e{epochs}"
d["defaults"].update(epochs=epochs, batch_size=batch, gradient_accumulation_steps=accumulate, seed=int(sys.argv[6]))
d["pretrain"]["epochs"] = epochs
d["skip_evals"] = skip
d["eval_defaults"]["inference_rescore"] = False
d["evals"] = {} if skip else {"final": {"checkpoint": "pretrain.final", "mode": "full-decode"}}
(E / "mdl_work" / name / "specs/neo" / f"{name}.json").write_text(json.dumps(d, indent=2))
PY
cd $W
MDLARC_NEO_CROSS_KEYS=$3 MDLARC_NEO_CROSS_TAIL=$4 MDLARC_NEO_DEMO_READS=$5 MDLARC_NEO_CODE=$6 MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} \
  nohup $E/venv_mdl211/bin/python launch_run.py --config specs/neo/$1.json > $R/$1.log 2>&1 &
echo "$1 (cross $3, tail $4, demo reads $5, code $6) on GPU $2 pid $!"
