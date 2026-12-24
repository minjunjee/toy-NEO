#!/bin/bash
# mdlarc_neo_code_launch.sh <name> <GPU 0-3> [epochs] [batch size] [accumulation] [skip evals: 0|1] [code: once|layerwise] [passes: split|full]
# One training and evaluation of the RE-ARC-free author setting (specs/data_squeeze/arc1_d384x6.json) in the modified copy
# mdlARC_neo_code under all three NEO constraints: the target pair reads one end token a demonstration pair, a demonstration pair
# reads itself alone, and (code: once) the pair's code is computed once and read at every layer. The evaluation is plain votes.
# Epochs, batch size and accumulation default to the spec's (330, 32, 2); the others are for short timing runs.
set -e
[ "$2" -ge 0 ] && [ "$2" -le 3 ] || { echo "GPU 0 to 3 only"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; W=$E/mdl_work/$1
[ -d $W ] && { echo "$W exists"; exit 1; }
rsync -a --exclude runs --exclude assets --exclude __pycache__ $E/mdlARC_neo_code/ $W/
ln -sfn $E/mdlARC/assets_tmp $W/assets_tmp
mkdir -p $W/specs/neo
$E/venv_mdl211/bin/python - "$1" "${3:-330}" "${4:-32}" "${5:-2}" "${6:-0}" <<'PY'
import json, sys
from pathlib import Path
E = Path("/data/minjun_dev/toy-NEO/arc/external"); name, epochs, batch, accumulate, skip = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] == "1"
d = json.loads((E / "mdlARC/specs/data_squeeze/arc1_d384x6.json").read_text())
d["run_name"] = name.replace("_", "-") + f"-d384-e{epochs}"
d["defaults"].update(epochs=epochs, batch_size=batch, gradient_accumulation_steps=accumulate)
d["pretrain"]["epochs"] = epochs
d["skip_evals"] = skip
d["eval_defaults"]["inference_rescore"] = False
d["evals"] = {} if skip else {"final": {"checkpoint": "pretrain.final", "mode": "full-decode"}}
(E / "mdl_work" / name / "specs/neo" / f"{name}.json").write_text(json.dumps(d, indent=2))
PY
cd $W
MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=${7:-once} MDLARC_NEO_CODE_PASSES=${8:-split} MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} \
  nohup $E/venv_mdl211/bin/python launch_run.py --config specs/neo/$1.json > $R/$1.log 2>&1 &
echo "$1 (cross end, demo reads pair, code ${7:-once}, passes ${8:-split}) on GPU $2 pid $!"
