#!/bin/bash
# mdlarc_neo_rearc_run.sh <name> <GPU 0-3> <cross: all|end> <tail k> <demo reads: pair+target|pair> <code: layerwise|once> [epochs] [batch] [accumulation] [skip evals 0|1]
# One training and evaluation of the best author setting (configs/arc_mdl/repro_rearc_b16.json: RE-ARC examples of the 400 ARC-AGI-1
# training tasks, ConceptARC, the non-overlapping ARC-AGI-2 tasks and the demonstrations of the 400 evaluation tasks, seed 42, scale
# augmentation, batch 16 accumulated over 4) in the modified copy mdlARC_neo_tail under the given NEO constraints (see
# mdlarc_neo_run.sh). The built data of the unconstrained run repro_rearc is reused, so both runs train on the same files. The
# evaluation is votes over 80 views without likelihood re-ranking, which the constrained lookup does not support.
set -e
[ "$2" -ge 0 ] && [ "$2" -le 3 ] || { echo "GPU 0 to 3 only"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; W=$E/mdl_work/$1; A=$E/mdl_work/repro_rearc/assets
[ -d $W ] && { echo "$W exists"; exit 1; }
rsync -a --exclude runs --exclude assets --exclude __pycache__ $E/mdlARC_neo_tail/ $W/
ln -sfn $E/mdlARC/assets_tmp $W/assets_tmp
mkdir -p $W/specs/neo $W/assets
cp $A/challenges.json $A/solutions.json $W/assets/
ln -s $A/rearc_challenges.json $W/assets/rearc_challenges.json
$E/venv_mdl211/bin/python - "$1" "${7:-330}" "${8:-16}" "${9:-4}" "${10:-0}" <<'PY'
import json, sys
from pathlib import Path
E = Path("/data/minjun_dev/toy-NEO/arc/external"); name, epochs, batch, accumulate, skip = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] == "1"
d = json.loads(Path("/home/minjun_dev/toy-NEO/configs/arc_mdl/repro_rearc_b16.json").read_text())
d["run_name"] = name.replace("_", "-") + f"-rearc-d384-e{epochs}"
d["skip_data_build"] = True
d["defaults"].update(epochs=epochs, batch_size=batch, gradient_accumulation_steps=accumulate)
d["pretrain"]["epochs"] = epochs
d["skip_evals"] = skip
d["eval_defaults"].update(inference_rescore=False, batch_size=96)
d["evals"] = {} if skip else {"final": {"checkpoint": "pretrain.final", "mode": "full-decode"}}
(E / "mdl_work" / name / "specs/neo" / f"{name}.json").write_text(json.dumps(d, indent=2))
PY
cd $W
MDLARC_NEO_CROSS_KEYS=$3 MDLARC_NEO_CROSS_TAIL=$4 MDLARC_NEO_DEMO_READS=$5 MDLARC_NEO_CODE=$6 MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} \
  nohup $E/venv_mdl211/bin/python launch_run.py --config specs/neo/$1.json > $R/$1.log 2>&1 &
echo "$1 (best setting; cross $3, tail $4, demo reads $5, code $6) on GPU $2 pid $!"
