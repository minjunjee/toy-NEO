#!/bin/bash
# mdlarc_neo_launch.sh <name> <cross keys: all|end> <demo reads: pair+target|pair> <GPU 0-3>
# One training and evaluation of the RE-ARC-free author setting (specs/data_squeeze/arc1_d384x6.json) in the modified copy mdlARC_neo
# under the given NEO constraints. The evaluation is plain votes: the likelihood re-ranking path is not narrowed and refuses to run.
set -e
[ "$4" -ge 0 ] && [ "$4" -le 3 ] || { echo "GPU 0 to 3 only"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; W=$E/mdl_work/$1
[ -d $W ] && { echo "$W exists"; exit 1; }
rsync -a --exclude runs --exclude assets --exclude __pycache__ $E/mdlARC_neo/ $W/
ln -sfn $E/mdlARC/assets_tmp $W/assets_tmp
mkdir -p $W/specs/neo
$E/venv_mdl211/bin/python - "$1" <<'PY'
import json, sys
from pathlib import Path
E = Path("/data/minjun_dev/toy-NEO/arc/external"); name = sys.argv[1]
d = json.loads((E / "mdlARC/specs/data_squeeze/arc1_d384x6.json").read_text())
d["run_name"] = name.replace("_", "-") + "-d384-e330"
d["eval_defaults"]["inference_rescore"] = False
d["evals"] = {"final": {"checkpoint": "pretrain.final", "mode": "full-decode"}}
(E / "mdl_work" / name / "specs/neo" / f"{name}.json").write_text(json.dumps(d, indent=2))
PY
cd $W
MDLARC_NEO_CROSS_KEYS=$2 MDLARC_NEO_DEMO_READS=$3 MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$4]} nohup $E/venv_mdl211/bin/python launch_run.py --config specs/neo/$1.json > $R/$1.log 2>&1 &
echo "$1 (cross $2, demo reads $3) on GPU $4 pid $!"
