#!/bin/bash
# memory.sh <GPU 0-3> <out of heavy_batches.py>      the real training on the heaviest batches of the whole run, without the memory taken at the start, so that the peak of every single batch is seen. Three minutes, 50 GiB. Under TRIAL, removed afterwards
P=$(cd "$(dirname "$0")/.." && pwd); T=${TRIAL:-/data/minjun_dev/toy-NEO/arc/cutbank/trial}/memory; N=neo_on_arc_rearc_cutbank_all6_s42; [ -s "$2" ] || { sed -n 2p "$0"; exit 1; }
export MDL_WORK=$T/work MDL_RUNS=$T/runs HEAVY=$(realpath "$2"); ONLY_FILES=1 bash $P/run_cut.sh $N $1 > /dev/null || exit 1
cp $P/tests/heavy.py $MDL_WORK/$N/src/; python3 - $MDL_WORK/$N/src/train.py <<'E2'
import sys
t = open(sys.argv[1]).read(); a = "self._iter = iter(dataloader)"; assert t.count(a) == 1; open(sys.argv[1], "w").write(t.replace(a, 'self._iter = __import__("heavy").batches()'))
E2
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $MDL_WORK/$N/specs/neo/$N.environment.json)
cd $MDL_WORK/$N; MDLARC_RUNS_DIR=$MDL_RUNS CUDA_VISIBLE_DEVICES=${U[$1]} timeout 900 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python launch_run.py --config specs/neo/$N.json > $T/memory.log 2>&1; grep -E "^heavy|OutOfMemory" $T/memory.log
