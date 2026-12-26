#!/bin/bash
# tests/elsewhere.sh <run> <GPU 0-3> <script.py> [arguments]     as scripts/arc/lists/run.sh, for a run whose files stand in MDL_WORK and MDL_RUNS instead of the usual two folders
[ $# -ge 3 ] && [[ $2 =~ ^[0-3]$ ]] && [ -d "$MDL_WORK/$1/src" ] && [ -d "$MDL_RUNS" ] || { sed -n 2p "$0"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
H=$(cd "$(dirname "$0")" && pwd); LISTS=$(cd "$H/../../../../scripts/arc/lists" && pwd); [[ $3 == */* ]] && S=$3 || S=$LISTS/$3
FREE=$(($(nvidia-smi --id=${U[$2]} --query-gpu=memory.free --format=csv,noheader,nounits) / 1024)); [ $FREE -ge 8 ] || { echo "GPU $2 has $FREE GiB free, this needs 8"; exit 1; }
while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $MDL_WORK/$1/specs/neo/$1.environment.json)
export CUDA_VISIBLE_DEVICES=${U[$2]} OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$LISTS
exec /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B "$H/elsewhere.py" "$S" "$1" "${@:4}"
