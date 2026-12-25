#!/bin/bash
# mdlarc_neo_go_on.sh <name> <GPU 0-3>    a run of mdlarc_neo_program_run.sh that stopped goes on from its newest checkpoint, under its own switches and settings. One is written every ten epochs, so at most ten are lost.
# Nothing of the run is changed: its settings with the checkpoint in them stand beside the old ones (specs/neo/<name>.again.json), and the log goes on in the same file. It is refused while the run is alive, when its
# training is finished, and when nothing was kept yet; NEED is the free memory asked for in GiB, 57 unless set, as in the launcher.
set -e
unset ${!MDLARC_NEO_@}
[[ $# = 2 && $2 =~ ^[0-3]$ ]] || { sed -n 2,4p "$0"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; W=$E/mdl_work/$1; S=$W/specs/neo/$1; PY=$E/venv_mdl211/bin/python
[ -f $S.json ] && [ -f $S.environment.json ] || { echo "$W is no run of the launcher"; exit 1; }
P=$(pgrep -u "$(id -u)" -f "launch_run.py --config ([^ ]*/)?$1(\.again)?\.json" | head -1); [ -z "$P" ] || { echo "$1 is alive, pid $P"; exit 1; }
D=$R/$($PY -c 'import json, sys; print(json.load(open(sys.argv[1]))["run_name"])' $S.json)/pretrain
[ ! -f $D/tiny.pt ] || { echo "the training of $1 is finished ($D/tiny.pt); only its evaluation can be missing"; exit 1; }
LAST=$(ls -t $D/tiny.rolling.pt $D/tiny.epoch*.pt 2>/dev/null | head -1 || true); [ -n "$LAST" ] || { echo "$D holds no checkpoint yet: delete it and $W and start again"; exit 1; }
[ -n "$BESIDE" ] || for P in $(pgrep -u "$(id -u)" -f "launch_run.py --config"); do grep -qz "^CUDA_VISIBLE_DEVICES=${U[$2]}" /proc/$P/environ 2>/dev/null && { echo "GPU $2 is held by pid $P"; exit 1; }; done
FREE=$(($(nvidia-smi --id=${U[$2]} --query-gpu=memory.free --format=csv,noheader,nounits) / 1024)); [ $FREE -ge ${NEED:-57} ] || { echo "GPU $2 has $FREE GiB free, this run needs ${NEED:-57}"; exit 1; }
$PY -c 'import json, sys; d = json.load(open(sys.argv[1] + ".json")); d["checkpoint"] = sys.argv[2]; json.dump(d, open(sys.argv[1] + ".again.json", "w"), indent=2)' $S $LAST
while IFS= read -r V; do export "$V"; done < <($PY -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $S.environment.json)
cd $W; echo "== goes on from $LAST, $(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M') KST" >> $R/$1.log
MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} nohup $PY launch_run.py --config specs/neo/$1.again.json >> $R/$1.log 2>&1 &
echo "$1 goes on from $LAST on GPU $2 pid $!"
