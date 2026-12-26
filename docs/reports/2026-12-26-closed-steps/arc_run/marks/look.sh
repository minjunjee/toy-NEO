#!/bin/bash
# look.sh <run> <GPU 0-3> <220|250|300|330>     the marks of the two closed steps at one epoch of a run with lists, then the verdict. 1 to 3 minutes on the card, under 6 GiB; one job at a time (gpuN.lock in this folder). Reads only: nothing of the training is touched.
# The checkpoint is tiny.epoch<NNN>.pt, for 330 tiny.pt, else tiny.rolling.pt if that is the one of this epoch (it is copied first, because the training writes it anew every ten epochs). CKPT=<file> takes another file.
[[ $# = 3 && $2 =~ ^[0-3]$ && $3 =~ ^[0-9]+$ ]] || { sed -n 2,3p "$0"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
H=$(cd "$(dirname "$0")" && pwd); E=/data/minjun_dev/toy-NEO/arc/external; W=${MDL_WORK:-$E/mdl_work}/$1; R=${MDL_RUNS:-/data/minjun_dev/toy-NEO/runs_mdlarc}; PY="$E/venv_mdl211/bin/python -B"; e=$(printf %03d $((10#$3))); O=$H/out; mkdir -p $O
J=$W/specs/neo/$1.environment.json; [ -f $J ] || { echo "no $J"; exit 1; }
unset ${!MDLARC_NEO_@}; while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $J)
D=$(ls -d $R/${1//_/-}-d384-e330/pretrain 2> /dev/null || ls -d $R/${1//_/-}-d*/pretrain | head -1); F=$CKPT; T=
if [ -z "$F" ]; then
  if [ $e = 330 ]; then F=$D/tiny.pt; else F=$D/tiny.epoch$e.pt; fi
  if [ ! -f $F ]; then T=$O/rolling-$1-$e.pt; cp $D/tiny.rolling.pt $T 2> /dev/null; F=$T; fi
fi
trap '[ -z "$T" ] || rm -f $T' EXIT; [ -f "$F" ] || { echo "no checkpoint of epoch $3 of $1 in $D"; exit 1; }
[ -n "$CKPT" ] || $PY -c 'import sys, torch; e = torch.load(sys.argv[1], map_location="cpu", weights_only=False, mmap=True)["epoch"]; sys.exit(0 if e == int(sys.argv[2]) else f"{sys.argv[1]} is of epoch {e}, not {int(sys.argv[2])}")' $F $e || exit 1
export SRC=${SRC:-$W/src} CUDA_VISIBLE_DEVICES=${U[$2]} OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
echo "== $1, epoch $3, $(TZ=Asia/Seoul date '+%d %b %H:%M') KST, card $2"
flock ${LOCK:-$H/gpu$2.lock} bash -c 'for i in $(seq ${WAITS:-270}); do F=$(nvidia-smi --id=$CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader,nounits); [ $F -ge 8000 ] && break; sleep 20; done; [ $F -ge 8000 ] || { echo "only $F MiB free on the card"; exit 1; }; exec timeout 1200 nice -n 10 "$@"' x $PY $H/look.py $F $O/look-$1-epoch$e.json > $O/look-$1-epoch$e.log 2>&1 || { tail -5 $O/look-$1-epoch$e.log; exit 1; }
$PY $H/verdict.py $1 | tee $O/verdict-$1-epoch$e.txt
