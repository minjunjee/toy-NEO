#!/bin/bash
# looks.sh <run> <GPU 0-3>      all looks of a training, one after another as its checkpoints appear: 50, 100, 150, 200 and the end. nohup looks.sh <run> <GPU> > looks.log & . Stops nothing: it only says what the limits say.
H=$(cd "$(dirname "$0")" && pwd); [[ $# = 2 && $2 =~ ^[0-3]$ ]] || { sed -n 2p "$0"; exit 1; }
for e in 50 100 150 200 330; do echo "== $(TZ=Asia/Seoul date '+%d %b %H:%M') KST, waiting for epoch $e"; $H/look.sh $1 $2 $e || echo "the look at epoch $e failed"; done
