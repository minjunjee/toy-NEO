#!/bin/bash
# watch.sh <run> <GPU 0-3>      the looks during and after a training with lists, by themselves: after epoch 205 the ordinary loss beside MANY's (from the logs, no card), epochs 220, 250, 300 and 330 as their checkpoints appear, each followed by the
#                               verdict; at the end, when the scores are there, the verdict once more. It may be started late: the checkpoints are kept, and what is there is looked at, in order.
#                               At 250 and 330 also MANY's own marks (many.sh), 2.5 minutes more. Reads only: it stops and starts nothing, somebody has to read what it says. It ends with the training, or when the log has not moved for two hours.
#   nohup ./watch.sh <run> <GPU> > out/watch-<run>.log 2>&1 &
H=$(cd "$(dirname "$0")" && pwd); [[ $# = 2 && $2 =~ ^[0-3]$ ]] || { sed -n 2,5p "$0"; exit 1; }
R=${MDL_RUNS:-/data/minjun_dev/toy-NEO/runs_mdlarc}; PY="/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"; LOG=$R/$1.log; now() { TZ=Asia/Seoul date '+%d %b %H:%M'; }
D=$R/${1//_/-}-d384-e330/pretrain; [ -d $D ] || D=$(ls -d $R/${1//_/-}-d*/pretrain 2> /dev/null | head -1); DONE=" "
look() { [[ $DONE = *" $1 "* ]] && return; DONE="$DONE$1 "; echo "== $(now) KST, epoch $1"; $H/look.sh $RUN $GPU $1 || echo "the look at epoch $1 failed, by hand: $H/look.sh $RUN $GPU $1"; [[ $1 = 250 || $1 = 330 ]] && [ -z "$NO_MANY" ] && { $H/many.sh $RUN $GPU $1 || echo "MANY's marks at epoch $1 failed, by hand: $H/many.sh $RUN $GPU $1"; }; }
RUN=$1; GPU=$2; echo "== $(now) KST, waiting for $RUN"
while true; do
  [ -d "$D" ] || D=$(ls -d $R/${1//_/-}-d*/pretrain 2> /dev/null | head -1)
  [[ $DONE = *" 205 "* ]] || ! grep -q "^epoch=205 lr" $LOG 2> /dev/null || { DONE="$DONE""205 "; echo "== $(now) KST, epoch 205"; $PY $H/verdict.py $RUN | tee $H/out/verdict-$RUN-epoch205.txt; }
  for E in 220 250 300; do [ -f "$D/tiny.epoch$E.pt" ] && look $E; done
  if [ -f "$D/tiny.pt" ]; then for E in 220 250 300; do [ -f "$D/tiny.epoch$E.pt" ] && look $E; done; look 330; break; fi
  [ $(($(date +%s) - $(stat -c %Y $LOG 2> /dev/null || date +%s))) -lt 7200 ] || { echo "the log has not moved for two hours"; exit 1; }
  sleep ${EVERY:-60}
done
echo "== $(now) KST, the training has ended, waiting for the scores"
for i in $(seq 240); do grep -q "^With lists as second attempts\|^The search for lists failed\|^Official ARC style scoring" $LOG && break; sleep 30; done
for i in $(seq 60); do grep -q "^Official ARC style scoring" $LOG && break; sleep 10; done; $PY $H/verdict.py $RUN | tee $H/out/verdict-$RUN-end.txt
