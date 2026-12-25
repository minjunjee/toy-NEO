#!/bin/bash
# watch.sh <run> <GPU>    the looks during a training, by themselves: every new tiny.rolling.pt until epoch 150, then every second one, goes through look.py (2 minutes); epochs 150, 200, 250 and 300 also go through marks.py (3 to 5 minutes)
#                         and stand beside the run without a colour place at the same epoch. One job at a time, at most 6 GiB. It reads only: nothing of the training is touched or stopped; it ends with the training.
#   nohup ./watch.sh <run> <GPU> > out/watch.log 2>&1 &
H=$(cd "$(dirname "$0")" && pwd); export GPU=$2; [ $# = 2 ] || { sed -n 2,5p "$0"; exit 1; }
PY="/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"; if [[ $1 = /* ]]; then D=$1/pretrain; LOG=$1/log; else D=/data/minjun_dev/toy-NEO/runs_mdlarc/${1//_/-}-d384-e330/pretrain; LOG=/data/minjun_dev/toy-NEO/runs_mdlarc/$1.log; fi; N=$(basename $1); SEEN=
while true; do
  T=$(stat -c %Y $D/tiny.rolling.pt 2>/dev/null)
  if [ -n "$T" ] && [ "$T" != "$SEEN" ]; then SEEN=$T
    E=$($PY -c 'import sys, torch; print(torch.load(sys.argv[1], map_location="cpu", weights_only=False, mmap=True)["epoch"])' $D/tiny.rolling.pt)
    if [ "$E" -le 150 ] || [ $((E % 20)) = 0 ]; then echo "== $(TZ=Asia/Seoul date '+%d %b %H:%M') KST, epoch $E"; $PY $H/log.py $1 | tail -9; CHECKPOINT=tiny.rolling.pt $H/run.sh $1 look.py | sed -n '/^$/,$p'; fi
  fi
  for E in 150 200 250 300; do F=$D/tiny.epoch$E.pt
    if [ -f $F ] && [ ! -f $H/out/marks-$N-epoch$E.json ] && [ ! -f $H/out/tried-$N-$E ]; then touch $H/out/tried-$N-$E; echo "== $(TZ=Asia/Seoul date '+%d %b %H:%M') KST, marks at epoch $E"; CHECKPOINT=tiny.epoch$E.pt $H/run.sh $1 marks.py > $H/out/marks-$N-$E.log 2>&1 || tail -3 $H/out/marks-$N-$E.log; $PY $H/report.py $N $E; fi
  done
  [ -n "$ONCE" ] || [ -f $D/tiny.pt ] && break
  [ $(($(date +%s) - $(stat -c %Y $LOG))) -lt 7200 ] || { echo "the log has not moved for two hours"; exit 1; }
  sleep 60
done
echo "== the training has ended: ./run.sh $1 marks.py, look.py, whole.py, parts.py, then report.py $N"
