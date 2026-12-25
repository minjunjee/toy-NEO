#!/bin/bash
# look.sh <run> <GPU 0-3> [epoch, 330 unless given] [--few <run of FEW>]      waits until the checkpoint of that epoch stands, measures it (2.5 minutes on the card, 5 GiB) and says by the fixed limits what follows (verdict.py).
# Stops and starts nothing. After the last epoch it also waits for the score. WAIT=<seconds> gives up after that time (86400).
[[ $# -ge 2 && $2 =~ ^[0-3]$ && ${3:-330} =~ ^(50|100|150|200|250|330)$ ]] || { sed -n 2,3p "$0"; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); R=${MDL_RUNS:-/data/minjun_dev/toy-NEO/runs_mdlarc}; run=$1 gpu=$2 e=${3:-330}; shift 2; [ $# = 0 ] || shift
if [ $e = 330 ]; then c=tiny.pt; t=; else c=tiny.epoch$(printf %03d $e).pt; t=-epoch$(printf %03d $e); fi; f=$R/${run//_/-}-d384-e330/pretrain/$c; end=$(($(date +%s) + ${WAIT:-86400}))
until [ -f $f ] && { [ $e != 330 ] || grep -q "^Official ARC style scoring" $R/$run.log; }; do [ $(date +%s) -lt $end ] || { echo "no $f in time"; exit 1; }; sleep 20; done; sleep 5
[ -f $H/out/marks-$run$t.pkl ] && [ $H/out/marks-$run$t.pkl -nt $f ] || CKPT=$c $H/run.sh $run $gpu marks.py > $H/out/marks-$run$t.log 2>&1 || { tail -5 $H/out/marks-$run$t.log; exit 1; }
/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B $H/verdict.py $run --epoch $e "$@" | tee $H/out/verdict-$run$t.txt
