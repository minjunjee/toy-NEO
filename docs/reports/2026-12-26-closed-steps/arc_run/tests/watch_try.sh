#!/bin/bash
# watch_try.sh      marks/watch.sh on a made-up training: the gate's weights stand as the checkpoints of a run that "appear" one after another, the log grows, two submissions and a score are written at the end.
# The watch is started late, when the newest checkpoint is that of epoch 230: it has to say the loss of epochs 202 to 205 and to look at 220 all the same; then 250, 300 and the end come.
# FEW questions a look (40 unless set). Everything of the made-up run lies in /data/.../closed_steps_test/marks_{work,runs}; the looks in marks/out/*xgate*.
cd "$(dirname "$0")/.."; B=$PWD; T=/data/minjun_dev/toy-NEO/closed_steps_test; R=neo_on_arc_base_spliced_off_bank_all6_many_lists_from200_xgate_s42; D=$T/marks_runs/${R//_/-}-d384-e330/pretrain; LOG=$T/marks_runs/$R.log; PY="/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"
export MDL_WORK=$T/marks_work MDL_RUNS=$T/marks_runs LOCK=$B/gpu2.lock FEW=${FEW:-40} NO_MANY=1 EVERY=5; rm -f $D/*.pt $LOG marks/out/*xgate*; rm -rf $T/marks_work/$R/runs
put() { $PY -c 'import sys, torch; c = torch.load(sys.argv[1], map_location="cpu", weights_only=False); c["epoch"] = int(sys.argv[2]); torch.save(c, sys.argv[3])' weights/as_run_half_3000.pt $1 $D/part && mv $D/part $D/$2; }
said() { for e in $(seq $1 $2); do echo "epoch=$e lr=4.00e-03 loss=0.0350 mtp_loss=0.07 total_loss=0.08 color_accuracy=98.79% special_token_accuracy=99.39% exact_output_accuracy=46.36%"; echo "more epoch=$e asked=4000 right=20.88% color_accuracy=97.53% loss=0.0761 mtp_loss=0.1162 total_loss=0.1553 weight=0.6"; done >> $LOG; }
until_there() { for i in $(seq 1200); do [ -s marks/out/verdict-$R-$1.txt ] && return; sleep 2; done; echo "no verdict of $1"; }
mkdir -p $D $T/marks_work/$R/specs/neo; cp -r tree/src $T/marks_work/$R/; W0=$(ls -d $T/files/work/*_from200_s42 | head -1); cp $W0/specs/neo/*_s42.environment.json $T/marks_work/$R/specs/neo/$R.environment.json          # switches: launcher called with ONLY_FILES=1 before
said 201 230; put 220 tiny.epoch220.pt; put 230 tiny.rolling.pt; marks/watch.sh $R 2 > tests/out/watch_try.txt 2>&1 & W=$!; until_there epoch220; said 231 250; put 250 tiny.epoch250.pt; until_there epoch250; said 251 330; put 300 tiny.epoch300.pt; put 330 tiny.pt; until_there epoch330
for n in final final_with_lists; do mkdir -p $T/marks_work/$R/runs/x/evals/$n; python3 - $T/marks_work/$R/runs/x/evals/$n $n <<'P'
import json, sys; f, n = sys.argv[1:]; S = "/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_s42/runs/neo-on-arc-base-spliced-off-bank-all6-s42-d384-e330/evals/final/"
for k in ("submission.json", "score.json"): open(f"{f}/{k}", "w").write(open(S + k).read())
if n != "final": json.dump(dict(searched=168, second_attempts=[]), open(f + "/lists.json", "w"))
P
done; echo "With lists as second attempts: 1/400 (0.1%)" >> $LOG; echo "Official ARC style scoring" >> $LOG; wait $W; echo "watch ended with $?"
