#!/bin/bash
# tests/trial.sh <GPU 0-3> [epochs]     one real start with the launcher and the true settings, under other folders, stopped after some epochs (4). Keeps a checkpoint of every epoch, so the save at the end of an epoch is tried too.
# Then practice_loss.py reads those checkpoints. Remove TRIAL afterwards (tests/trial_clean.sh).
P=$(cd "$(dirname "$0")/.." && pwd); T=${TRIAL:-/data/minjun_dev/toy-NEO/arc/cutbank/trial}; N=neo_on_arc_rearc_cutbank_all6_s42; LAST=${2:-4}
export MDL_WORK=$T/work MDL_RUNS=$T/runs EVERY=1; mkdir -p $T
TZ=Asia/Seoul date '+%F %H:%M:%S KST'; bash $P/run_cut.sh $N $1 || exit 1
read A B < $MDL_RUNS/$N.pids; L=$MDL_RUNS/$N.log; echo "the trial's own processes: $A $B"
while kill -0 $A 2> /dev/null && ! grep -q "^epoch_stats epoch=$LAST " $L; do sleep 3; done
# the checkpoint of the last epoch is written after its line in the log
for I in $(seq 60); do [ -s $MDL_RUNS/${N//_/-}-d384-e330/pretrain/tiny.epoch$(printf %03d $LAST).pt ] && break; sleep 2; done; sleep 5
kill $B 2> /dev/null; for I in $(seq 60); do kill -0 $A 2> /dev/null || break; sleep 1; done; kill -0 $A 2> /dev/null && kill $A
TZ=Asia/Seoul date '+%F %H:%M:%S KST'; echo stopped; grep -E "^(epoch=[0-9]+ lr|bank |codebook |epoch_stats |reserved)|Error|error" $L | cut -c1-900; ls -la $MDL_RUNS/${N//_/-}-d384-e330/pretrain
