#!/bin/bash
# launcher_small.sh many | lists     behind gpu.sh. The two launchers with a tiny network, under 9 GiB, everything in the test folder on /data (MDL_WORK, MDL_RUNS), as many_tasks/final/checks/short_run.sh.
#   many   mdlarc_neo_many_run.sh, 3 epochs: makes the checkpoint of epoch 2 to begin from, on the card, with all data        lists  mdlarc_neo_lists_run.sh from there to epoch 5, with the evaluation (HALF=1|0)
# Stops what it started itself after <MOST> seconds, by the pid the launcher wrote.
B=$(cd "$(dirname "$0")/.." && pwd); T=/data/minjun_dev/toy-NEO/closed_steps_test/small; C=$(cd $B/../../many_tasks/final/checks && pwd); MANY=neo_on_arc_base_spliced_off_bank_all6_many_s42; SCRIPTS=/home/minjun_dev/toy-NEO/scripts/arc/external
export MDL_WORK=$T/work MDL_RUNS=$T/runs VIEWS=2 BESIDE=1 NEED=12 HOLD=0 LIMIT_GIB=9 PYTHONPATH=$C/limit NUMBA_CACHE_DIR=$B/scratch/numba OMP_NUM_THREADS=4; mkdir -p $MDL_WORK $MDL_RUNS
export OVER='{"d_model": 96, "n_heads": 4, "d_ff": 384, "n_layers": 4, "loop_start_layer": 1, "loop_end_layer": 3, "num_task_embedding_latents": 8, "rolling_checkpoint_every": 1, "kept_checkpoint_every": 1}'
case $1 in
  many) N=$MANY; $SCRIPTS/mdlarc_neo_many_run.sh $N 2 3 || exit 1;;
  lists) N=${MANY/_s42/_lists_from200_s42}; START=$MDL_RUNS/${MANY//_/-}-d384-e3/pretrain/tiny.epoch02.pt EPOCHS=5 $B/mdlarc_neo_lists_run.sh $N 2 || exit 1;;
  *) sed -n 2,4p "$0"; exit 1;;
esac
read BACK P < $MDL_RUNS/$N.pids; t=$SECONDS; while kill -0 $BACK 2> /dev/null; do sleep 2; [ $((SECONDS - t)) -lt ${MOST:-660} ] || { echo "stopped after ${MOST:-660} s"; for p in $(pgrep -P $BACK) $BACK; do kill $p; done; sleep 5; break; }; done
L=$MDL_RUNS/$N.log; grep "^MDLARC_NEO_LISTS\|^Two\|^Resuming\|^epoch=[0-9]* lr\|^more \|^lists \|^epoch_stats\|^Official\|^With lists\|Traceback\|Error" $L | cut -c1-420; ls -la $MDL_RUNS/*/pretrain | cut -c20-
