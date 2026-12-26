#!/bin/bash
# short_run.sh     card 2 alone, under its lock. The launcher as a real start uses it, with a tiny network, 3 epochs and 2 views: stopped after 2 epochs by its literal pid, gone on with the go-on script, which holds 12 GiB from its start as in the README, down to the score.
B=$(cd "$(dirname "$0")/.." && pwd); T=/data/minjun_dev/toy-NEO/many_best_test/short; N=neo_on_arc_rearc_bank_all6_many_s42; exec 9> $B/../closed_steps/build/gpu2.lock; flock 9
say() { TZ=Asia/Seoul date "+%H:%M:%S $*"; }; say "lock taken"; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader | sed -n 3p
mkdir -p $T/work $T/runs $T/numba; export MDL_WORK=$T/work MDL_RUNS=$T/runs VIEWS=2 BESIDE=1 NEED=24 HOLD=${HOLD:-0} LIMIT_GIB=20 PYTHONPATH=$B/../many_tasks/final/checks/limit NUMBA_CACHE_DIR=$T/numba OMP_NUM_THREADS=4
export OVER='{"d_model": 96, "n_heads": 4, "d_ff": 384, "n_layers": 4, "loop_start_layer": 1, "loop_end_layer": 3, "num_task_embedding_latents": 8, "rolling_checkpoint_every": 1, "kept_checkpoint_every": 0}'
nice -n 10 $B/mdlarc_neo_many_best_run.sh $N 2 3 || exit 1; L=$T/runs/$N.log
read BACK P < $T/runs/$N.pids; until grep -q "^epoch_stats epoch=2 " $L; do kill -0 $BACK 2> /dev/null || { say "ended before epoch 2"; tail -20 $L; exit 1; }; sleep 1; done; sleep 4
ps -o pid,args -p $P | tail -1 | cut -c1-160; kill $P; while kill -0 $BACK 2> /dev/null; do sleep 1; done; say "stopped, pid $P"; ls -la $T/runs/*/pretrain; sleep 12
unset OVER LIMIT_GIB; RESERVE_GIB=12 PYTHONPATH=/home/minjun_dev/toy-NEO/scripts/arc/external/reserve nice -n 10 bash $B/tests/go_on_copy.sh $N 2 || exit 1; sleep 5; G=$(pgrep -u $(id -u) -f "launch_run.py --config specs/neo/$N.again.json" | head -1); say "gone on as $G"; for i in $(seq 60); do grep -q "^reserved" $L && break; sleep 1; done; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep "^$(pgrep -P $G | head -1),"; while kill -0 $G 2> /dev/null; do sleep 2; done; say "ended"
grep "^reserved\|^nothing could\|^Further\|^epoch=[0-9]* lr\|^more \|^bank \|^codebook_more\|^epoch_stats\|^== goes\|^Resuming\|^Top-2\|^Official\|Traceback\|Error" $L | cut -c1-400
