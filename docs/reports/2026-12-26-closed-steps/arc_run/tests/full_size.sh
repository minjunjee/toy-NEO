#!/bin/bash
# full_size.sh <label> <last epoch> [NAME=value ...]     (g) and the living together: the real launcher with the real network, data and start, in /data/.../closed_steps_test/<label>, on card 2 behind gpu2.lock, at most 19.5 minutes; stopped by the pid the launcher
# wrote. Beside other jobs on the card, if 66 GiB are free; never more than 72 GiB. The run's own list_tasks.py gets the measuring lines of measure.py (figures of every update -> out/updates_<label>.jsonl), the log -> out/full_<label>.log; beside.py reads both.
#   ./full_size.sh cut015 203 CUT=0.15        ./full_size.sh whole 202 HALF=0        a checkpoint is written every epoch. GO_ON=1: goes on from the newest one, with the text of mdlarc_neo_go_on.sh on the test folder
B=$(cd "$(dirname "$0")/.." && pwd); [[ $# -ge 2 && $1 =~ ^[a-z0-9_]+$ ]] || { sed -n 2,5p "$0"; exit 1; }
label=$1; last=$2; shift 2; for v in "$@"; do export "$v"; done; O=$B/tests/out; T=/data/minjun_dev/toy-NEO/closed_steps_test/$label; N=neo_on_arc_base_spliced_off_bank_all6_many_lists_from200_s42; U=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9
exec 9>> $B/gpu2.lock; flock 9; free() { nvidia-smi --id=$U --query-gpu=memory.free --format=csv,noheader,nounits; }
for i in $(seq 30); do [ $(free) -ge 67600 ] && break; sleep 10; done; [ $(free) -ge 67600 ] || { echo "only $(free) MiB free on card 2"; exit 1; }
t=$SECONDS; echo "== $label starts $(TZ=Asia/Seoul date '+%F %T') $*"; export BESIDE=1 MDL_WORK=$T/work MDL_RUNS=$T/runs OVER='{"rolling_checkpoint_every": 1}'; mkdir -p $MDL_WORK $MDL_RUNS; L=$MDL_RUNS/$N.log; F=$MDL_WORK/$N/src/list_tasks.py; from=0
if [ -n "$GO_ON" ]; then
  from=$(wc -l < $L); X=/home/minjun_dev/toy-NEO/scripts/arc/external; sed "s#^E=.*#E=/data/minjun_dev/toy-NEO/arc/external; R=$MDL_RUNS; W=$MDL_WORK/\$1; S=\$W/specs/neo/\$1; PY=\$E/venv_mdl211/bin/python#" $X/mdlarc_neo_go_on.sh > $T/go_on.sh; chmod +x $T/go_on.sh
  RESERVE_GIB=55 PYTHONPATH=$X/reserve $T/go_on.sh $N 2 9>&- || exit 1; BACK=$(pgrep -u "$(id -u)" -f "launch_run.py --config specs/neo/$N.again.json" | while read p; do [ "$(readlink /proc/$p/cwd)" = "$MDL_WORK/$N" ] && echo $p; done | head -1)
  for i in $(seq 60); do P=$(pgrep -P $BACK | while read c; do tr '\0' ' ' < /proc/$c/cmdline | grep -q -- "--train-stage" && echo $c; done | head -1); [ -n "$P" ] && break; sleep 2; done
else
  ( until [ -f $L ]; do sleep 0.2; done; sed "s#@OUT@#$O/updates_$label.jsonl#" $B/tests/measure.py > $T/measure.py; chmod u+w $F; n=$(grep -n '^if __name__ == "__main__":' $F | tail -1 | cut -d: -f1); { head -n $((n - 1)) $F; cat $T/measure.py; tail -n +$n $F; } > $F.new && mv $F.new $F ) 9>&- &
  rm -f $O/updates_$label.jsonl; $B/mdlarc_neo_lists_run.sh $N 2 9>&- || exit 1; read BACK P < $MDL_RUNS/$N.pids
fi
echo "pids $BACK $P"; until tail -n +$((from + 1)) $L | grep -q "^epoch_stats epoch=$last " || ! kill -0 $BACK 2> /dev/null || [ $((SECONDS - t)) -gt 1165 ]; do sleep 2; done
[ -n "$GO_ON" ] || sleep 0; echo "== after $((SECONDS - t)) s"; ps -o pid,etime,args -p $P | cut -c1-170; sleep 3; kill $P 2> /dev/null; for i in $(seq 30); do kill -0 $BACK 2> /dev/null || break; sleep 1; done; cp $L $O/full_$label.log
tail -n +$((from + 1)) $L | grep "^MDLARC_NEO_LISTS\|^Two\|^Resuming\|^reserved\|^epoch=[0-9]* lr\|^more \|^lists \|^epoch_stats\|Error" | cut -c1-640; echo "== $label ends $(TZ=Asia/Seoul date '+%F %T')"
