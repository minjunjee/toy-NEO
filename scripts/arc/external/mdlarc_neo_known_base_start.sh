#!/bin/bash
# mdlarc_neo_known_base_start.sh <run> <GPUs to try, e.g. "3" or "0 3"> <known|new> [epochs]     waits for room and starts mdlarc_neo_known_base_run.sh; its switches in the environment (BATCH, KEPT, BESIDE, HOLD)
# known: waits until one of the cards has 62000 MiB free (ROOM=<MiB> for another number) and no other training on it, starts the run, looks at it after 7 minutes
# new:   the same, but first waits until <run> has its last network and neither its training nor its evaluation runs any more
# Gives up after WAIT seconds (default 43200, twelve hours). Starts nothing twice: the launcher refuses a run that exists. Stop the waiting with kill <pid of this script>; the training has a pid of its own, printed below.
H=$(cd "$(dirname "$0")" && pwd); E=/data/minjun_dev/toy-NEO/arc/external; M=${MDL_WORK:-$E/mdl_work}; R=${MDL_RUNS:-/data/minjun_dev/toy-NEO/runs_mdlarc}
run=$1 cards=$2 what=$3 epochs=$4; [[ $cards =~ ^[0-3](\ [0-3])*$ && $what =~ ^(known|new)$ ]] || { sed -n 2,5p "$0"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31); g=
made=$run; [ $what = known ] || { made=${run}_learned_replayed; [ "${KEPT:-1}" = 1 ] || made=${made}_free; }
[ -d $M/$made ] && { echo "$M/$made exists"; exit 1; }
runs() { local p; for p in $(pgrep -u "$(id -u)" -f "launch_run.py --config"); do tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | grep -q "specs/neo/$1.json$" && return 0; done; return 1; }
held() { local p; for p in $(pgrep -u "$(id -u)" -f "launch_run.py --config"); do grep -qz "^CUDA_VISIBLE_DEVICES=${U[$1]}" /proc/$p/environ 2>/dev/null && return 0; done; return 1; }          # by another training, which the launcher refuses
network() { ls $R/${run//_/-}-d384-e*/pretrain/tiny.pt > /dev/null 2>&1; }
end=$(($(date +%s) + ${WAIT:-43200})); echo "$(TZ=Asia/Seoul date '+%d %b %H:%M') waiting for $made, pid of the waiting $$"
while [ $(date +%s) -lt $end ]; do
  if [ $what = known ] || { network && ! runs $run; }; then
    for c in $cards; do f=$(nvidia-smi -i ${U[$c]} --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge ${ROOM:-62000} ] && { [ -n "$BESIDE" ] || ! held $c; } && { g=$c; break 2; }; done
  elif [ -f $R/$run.log ] && ! network && ! runs $run; then sleep 60; network || runs $run || { echo "$run ended without a last network, see $R/$run.log"; exit 1; }; fi
  sleep 3
done
[ -n "$g" ] || { echo "$(TZ=Asia/Seoul date '+%d %b %H:%M') no room on $cards"; exit 1; }
bash $H/mdlarc_neo_known_base_run.sh $run $g $what $epochs || exit 1
TZ=Asia/Seoul date; sleep ${LOOK:-420}
grep "Traceback\|OutOfMemory" $R/$made.log | head -2; grep "^epoch_stats" $R/$made.log | tail -1; tail -1 $R/$made.log | cut -c1-200; TZ=Asia/Seoul date
