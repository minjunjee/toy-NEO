#!/bin/bash
# goes on where queue.sh ended; every call is its own turn at the lock; runs already finished return at once; stops when the card minutes of this folder pass the budget
C=$(cd "$(dirname "$0")" && pwd); cd $C; S=$C/same_world; X=$C/changed_world
DP=$($S/arms.sh D+ 2 Dplus_s2)
used() { cat logs/gpu_time*.txt same_world/logs/gpu_time.txt changed_world/logs/gpu_time.txt 2>/dev/null | awk '{s+=$(NF-1)} END{print int(s/60)}'; }
note() { echo "$(TZ=Asia/Seoul date '+%T') $1; card minutes so far $(used)" >> logs/queue.txt; }
while kill -0 $1 2>/dev/null; do sleep 2; done
note "slots 2 and 3 over"
for j in 3a 3b 3c; do
  [ -f same_world/out/Dplus_s2.done ] && [ -f changed_world/out/A_s11.done ] && break
  W=$C ./gpu.sh 3 "same_world/train.py --mem 4.4 $DP --rounds 3" "changed_world/train.py --mem 4.4 $($X/arms.sh A 11 A_s11) --rounds 3" > logs/slot$j.txt 2>&1; note "slot $j over"
done
for j in 4 5 6; do
  [ -f changed_world/out/E_s11.done ] && [ -f changed_world/out/Em_s12.done ] && break
  [ $(used) -ge 118 ] && { note "budget reached, no more calls"; break; }
  W=$X ./gpu.sh 3 "--mem 4.4 $($X/arms.sh E 11 E_s11) --rounds 3" "--mem 4.4 $($X/arms.sh Em 12 Em_s12) --rounds 3" > logs/slot$j.txt 2>&1; note "slot $j over"
done
