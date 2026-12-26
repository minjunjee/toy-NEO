#!/bin/bash
# arm A, new seed 4, alone, only if it still fits into the 120 card minutes
C=$(cd "$(dirname "$0")" && pwd); cd $C; S=$C/same_world
used() { cat logs/gpu_time*.txt same_world/logs/gpu_time.txt changed_world/logs/gpu_time.txt 2>/dev/null | awk '{s+=$(NF-1)} END{print int(s/60)}'; }
while kill -0 $1 2>/dev/null; do sleep 2; done
if [ $(used) -le 110 ]; then W=$S ./gpu.sh 3 "$($S/arms.sh A 4 A_s4) --rounds 2 --limit $(( (119 - $(used)) * 60 - 20 ))" > logs/slotA.txt 2>&1; echo "$(TZ=Asia/Seoul date '+%T') A over; card minutes so far $(used)" >> logs/queue.txt; else echo "no time left for A" >> logs/queue.txt; fi
