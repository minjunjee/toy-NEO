#!/bin/bash
# all card jobs one after another, each its own turn at the lock of card 3
C=$(cd "$(dirname "$0")" && pwd); cd $C; S=$C/same_world; X=$C/changed_world
DP="--k 2 --loops 4 --book 512 --apart 1 --batch 112 --muon 0.01 --pairup 0.1 --steps 9000 --rounds 3 --arm marks --ink 1 --tries 6 --cand_every 2 --tries_from 0.1 --bits 2 --enough 4 --split 1 --cand_until 0.95 --dream 0.1 --dream_from 4000"
while kill -0 $1 2>/dev/null; do sleep 2; done
W=$S ./gpu.sh 3 "$($S/arms.sh E 4 E_s4)" "$($S/arms.sh E 5 E_s5)" > logs/slot2.txt 2>&1
echo "$(TZ=Asia/Seoul date '+%T') slot 2 over" >> logs/queue.txt
# D+ in the first world and A in the changed one have different folders: two calls inside one turn are not possible with gpu.sh, so both start from the folder above
W=$C ./gpu.sh 3 "same_world/train.py --mem 4.4 --name Dplus_s3 --seed 3 $DP" "changed_world/train.py --mem 4.4 $($X/arms.sh A 11 A_s11) --rounds 3" > logs/slot3.txt 2>&1
echo "$(TZ=Asia/Seoul date '+%T') slot 3 over" >> logs/queue.txt
