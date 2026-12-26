#!/bin/bash
# after both seeds of H in the first world: the same recipe in the world with 70% private choices, 2.35 times as many updates, so that a common rule is met as often
cd /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/closed_steps/after_gate; until [ -f small/out/H_s1.done ] && [ -f small/out/H_s2.done ]; do sleep 15; done
U=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
for s in 1 2; do small70/turns.sh $U H70_s$s $s --steps 21150 --dream_from 9400 > small70/logs/turns_$s.txt 2>&1 & done; wait; echo over
