#!/usr/bin/env bash
# The final number on the 400 ARC-AGI-1 evaluation tasks at 30x30: every per-task sleep result with saved scores, put together.
#   scripts/arc/final_arc30.sh [output folder]
# Each line of MEMBERS is one result: a label and its file (two halves of the tasks joined by +). A line is skipped while its
# files are not there yet, so the script can be run as results come in. The answers are picked two ways: the plain vote
# (every view one voice, every result the same total), and the scoring rule read off the line `clip2` of score_together.py
# (a view also counts for a guess it finds at most 2 behind its own favourite in log-probability). The rule was chosen on
# the even-numbered tasks (`first half`) and is checked on the others (`second half`).
set -u
cd "$(dirname "$0")/../.."
OUT=${1:-runs/final_arc30}
mkdir -p "$OUT"
C2=runs/arc30_refine3_given_moved_more2_s0/sleep
C1=runs/arc30_refine3_given_moved_more_s0/sleep
C0=runs/arc30_refine3_given_moved_s0/sleep
V=runs/arc30_given_moved_from60k_s0/sleep
S1=runs/arc30_given_moved_more_s1/sleep
G=runs/arc30_given_from50k_s0/sleep
P=runs/arc30_map_from50k_s0/sleep
A=runs/arc30_colors512_s0/sleep
MEMBERS=(
  "combined, third stage=$C2/even_30k_s100_free_moved_sc.json+$C2/odd_30k_s100_free_moved_sc.json"
  "combined, second stage=$C1/even_30k_s100_free_moved_sc.json+$C1/odd_30k_s100_free_moved_sc.json"
  "combined, first stage=$C0/even_50k_s100_free_moved_sc.json+$C0/odd_50k_s100_free_moved_sc.json"
  "second seed, 40k=$S1/even_40k_s100_free_moved_sc.json+$S1/odd_40k_s100_free_moved_sc.json"
  "second seed, 20k=$S1/even_20k_s100_free_moved_sc.json+$S1/odd_20k_s100_free_moved_sc.json"
  "enlarged and shifted, 40k=$V/even_40k_s100_free_moved_sc.json+$V/odd_40k_s100_free_moved_sc.json"
  "enlarged and shifted, 30k=$V/even_30k_s100_free_moved_sc.json+$V/odd_30k_s100_free_moved_sc.json"
  "enlarged and shifted, 20k=$V/even_20k_s100_free_moved_sc.json+$V/odd_20k_s100_free_moved_sc.json"
  "enlarged and shifted, 10k=$V/even_10k_s100_free_moved_sc.json+$V/odd_10k_s100_free_moved_sc.json"
  "given codes, 40k=$G/even_40k_s100_free_sc.json+$G/odd_40k_s100_free_sc.json"
  "given codes, 20k=$G/even_20k_s100_free_sc.json+$G/odd_20k_s100_free_sc.json"
  "code with a map=$P/all400_20k_s100_sc.json"
  "first run, 50k=$A/all400_50k_s100_sc.json"
)
files=()
for member in "${MEMBERS[@]}"; do
  item=${member#*=}
  there=1
  for part in ${item//+/ }; do [ -f "$part" ] || there=0; done
  if [ $there = 1 ]; then files+=("$item"); echo "in:      ${member%%=*}"; else echo "missing: ${member%%=*}"; fi
done
.venv/bin/python scripts/arc/vote_together.py "${files[@]}" | tail -n 1 | sed 's/^/plain vote, /' | tee "$OUT/vote.txt"
.venv/bin/python scripts/arc/score_together.py "${files[@]}" --halves --out "$OUT/scored.json" 2>/dev/null | grep "together\|votes\|clip2 \|share1 \|any guess" | tee "$OUT/scored.txt"
