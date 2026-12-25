#!/bin/bash
# one process at a time: script, run, arguments, checkpoint
cd "$(dirname "$0")"
while read -r S R A C; do
  for TRY in 1 2 3 4 5 6 7 8; do CKPT=${C:-tiny.pt} ./run.sh $R $S $A && break; echo "again in a minute: $S $R"; sleep 60; done
done <<'L'
recolour.py neo_on_arc_base_s42 -
decode.py neo_on_arc_base_vectors_s42 4
recolour.py neo_on_arc_rearc_s42 -
decode.py neo_on_arc_rearc_s42 4
decode.py neo_once_rearc 4
recolour.py neo_on_arc_base_s42 - tiny.epoch050.pt
recolour.py neo_on_arc_base_s42 - tiny.epoch100.pt
recolour.py neo_on_arc_base_vectors_s42 -
recolour.py neo_on_arc_base_s43 -
recolour.py neo_on_arc_base_all6_s42 -
decode.py neo_on_arc_base_s43 4
decode.py neo_on_arc_base_vectors_s43 4
decode.py neo_on_arc_base_all6_s42 4
L
