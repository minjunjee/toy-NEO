#!/bin/bash
cd "$(dirname "$0")"
for R in neo_on_arc_base_s42 neo_on_arc_base_vectors_s42 neo_on_arc_rearc_s42 neo_once_rearc neo_on_arc_base_s43 neo_on_arc_base_vectors_s43 neo_on_arc_base_all6_s42; do
  for TRY in 1 2 3 4 5 6; do ./run.sh $R decode.py 8 && break; sleep 60; done
done
