#!/bin/bash
# queue_neo_sizes.sh <pid of neo_on_arc_base_s42> <pid of neo_on_arc_base_vectors_s42> <pid of neo_on_arc_base_s43>
# The next runs of NEO on ARC, each behind the run whose GPU it takes (docs/reports/2026-12-23-neo-on-arc-design.md, section 5, step 3):
# two more codebook sizes, and a second seed of the control without a codebook. A run starts only when the one before it has ended by itself
# and left its score; without a score the GPU is left for a look. The ended run is measured beside the new one, on a GPU with room for both.
cd /home/minjun_dev/toy-NEO
R=${R:-/data/minjun_dev/toy-NEO/runs_mdlarc}; DO=${DO:-bash}
now() { TZ=Asia/Seoul date +%H:%M; }
after() {   # after <pid> <run before> <its program> <GPU to measure it on> <GPU of the new run> <new run> <what follows the setting in mdlarc_neo_program_run.sh>
  while kill -0 $1 2>/dev/null; do sleep ${WAIT:-30}; done
  sleep ${WAIT:-60}
  if ! grep -q "^Top-2:" $R/$2.log; then echo "$(now) $2 ended without a score; $6 not started"; return; fi
  echo "$(now) $2 has ended: $(grep "^Top-2:" $R/$2.log)"
  SOURCE=mdl_work/neo_on_arc_base_s42 $DO scripts/arc/external/mdlarc_neo_program_run.sh $6 $5 base "${@:7}"
  sleep ${WAIT:-240}
  $DO scripts/arc/external/mdlarc_neo_program_measure.sh $2 $4 $3 > $R/$2.measure.log 2>&1
  echo "$(now) $(tail -1 $R/$2.measure.log)"
}
after $1 neo_on_arc_base_s42 codes 1 1 neo_on_arc_base_k128_s42 codes 128 32 1 330 0 "" "" 42 &
after $2 neo_on_arc_base_vectors_s42 vectors 2 2 neo_on_arc_base_k2048_s42 codes 2048 32 1 330 0 "" "" 42 &
after $3 neo_on_arc_base_s43 codes 1 0 neo_on_arc_base_vectors_s43 vectors 512 32 1 330 0 "" "" 43 &
wait
echo "$(now) queue done"
