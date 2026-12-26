#!/bin/bash
# many_try.sh      marks/many.sh on the made-up run of watch_try.sh (epoch 250) beside MANY's own epoch 250, with a private copy of MANY's marks (tests/out/marks_many: WORK and RUNS from MDL_WORK and MDL_RUNS), so that nothing is written into marks_many
cd "$(dirname "$0")/.."; B=$PWD; T=/data/minjun_dev/toy-NEO/closed_steps_test; export MDL_WORK=$T/marks_work MDL_RUNS=$T/marks_runs MARKS_MANY=$B/tests/out/marks_many; marks/many.sh neo_on_arc_base_spliced_off_bank_all6_many_lists_from200_xgate_s42 2 250
