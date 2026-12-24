#!/bin/bash
# mdlarc_neo_joined_make.sh [processes]
# The data of the runs of mdlarc_neo_joined_run.sh, on the CPU: the parts of the programs, the training files, the stream, the stream that comes again, the test families, and all of it
# as arrays. The form rearc can start once the files of "assets" are there, the others after "pack". Started again it goes on where it was stopped.
set -e
J=${JOINED:-/data/minjun_dev/toy-NEO/arc/joined}; N=docs/reports/neo-on-arc; cd /home/minjun_dev/toy-NEO
step() { echo "== $1 $(TZ=Asia/Seoul date +%H:%M)"; /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python scripts/arc/joined_tasks.py "$@" --out $J --procs $P; }
P=${1:-96}
step parts --library $N/joined-library.json
step assets
step make
step again
step test --evaluation-parts $N/evaluation-tasks-of-two-parts.json
step pack
echo "done $(TZ=Asia/Seoul date +%H:%M)"
