#!/bin/bash
# mdlarc_neo_joined_make.sh [processes]
# What the runs of mdlarc_neo_joined_run.sh need, on the CPU: the changed model code beside the one it is a copy of, the parts of the programs, the training files, the stream, the
# stream that comes again, the test families, and all of it as arrays. The form rearc can start once the files of "assets" are there, the others after "pack". Started again it goes on
# where it was stopped.
set -e
E=/data/minjun_dev/toy-NEO/arc/external; J=${JOINED:-/data/minjun_dev/toy-NEO/arc/joined}; N=docs/reports/neo-on-arc; cd /home/minjun_dev/toy-NEO
step() { echo "== $1 $(TZ=Asia/Seoul date +%H:%M)"; $E/venv_mdl211/bin/python scripts/arc/joined_tasks.py "$@" --out $J --procs $P; }
P=${1:-110}
C=$E/mdlARC_neo_joined
if [ ! -d $C ]; then                                                            # under another name until the patch is in, so that a copy half made is not taken for the whole
  echo "== model $(TZ=Asia/Seoul date +%H:%M)"; mkdir -p $C.new
  rsync -a --delete --exclude runs --exclude assets --exclude __pycache__ $E/mdlARC_neo_spliced/ $C.new/
  patch -d $C.new -p1 < scripts/arc/external/mdlarc_neo_joined.patch; mv $C.new $C
fi
step parts --table $N/joined-parts.json
step assets
step make
step again
step test --evaluation-parts $N/evaluation-tasks-of-two-parts.json
step pack
echo "done $(TZ=Asia/Seoul date +%H:%M)"
