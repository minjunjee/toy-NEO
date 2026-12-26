#!/bin/bash
# compare_gpu.sh     behind gpu.sh: the trial and the tree on the same 24 tasks, network and weights of epoch 200, on the card in bfloat16, layers computed again to stay under 8 GiB
B=$(cd "$(dirname "$0")/.." && pwd); cd $B/tests; PY="/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B -W ignore"
for w in half whole; do SPARES=28 $PY compare_trial.py $w $B/scratch/trial_${w}_gpu.pt; done
