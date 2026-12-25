#!/bin/bash
# after the first chain: the finished run in the middle of its training. How well were its 22 kinds carried out after 4,700 and 9,300 questions a kind?
cd $(dirname $0); while [ ! -f out/free.done ]; do sleep 3; done
for c in 050 100; do CKPT=tiny.epoch$c.pt timeout 900 nice -n 10 lists/run.sh neo_on_arc_base_spliced_off_bank_all6_s42 2 measure_operations.py 40 --out $PWD/out/e$c > out/e$c.log 2>&1; echo "e$c $? $(date +%T)"; done
