#!/bin/bash
# plant.sh <name> <file> <old text> <new text> <t: training check, l: loader check>: a copy of the tree with one fault; do the tests notice it?
cd "$(dirname "$0")"; . ./env.sh; F=$(dirname "$PWD"); T=$F/tree/mdlARC_neo_bank_beside/src; D=$F/tmp/fault-$1; rm -rf $D; mkdir -p $D/src
ln -s $T/* $D/src/; rm -rf $D/src/__pycache__ $D/src/$2; $P - "$T/$2" "$D/src/$2" "$3" "$4" <<'X' || exit 1
import sys; a, b, old, new = sys.argv[1:]; s = open(a).read(); assert s.count(old) == 1, (s.count(old), old); open(b, "w").write(s.replace(old, new))
X
export PYTHONDONTWRITEBYTECODE=1
case $5 in t) MDLARC_NEO_BANK=2 MDLARC_NEO_BANK_WEIGHT=0.5 ./gpu.sh timeout 900 $P -I train_check.py $D rearc $D/out > $F/log/plant-$1.txt 2>&1 ;; l) timeout 1200 $P -B loader_check.py $D/src 8 $D/loader.json 1 > $F/log/plant-$1.txt 2>&1 ;; esac
echo "$1 | $([ $? = 0 ] && echo NOT NOTICED || echo noticed) | $(grep -v '^ ' $F/log/plant-$1.txt | tail -n 1 | cut -c1-200)"; rm -rf $D
