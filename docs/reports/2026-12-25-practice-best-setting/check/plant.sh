#!/bin/bash
# plant.sh <name> <file> <old text> <new text> <tests: any of t l>: a copy of their tree with one fault; do their own tests notice?  t = the repository's train check with their patch, l = loader_check.py on one epoch, m = loss_check.py
S=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/lists_best; C=$S/check_tree; T=$S/tree; P=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python; F=$C/tmp/fault/$1; rm -rf $F; mkdir -p $F/src
ln -s $T/mdlARC_neo_bank_beside/src/* $F/src/; rm -rf $F/src/__pycache__ $F/src/$2; $P - "$T/mdlARC_neo_bank_beside/src/$2" "$F/src/$2" "$3" "$4" <<'Y' || exit 1
import sys; a, b, old, new = sys.argv[1:]; s = open(a).read(); assert s.count(old) == 1, (s.count(old), old); open(b, "w").write(s.replace(old, new))
Y
export PYTHONDONTWRITEBYTECODE=1
case $5 in *t*) ( export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8 MDLARC_NEO_PROGRAM_READ=all MDLARC_NEO_BANK=2 MDLARC_NEO_BANK_WEIGHT=0.5
  $C/gpu.sh timeout 900 $P -I $T/train_check.py $F rearc $F/out > $C/log/plant-$1-train.txt 2>&1; echo "$1 | train check exit $? | $(tail -n 1 $C/log/plant-$1-train.txt | cut -c1-160)" ) ;; esac
case $5 in *l*) timeout 1200 $P -B $T/loader_check.py $F/src 8 $F/loader.json 1 > $C/log/plant-$1-loader.txt 2>&1; echo "$1 | loader check exit $? | $(tail -n 1 $C/log/plant-$1-loader.txt | cut -c1-900)" ;; esac
rm -rf $F
