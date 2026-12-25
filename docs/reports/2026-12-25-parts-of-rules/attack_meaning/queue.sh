#!/bin/bash
cd /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/attack_meaning; export PYTHONHASHSEED=0 OMP_NUM_THREADS=4
while kill -0 $1 2>/dev/null; do sleep 3; done
PY="timeout 1500 nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"
$PY meaning.py /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/design/out/long_list.pt out/meaning_codes.json fixed,colour,between,arc,closed > out/meaning_codes.log 2>&1; echo "codes $?"
BOOK=none $PY meaning.py out/list_vectors.pt out/meaning_vectors.json fixed,between,arc,closed > out/meaning_vectors.log 2>&1; echo "vectors $?"
