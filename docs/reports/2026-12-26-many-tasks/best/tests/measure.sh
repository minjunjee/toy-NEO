#!/bin/bash
# measure.sh     the measuring scripts (a copy of scripts/arc/lists, unchanged) on the checkpoint that short_run.sh left, with the pool folder taken away first, as after a finished run
B=$(cd "$(dirname "$0")/.." && pwd); N=neo_on_arc_rearc_bank_all6_many_s42; T=/data/minjun_dev/toy-NEO/many_best_test/short; PY="/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"
[ ! -d $T/work/$N/pool ] || mv $T/work/$N/pool $T/pool.away; mkdir -p $B/out/measured
for V in $(compgen -v MDLARC_NEO_); do unset $V; done; while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $T/work/$N/specs/neo/$N.environment.json)
export PYTHONDONTWRITEBYTECODE=1
for s in "check.py $N 20" "measure_operations.py $N 4" "early_gate.py $N"; do $PY $B/tests/on_tiny.py $s --out $B/out/measured > $B/out/measured/${s%%.*}.log 2>&1; echo "$s: ended with $?"; tail -3 $B/out/measured/${s%%.*}.log | cut -c1-400; done
