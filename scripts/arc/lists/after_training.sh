#!/bin/bash
# after_training.sh <run> <GPU 0-3> <22 kinds> [known tasks] [new tasks]     waits until a run has ended, measures its conditions and says by its exit whether they hold, so that the next start can stand behind &&
# The three numbers are the least per cent that is wanted; a condition without a number is not measured:
#   22 kinds      measure_operations.py          one fixed program a kind, on new grids
#   known tasks   reference.py                   new grids of the known tasks
#   new tasks     operations_on_new_tasks.py     the same programs as in the first, on grids of the evaluation tasks' demonstrations; the answers are made by our own operations
# Ended means: its last network is there and neither its training nor its evaluation runs. It measures one after another and asks run.sh again every five minutes while the card has less than 8 GiB free.
# Exit 0: all hold. 1: one does not, or the run broke off. Nothing is started or stopped here. MANY=<questions a kind> (40), OUT=<folder of the results> as in exam.sh, WAIT=<seconds> (86400).
[[ $# -ge 3 && $2 =~ ^[0-3]$ ]] || { sed -n 2,8p "$0"; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); R=/data/minjun_dev/toy-NEO/runs_mdlarc; O=${OUT:-$H/../../../docs/reports/neo-on-arc}; mkdir -p "$O"; run=$1 card=$2; shift 2
S=/data/minjun_dev/toy-NEO/arc/external/mdl_work/$run/specs/neo/$run.json; [ -f $S ] || { echo "no $S"; exit 1; }
N=$R/$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["run_name"])' $S)/pretrain/tiny.pt
say() { echo "$(TZ=Asia/Seoul date '+%d %b %H:%M') $*"; }
runs() { local p; for p in $(pgrep -u "$(id -u)" -f "launch_run.py --config"); do tr '\0' '\n' < /proc/$p/cmdline 2> /dev/null | grep -qE "(^|/)specs/neo/$run\.json$" && return 0; done; return 1; }
end=$(($(date +%s) + ${WAIT:-86400})); say "waiting for the end of $run, pid of the waiting $$"
while runs || [ ! -f $N ]; do
  runs || { sleep 60; runs || [ -f $N ] || { say "$run does not run and has no last network"; exit 1; }; }
  [ $(date +%s) -lt $end ] || { say "$run has not ended in time"; exit 1; }; sleep 30
done
say "$run has ended"; bad=0; tools=(measure_operations.py reference.py operations_on_new_tasks.py); files=(operations reference operations_on_new_tasks)
for i in 0 1 2; do
  want=${@:$((i + 1)):1}; [ -n "$want" ] || continue; f=$O/${files[$i]}-$run.json
  until [ $(($(date +%s))) -ge $end ] || { said=$("$H/run.sh" $run $card ${tools[$i]} $([ $i = 1 ] || echo ${MANY:-40}) --out "$O" 2>&1); [[ $said != *"this needs 8"* ]]; }; do say "${said##*$'\n'}"; sleep 300; done
  [ -f "$f" ] && [ "$f" -nt "$N" ] || { say "${tools[$i]} wrote no result:"; tail -5 <<< "$said"; exit 1; }
  python3 - "$f" $want ${tools[$i]} <<'PY' || bad=1
import json, sys
d = json.load(open(sys.argv[1])); r = (d["reads itself"] if "reads itself" in d else d["practised kinds"]["its own fixed program"]); want = float(sys.argv[2])
print(f"  {sys.argv[3]}: {r['right']}% right on {r['n']} questions, {want:g} wanted: {'holds' if r['right'] >= want else 'DOES NOT HOLD'}"); sys.exit(r["right"] < want)
PY
done
[ $bad = 0 ] && say "$run: all conditions hold" || say "$run: a condition does not hold, so nothing behind this is started"; exit $bad
