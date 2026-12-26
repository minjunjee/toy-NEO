#!/bin/bash
# whole_way.sh <folder with work/<run> and runs/<run>-d384-e*/pretrain/tiny.pt> <run> <views of the ordinary evaluation> [views of the search, 8] [seconds at most, 860]     the search inside the real evaluation of a run: launch_run.py --eval-stage final, as the training's
# end calls it, with this folder's evaluate.py and list_search.py. Then: are all first attempts the same, are both scores there, and does mdl_paired.py read both submissions by their names? Only for test folders: the run's own evals are written anew.
[[ $# -ge 3 && $1 = /data/minjun_dev/toy-NEO/closed_steps_test/* ]] || { sed -n 2,4p "$0"; exit 1; }
B=$(cd "$(dirname "$0")/.." && pwd); O=$1; R=$2; W=$O/work/$R; unset ${!MDLARC_NEO_@}; J=$W/specs/neo/$R.whole_way.json
[ -L $W/src ] || cp $B/tree/src/{evaluate,list_search}.py $W/src/; rm -rf $W/runs
python3 - $W/specs/neo/$R.json $J $3 <<'P'
import json, sys; f, j, v = sys.argv[1:]; s = json.load(open(f)); s["eval_defaults"]["max_augments"] = int(v); [e.pop("max_augments", None) for e in s["evals"].values()]; json.dump(s, open(j, "w")); print("evaluation", s["evals"], s["eval_defaults"])
P
while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $W/specs/neo/$R.environment.json)
export MDLARC_NEO_LISTS_VIEWS=${4:-8} MDLARC_RUNS_DIR=$O/runs LIMIT_GIB=${LIMIT_GIB:-9} PYTHONPATH=$(cd $B/../../many_tasks/final/checks/limit && pwd) NUMBA_CACHE_DIR=$B/tests/out/numba OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1; PY="/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"; L=$O/runs/$R.whole_way.log
export CUDA_VISIBLE_DEVICES=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 MOST=${5:-860}; cd $W; flock $B/gpu2.lock bash -c 'nvidia-smi --id=$CUDA_VISIBLE_DEVICES --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader; F=$(nvidia-smi --id=$CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader,nounits); [ $F -ge $((LIMIT_GIB * 1024 + 4000)) ] || { echo "too little free"; exit 1; }; S=$(date +%s); timeout $MOST nice -n 5 "$@"; echo "card 2: exit $?, $(($(date +%s) - S)) s"' x $PY launch_run.py --config $J --eval-stage final > $L 2>&1
grep "^Top-2\|^lists\|^With lists\|^The search\|^Official\|^Finished \|^card\|Error\|ercentage\|^Evaluation" $L | cut -c1-400; find $W/runs -name "*.json" | sed "s#$W/##"
$PY - $W/runs/*/evals <<'P'
import json, sys; from pathlib import Path; E = Path(sys.argv[1]); a, b = (json.loads((E / n / "submission.json").read_text()) for n in ("final", "final_with_lists")); L = json.loads((E / "final_with_lists/lists.json").read_text())
first = all(x["attempt_1"] == y["attempt_1"] for t in a for x, y in zip(a[t], b[t])); moved = [(t, i) for t in a for i, (x, y) in enumerate(zip(a[t], b[t])) if x != y]; said = [(m["task"], m["test"]) for m in L["second_attempts"] if not m["was_there_already"]]
print(f"same tasks {set(a) == set(b)}, all first attempts the same {first}, second attempts that differ {len(moved)}, as lists.json says {moved == said}, search {L['seconds']} s, {L['searched']} tasks")
sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc"); import mdl_paired as P; P.WORK = E.parents[3]; r = E.parents[2].name
for n in ("final", "final_with_lists"): sys.argv = ["mdl_paired.py", r, "--evaluation", n]; P.main()
P
