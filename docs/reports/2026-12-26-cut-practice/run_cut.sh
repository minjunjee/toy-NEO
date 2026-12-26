#!/bin/bash
# run_cut.sh <name> <GPU 0-3>      name: neo_on_arc_rearc_cutbank_all6_s<seed>
# The best setting (neo_on_arc_rearc_bank_all6_s42) with one difference, the practice beside every batch: 12 questions in place of 8, about the 51 operations of src/cut_list.json (made by a program) in place of our 27 kinds.
# ONLY_FILES=1 makes the files and starts nothing. MDL_WORK, MDL_RUNS: other folders, for a test (tests/trial.sh). EVERY=1: a checkpoint is kept after every epoch, also for a test. QUESTIONS=11: fewer questions a batch, only if the memory does not suffice; it then stands in the run's environment file.
# Stop: the literal process ids stand in runs_mdlarc/<name>.pids and are printed at the start.
set -e; unset ${!MDLARC_NEO_@}
[[ $1 =~ ^neo_on_arc_rearc_cutbank_all6_s([0-9]+)$ && $2 =~ ^[0-3]$ ]] || { sed -n 2,6p "$0"; exit 1; }; SEED=${1##*_s}
PACK=$(cd "$(dirname "$0")" && pwd); SCRIPTS=$(cd "$PACK/../../../scripts/arc/external" && pwd)
E=/data/minjun_dev/toy-NEO/arc/external; M=${MDL_WORK:-$E/mdl_work}; R=${MDL_RUNS:-/data/minjun_dev/toy-NEO/runs_mdlarc}; PY=$E/venv_mdl211/bin/python; LIKE=neo_on_arc_rearc_bank_all6_s42; L=$E/mdl_work/$LIKE; NAME=$1; W=$M/$NAME
HERE=$SCRIPTS; . $SCRIPTS/mdlarc_neo_held.sh
[ ! -e $W ] && [ ! -e $R/$NAME.log ] && [ ! -e $R/${NAME//_/-}-d384-e330 ] || { echo "$NAME exists"; exit 1; }
[ -n "$ONLY_FILES" ] || room $2 57 || exit 1
mkdir -p $W $R; rsync -a --exclude runs --exclude assets --exclude __pycache__ $L/ $W/; rm -rf $W/specs/neo; mkdir -p $W/specs/neo $W/assets
cp $PACK/src/pieces.npz $PACK/src/cut_list.json $PACK/src/bank_practice.py $W/src/
for f in challenges.json solutions.json; do cp $L/assets/$f $W/assets/; done; ln -s $(readlink -f $L/assets/rearc_challenges.json) $W/assets/rearc_challenges.json
diff -rq $L/src $W/src | grep -v __pycache__ || true
python3 - $L/specs/neo/$LIKE $W/specs/neo/$NAME $NAME $SEED ${QUESTIONS:-12} ${EVERY:-0} <<'P'
import json, sys
s = json.load(open(sys.argv[1] + ".json")); e = json.load(open(sys.argv[1] + ".environment.json")); s["run_name"] = sys.argv[3].replace("_", "-") + "-d384-e330"; s["defaults"]["seed"] = int(sys.argv[4]); e["MDLARC_NEO_BANK"] = sys.argv[5]
if int(sys.argv[6]): s["defaults"]["kept_checkpoint_every"] = s["defaults"]["rolling_checkpoint_every"] = int(sys.argv[6])
json.dump(s, open(sys.argv[2] + ".json", "w"), indent=2); json.dump(e, open(sys.argv[2] + ".environment.json", "w"), indent=1)
P
[ -z "$ONLY_FILES" ] || { echo "files made in $W, nothing started"; exit 0; }
while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $W/specs/neo/$NAME.environment.json)
reserve 46
cd $W; MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} nohup $PY launch_run.py --config specs/neo/$NAME.json > $R/$NAME.log 2>&1 &
pids $! $NAME
