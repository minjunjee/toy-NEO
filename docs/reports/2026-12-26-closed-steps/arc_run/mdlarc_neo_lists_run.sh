#!/bin/bash
# mdlarc_neo_lists_run.sh <name> <GPU 0-3>
# The training of mdlarc_neo_many_run.sh with questions about programs of two closed steps beside every update, first "which things", then "what is done with them" (list_steps.py, list_tasks.py, mdlarc_neo_lists.patch):
#   neo_on_arc_base_spliced_off_bank_all6_many_lists_from200_s42    goes on from epoch 200 of neo_on_arc_base_spliced_off_bank_all6_many_s42 with its optimizer, rates, data order and questions; epochs 201 to 330 are run.
# That finished run is the control: nothing else differs, and mdlarc_neo_lists.py stops when it does.
# HALF=1: the first code is read from "picture -> the marked things alone"; HALF=0: from the whole shown pairs. LISTS=4000 questions an epoch, WEIGHT=0.6, CUT=0.15 (their gradient in the network is cut to this length),
# PASTE=1 (things are pasted between the steps), CELLS=196 (largest picture of a pool task, as in the gate). These are the defaults. Other values, and another epoch than 200, need _x<word> before _s<seed>, for instance
#   HALF=0 mdlarc_neo_lists_run.sh neo_on_arc_base_spliced_off_bank_all6_many_lists_from200_xwhole_s42 <GPU>        PASTE=0 mdlarc_neo_lists_run.sh neo_on_arc_base_spliced_off_bank_all6_many_lists_from200_xplain_s42 <GPU>
# For a short test: START=<checkpoint>, EPOCHS=<n>, VIEWS=2, OVER='{"d_model": 96, ...}', all with MDL_WORK=<another folder> and MDL_RUNS=<another folder>.
# Refused when the run exists, when another training holds the GPU (BESIDE=1 allows it), or when the GPU has less free than NEED. Prints the pid of the training itself and how to stop it, never by a pattern (mdlarc_neo_held.sh).
# The packed tasks are copied into the run folder (pool/, 0.6 GB), compared with the sha256 of the pool that was checked, and the tasks for the two steps are chosen from that copy (pool/lists.npz, 28 MB, 5 s) and compared likewise.
# A run that stopped goes on with mdlarc_neo_go_on.sh <name> <GPU>, with the same questions. ONLY_FILES=1 makes the files and starts nothing.
set -e
unset ${!MDLARC_NEO_@}
[[ $2 =~ ^[0-3]$ ]] || { echo "GPU 0 to 3 only"; exit 1; }
[[ $1 =~ ^neo_on_arc_base_spliced_off_bank_all6_many_lists_from([0-9]+)(_x[a-z0-9]+)?_s([0-9]+)$ ]] || { echo "the name is neo_on_arc_base_spliced_off_bank_all6_many_lists_from200[_x<word>]_s<seed>, not $1"; exit 1; }
FROM=${BASH_REMATCH[1]}; OTHER=${BASH_REMATCH[2]}; SEED=${BASH_REMATCH[3]}
HERE=$(cd "$(dirname "$0")" && pwd); E=/data/minjun_dev/toy-NEO/arc/external; M=${MDL_WORK:-$E/mdl_work}; R=${MDL_RUNS:-/data/minjun_dev/toy-NEO/runs_mdlarc}; PY=$E/venv_mdl211/bin/python; CODE=$E/mdlARC_neo_bank
LIKE=neo_on_arc_base_spliced_off_bank_all6_many_s$SEED; L=$E/mdl_work/$LIKE; NAME=$1; W=$M/$NAME; PATCH=$HERE/mdlarc_neo_lists.patch
SCRIPTS=$HERE; [ -f $SCRIPTS/mdlarc_neo_held.sh ] || SCRIPTS=/home/minjun_dev/toy-NEO/scripts/arc/external
for F in $PATCH $HERE/mdlarc_neo_lists.py $SCRIPTS/mdlarc_neo_many.patch $SCRIPTS/mdlarc_neo_many.py $SCRIPTS/mdlarc_neo_held.sh $L/specs/neo/$LIKE.json; do [ -f $F ] || { echo "no $F"; exit 1; }; done
HERE=$SCRIPTS . $SCRIPTS/mdlarc_neo_held.sh
HALF=${HALF:-1}; LISTS=${LISTS:-4000}; WEIGHT=${WEIGHT:-0.6}; CUT=${CUT:-0.15}; PASTE=${PASTE:-1}; CELLS=${CELLS:-196}; EPOCHS=${EPOCHS:-330}; VIEWS=${VIEWS:-80}; POOL=${POOL:-/data/minjun_dev/toy-NEO/arc/barc/packed}; ARC=/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training
[[ $HALF =~ ^[01]$ && $PASTE =~ ^[01]$ ]] || { echo "HALF and PASTE are 0 or 1"; exit 1; }
FIRST=/data/minjun_dev/toy-NEO/runs_mdlarc/${LIKE//_/-}-d384-e330/pretrain/tiny.epoch$(printf %03d $((10#$FROM))).pt
if [ -z "$MDL_WORK" ] || [ -z "$MDL_RUNS" ]; then
  [ -z "$MDL_WORK$MDL_RUNS$OVER$START" ] && [ "$VIEWS $EPOCHS" = "80 330" ] || { echo "START, EPOCHS, VIEWS and OVER are for tests: with MDL_WORK and MDL_RUNS in other folders"; exit 1; }
  [ "$HALF $LISTS $WEIGHT $CUT $PASTE $CELLS $FROM $POOL" = "1 4000 0.6 0.15 1 196 200 /data/minjun_dev/toy-NEO/arc/barc/packed" ] || [ -n "$OTHER" ] || { echo "other settings than HALF=1 LISTS=4000 WEIGHT=0.6 CUT=0.15 PASTE=1 CELLS=196, epoch 200 and the usual pool need _x<word> in the name"; exit 1; }
fi
START=${START:-$FIRST}; [ -f "$START" ] || { echo "no checkpoint to begin from: $START"; exit 1; }
[ ! -e $W ] || { echo "$W exists"; exit 1; }
[ ! -e $R/${NAME//_/-}-d384-e$EPOCHS ] && [ ! -e $R/$NAME.log ] || { echo "$R holds a run or a log of $NAME"; exit 1; }
[ $(($(stat -f -c '%a * %S' $(dirname $W) 2> /dev/null || echo 0) / 2 ** 30)) -ge 6 ] || { echo "less than 6 GiB free for $W"; exit 1; }
[ -f $POOL/README.md ] && [ -f $POOL/many.txt ] || { echo "the packed tasks are not finished: no README.md or many.txt in $POOL"; exit 1; }
NEED=${NEED:-60}; HOLD=${HOLD:-55}                                                # as MANY: its ordinary batches need 55 GiB, the questions of the two steps about 45 at most (list_tasks.again)
if [ -z "$ONLY_FILES" ]; then room $2 $NEED || exit 1; fi
while IFS= read -r V; do export "$V"; done < <($PY -I -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $L/specs/neo/$LIKE.environment.json)
export MDLARC_NEO_MORE_FROM=$W/pool MDLARC_NEO_MORE_IDS=$W/pool/many.txt MDLARC_NEO_LISTS=$LISTS MDLARC_NEO_LISTS_START=$START MDLARC_NEO_LISTS_PASTE=$PASTE MDLARC_NEO_LISTS_HALF=$HALF MDLARC_NEO_LISTS_WEIGHT=$WEIGHT MDLARC_NEO_LISTS_CUT=$CUT
trap '[ -n "$DONE" ] || { [ -d "$W" ] && mv "$W" "$W.refused.$(date +%s)" && echo "not started; what was made of it stands in $W.refused.*"; }' EXIT
mkdir -p $W $R; rsync -a --exclude runs --exclude assets --exclude __pycache__ $CODE/ $W/; patch -s -d $W -p1 --no-backup-if-mismatch < $SCRIPTS/mdlarc_neo_many.patch
for F in $(cd $L && ls launch_run.py src/*.py src/*.so src/bank_index.npz); do cmp -s $L/$F $W/$F || { echo "$F is not the one ${L##*/} was trained with"; exit 1; }; done
patch -s -d $W -p1 --no-backup-if-mismatch < $PATCH
CHANGED=$(for F in $(cd $W && ls launch_run.py src/*.py src/*.so src/bank_index.npz); do cmp -s $L/$F $W/$F || echo -n "${F#src/} "; done)
for F in $CHANGED; do [[ " ablation_validation.py build.py evaluate.py tinytransformer.py train.py changed.py paste.py list_steps.py list_tasks.py list_start.py list_search.py " = *" $F "* ]] || { echo "the patch changes $F, which it should not"; exit 1; }; done
ln -sfn $E/mdlARC/assets_tmp $W/assets_tmp
mkdir $W/pool; cp $POOL/{cells,grid_start,grid_shape,pair_start,ids}.npy $POOL/*.txt $W/pool/                                           # the run's own copy, as in mdlarc_neo_many_run.sh
(cd $W/src && OMP_NUM_THREADS=1 nice -n 5 $PY -B list_tasks.py $W/pool $W/pool/many.txt $L/assets/challenges.json $ARC $CELLS $W/pool/lists.npz); chmod a-w $W/pool/*
PYTHONPATH=$SCRIPTS${PYTHONPATH:+:$PYTHONPATH} $PY -B $HERE/mdlarc_neo_lists.py $W $L $EPOCHS $VIEWS $CELLS "${OVER:-}"
[ -z "$ONLY_FILES" ] || { DONE=1; echo "files made in $W, nothing started"; exit 0; }
HERE=$SCRIPTS reserve $HOLD
cd $W; MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} nohup $PY launch_run.py --config specs/neo/$NAME.json > $R/$NAME.log 2>&1 &
BACK=$!; DONE=1; echo "$NAME (HALF=$HALF, $LISTS questions about two steps an epoch at weight $WEIGHT, CUT=$CUT, PASTE=$PASTE, from $START, to epoch $EPOCHS, seed $SEED) on GPU $2, log $R/$NAME.log"
pids $BACK $NAME
