#!/bin/bash
# mdlarc_neo_many_run.sh <name> <GPU 0-3> [epochs] [seed]
# NEO in the base setting (no RE-ARC) that practises 22 kinds of operations, as neo_on_arc_base_spliced_off_bank_all6_s42, with further questions beside every update about tasks of BARC (more_tasks.py, mdlarc_neo_many.patch):
#   neo_on_arc_base_spliced_off_bank_all6_many_s42    about all tasks of the list many.txt, 100,000 or more
#   neo_on_arc_base_spliced_off_bank_all6_few_s42     the control: as many questions, about the 1,000 tasks of few.txt alone
# The two differ in the list and in nothing else; mdlarc_neo_many.py stops when they do, and when anything else differs from the finished run. Same task file, practice, 330 epochs, updates and learning rates as the finished run.
# MORE=4000 further questions an epoch, WEIGHT=0.6 of their mean loss beside that of the ordinary batches, POOL=<folder of the packed tasks>. Other values need _x<word> at the end of the name before _s<seed>, for instance _many_xw03_s42.
# VIEWS=2 decodes 2 views instead of 80, OVER='{"d_model": 96, ...}' changes the network, for a short test; both, and pools under 100,000 tasks, need MDL_WORK=<another folder> and MDL_RUNS=<another folder>.
# Refused when the run exists, when another training holds the GPU (BESIDE=1 allows it), or when the GPU has less free than NEED. Prints the pid of the training itself and how to stop it, never by a pattern (mdlarc_neo_held.sh).
# The packed tasks are copied into the run folder (pool/, 0.6 GB), so that nobody can change them under a training, and compared with the sha256 of the pool that was checked. pool/ may be deleted once the run has its score.
# A run that stopped goes on with mdlarc_neo_go_on.sh <name> <GPU>, with the same questions.
set -e
unset ${!MDLARC_NEO_@}
[[ $2 =~ ^[0-3]$ ]] || { echo "GPU 0 to 3 only"; exit 1; }
[[ $1 =~ ^neo_on_arc_base_spliced_off_bank_all6_(many|few)(_x[a-z0-9]+)?_s[0-9]+$ ]] || { echo "the name is neo_on_arc_base_spliced_off_bank_all6_<many|few>[_x<word>]_s<seed>, not $1"; exit 1; }
LIST=${BASH_REMATCH[1]}; OTHER=${BASH_REMATCH[2]}
HERE=$(cd "$(dirname "$0")" && pwd); E=/data/minjun_dev/toy-NEO/arc/external; M=${MDL_WORK:-$E/mdl_work}; R=${MDL_RUNS:-/data/minjun_dev/toy-NEO/runs_mdlarc}; PY=$E/venv_mdl211/bin/python; CODE=$E/mdlARC_neo_bank
LIKE=neo_on_arc_base_spliced_off_bank_all6_s42; L=$E/mdl_work/$LIKE; NAME=$1; W=$M/$NAME; PATCH=$HERE/mdlarc_neo_many.patch; [ -f "$PATCH" ] || { echo "no mdlarc_neo_many.patch"; exit 1; }
SCRIPTS=$HERE; [ -f $SCRIPTS/mdlarc_neo_held.sh ] || SCRIPTS=/home/minjun_dev/toy-NEO/scripts/arc/external
HERE=$SCRIPTS . $SCRIPTS/mdlarc_neo_held.sh
EPOCHS=${3:-330}; SEED=${4:-${1##*_s}}; [ "$SEED" = "${1##*_s}" ] || { echo "the name says another seed than $SEED"; exit 1; }
MORE=${MORE:-4000}; WEIGHT=${WEIGHT:-0.6}; POOL=${POOL:-/data/minjun_dev/toy-NEO/arc/barc/packed}; VIEWS=${VIEWS:-80}
if [ -z "$MDL_WORK" ] || [ -z "$MDL_RUNS" ]; then
  [ -z "$MDL_WORK$MDL_RUNS$OVER" ] && [ "$VIEWS" = 80 ] || { echo "VIEWS and OVER are for tests: with MDL_WORK and MDL_RUNS in other folders"; exit 1; }
  [ "$MORE $WEIGHT $EPOCHS $POOL" = "4000 0.6 330 /data/minjun_dev/toy-NEO/arc/barc/packed" ] || [ -n "$OTHER" ] || { echo "other settings than MORE=4000 WEIGHT=0.6, 330 epochs and the usual pool need _x<word> in the name"; exit 1; }
fi
[ ! -e $W ] || { echo "$W exists"; exit 1; }
[ ! -e $R/${NAME//_/-}-d384-e$EPOCHS ] && [ ! -e $R/$NAME.log ] || { echo "$R holds a run or a log of $NAME"; exit 1; }
[ $(($(stat -f -c '%a * %S' $(dirname $W) 2> /dev/null || echo 0) / 2 ** 30)) -ge 6 ] || { echo "less than 6 GiB free for $W"; exit 1; }
[ -f $POOL/README.md ] && [ -f $POOL/$LIST.txt ] || { echo "the packed tasks are not finished: no README.md or $LIST.txt in $POOL"; exit 1; }
NEED=${NEED:-60}; HOLD=${HOLD:-55}                                                # as the finished run: 59.4 GiB of the card in training, 55.9 of them reserved. The further parts are smaller than its largest batches (BUILD.md)
if [ -z "$ONLY_FILES" ]; then room $2 $NEED || exit 1; fi
while IFS= read -r V; do export "$V"; done < <($PY -I -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $L/specs/neo/$LIKE.environment.json)
export MDLARC_NEO_MORE=$MORE MDLARC_NEO_MORE_FROM=$W/pool MDLARC_NEO_MORE_IDS=$W/pool/$LIST.txt MDLARC_NEO_MORE_WEIGHT=$WEIGHT MDLARC_NEO_MORE_TOKENS=60000
trap '[ -n "$DONE" ] || { [ -d "$W" ] && mv "$W" "$W.refused.$(date +%s)" && echo "not started; what was made of it stands in $W.refused.*"; }' EXIT
mkdir -p $W $R; rsync -a --exclude runs --exclude assets --exclude __pycache__ $CODE/ $W/; patch -s -d $W -p1 --no-backup-if-mismatch < $PATCH
for F in $(cd $L && ls launch_run.py src/*.py src/*.so src/bank_index.npz); do [ $F = src/train.py ] || cmp -s $L/$F $W/$F || { echo "$F is not the one ${L##*/} was trained with"; exit 1; }; done
[ "$(diff -u $L/src/train.py $W/src/train.py | grep -c '^-[^-]')" = 1 ] && [ "$(cd $W/src && ls *.py | wc -l)" = $(($(cd $L/src && ls *.py | wc -l) + 1)) ] || { echo "the patch does more to the code than it should"; exit 1; }
ln -sfn $E/mdlARC/assets_tmp $W/assets_tmp
mkdir $W/pool; cp $POOL/{cells,grid_start,grid_shape,pair_start,ids}.npy $POOL/*.txt $W/pool/; chmod a-w $W/pool/*                   # the run's own copy: the loader reads it through a memory map, and a file that is written anew under it ends the training (Bus error, seen on 26 December)
$PY -B $(dirname "$PATCH")/mdlarc_neo_many.py $W $L $EPOCHS $SEED $VIEWS "${OVER:-}"
[ -z "$ONLY_FILES" ] || { DONE=1; echo "files made in $W, nothing started"; exit 0; }
HERE=$SCRIPTS reserve $HOLD
cd $W; MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} nohup $PY launch_run.py --config specs/neo/$NAME.json > $R/$NAME.log 2>&1 &
BACK=$!; DONE=1; echo "$NAME ($LIST: $MORE further questions an epoch at weight $WEIGHT, $EPOCHS epochs, seed $SEED) on GPU $2, log $R/$NAME.log"
pids $BACK $NAME
