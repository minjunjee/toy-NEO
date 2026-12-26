#!/bin/bash
# mdlarc_neo_many_best_run.sh <name> <GPU 0-3> [epochs] [seed]
# NEO in the best setting (RE-ARC pairs, 8 practised questions of 27 kinds beside every batch at weight 0.5), as neo_on_arc_rearc_bank_all6_s42 (70.88%), with the further questions of
# neo_on_arc_base_spliced_off_bank_all6_many_s42 beside every update (more_tasks.py, mdlarc_neo_many_best.patch): 4,000 an epoch about the 100,149 BARC tasks of many.txt, 33 or 34 an update.
#   neo_on_arc_rearc_bank_all6_many_s42, and _s43
# Same task files, 330 epochs, 120 updates an epoch and learning rates as the finished run; mdlarc_neo_many_best.py stops when anything else differs. Its ordinary questions stay the same token for token. The practised ones do
# in the first epoch; from then on a kind comes more often the more of its questions THIS network answers wrong, by the same rule as there. The loss of an update:
#   mean over its 4 batches of (ordinary questions + 0.5 a token of the practised ones)  +  0.6 * mean over the answer tokens of its further questions
# MORE=4000 further questions an epoch, WEIGHT=0.6, POOL=<folder of the packed tasks>. Other values need _x<word> at the end of the name before _s<seed>, for instance _many_xw03_s42.
# VIEWS=2 decodes 2 views instead of 80, OVER='{"d_model": 96, ...}' changes the network, for a short test; both need MDL_WORK=<another folder> and MDL_RUNS=<another folder>.
# Refused when the run exists, when another training holds the GPU (BESIDE=1 allows it), or when the GPU has less free than NEED (57 GiB, for the evaluation). The training holds HOLD GiB from its start. Prints the pid of
# the training itself and how to stop it, never by a pattern (mdlarc_neo_held.sh). ONLY_FILES=1 makes the files and starts nothing.
# The packed tasks are copied into the run folder (pool/, 0.6 GB), so that nobody can change them under a training, and compared with the sha256 of the pool that was checked. pool/ may be deleted once the run has its score.
# A run that stopped goes on with the same questions, ten seconds after the stop or later; without the first two words it goes on too, but holds nothing of the card from its start:
#   RESERVE_GIB=46 PYTHONPATH=<this folder>/reserve mdlarc_neo_go_on.sh <name> <GPU>
# Two old marks say nothing about this run: measure_operations.py on the kinds held out, and held_colours.py. BARC holds such rules (499 tasks of many.txt), and every colour is painted.
set -e
unset ${!MDLARC_NEO_@}
[[ $2 =~ ^[0-3]$ ]] || { echo "GPU 0 to 3 only"; exit 1; }
[[ $1 =~ ^neo_on_arc_rearc_bank_all6_many(_x[a-z0-9]+)?_s[0-9]+$ ]] || { echo "the name is neo_on_arc_rearc_bank_all6_many[_x<word>]_s<seed>, not $1"; exit 1; }
OTHER=${BASH_REMATCH[1]}
HERE=$(cd "$(dirname "$0")" && pwd); E=/data/minjun_dev/toy-NEO/arc/external; M=${MDL_WORK:-$E/mdl_work}; R=${MDL_RUNS:-/data/minjun_dev/toy-NEO/runs_mdlarc}; PY=$E/venv_mdl211/bin/python; CODE=$E/mdlARC_neo_bank_beside
LIKE=neo_on_arc_rearc_bank_all6_s42; L=$E/mdl_work/$LIKE; NAME=$1; W=$M/$NAME; OWN=$HERE; for F in patch py; do [ -f $OWN/mdlarc_neo_many_best.$F ] || { echo "no mdlarc_neo_many_best.$F"; exit 1; }; done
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
[ -f $POOL/README.md ] && [ -f $POOL/many.txt ] || { echo "the packed tasks are not finished: no README.md or many.txt in $POOL"; exit 1; }
NEED=${NEED:-57}; HOLD=${HOLD:-46}                                                # the finished runs reserved 43.7 GiB at most in training and took 52.9 to decode. The further parts, up to 38,300 tokens in 330 epochs, are half as large as the largest ordinary batches (71,000): 43.3 GiB of the card in the first 60 updates at full size, one of 71,121 tokens among them
if [ -z "$ONLY_FILES" ]; then room $2 $NEED || exit 1; fi
while IFS= read -r V; do export "$V"; done < <($PY -I -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $L/specs/neo/$LIKE.environment.json)
export MDLARC_NEO_MORE=$MORE MDLARC_NEO_MORE_FROM=$W/pool MDLARC_NEO_MORE_IDS=$W/pool/many.txt MDLARC_NEO_MORE_WEIGHT=$WEIGHT MDLARC_NEO_MORE_TOKENS=60000
trap '[ -n "$DONE" ] || { [ -d "$W" ] && mv "$W" "$W.refused.$(date +%s)" && echo "not started; what was made of it stands in $W.refused.*"; }' EXIT
mkdir -p $W $R; rsync -a --exclude runs --exclude assets --exclude __pycache__ $CODE/ $W/; patch -s -d $W -p1 --no-backup-if-mismatch < $OWN/mdlarc_neo_many_best.patch
for F in $(cd $L && ls launch_run.py src/*.py src/*.so src/*.npz); do [ $F = src/train.py ] || cmp -s $L/$F $W/$F || { echo "$F is not the one ${L##*/} was trained with"; exit 1; }; done
[ "$(diff -u $L/src/train.py $W/src/train.py | grep -c '^-[^-]')" = 1 ] && [ "$(cd $W/src && ls *.py | wc -l)" = $(($(cd $L/src && ls *.py | wc -l) + 1)) ] || { echo "the patch does more to the code than it should"; exit 1; }
ln -sfn $E/mdlARC/assets_tmp $W/assets_tmp
mkdir $W/pool; cp $POOL/{cells,grid_start,grid_shape,pair_start,ids}.npy $POOL/*.txt $W/pool/; chmod a-w $W/pool/*                   # the run's own copy: the loader reads it through a memory map, and a file that is written anew under it ends the training (Bus error, seen on 26 December)
$PY -B $OWN/mdlarc_neo_many_best.py $W $L $EPOCHS $SEED $VIEWS "${OVER:-}"
[ -z "$ONLY_FILES" ] || { DONE=1; echo "files made in $W, nothing started"; exit 0; }
HERE=$SCRIPTS reserve $HOLD
cd $W; MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} nohup $PY launch_run.py --config specs/neo/$NAME.json > $R/$NAME.log 2>&1 &
BACK=$!; DONE=1; echo "$NAME ($MORE further questions an epoch at weight $WEIGHT, $EPOCHS epochs, seed $SEED) on GPU $2, log $R/$NAME.log"
pids $BACK $NAME
