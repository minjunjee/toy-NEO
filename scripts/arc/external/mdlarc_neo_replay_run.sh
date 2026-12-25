#!/bin/bash
# mdlarc_neo_replay_run.sh <run> <GPU 0-3> [pairs of a training task an epoch]
# Learning the evaluation tasks without forgetting the known ones (docs/reports/2026-12-25-new-tasks-plan.md): the second training of mdlarc_neo_known_run.sh once more, from the same first network of <run> and with
# the same recipe, but every known task is shown again beside the new ones. Each ARC-AGI-1 training task with 4 of its thousand RE-ARC pairs an epoch, drawn anew, every other known task with all its pairs. For arc
# that is 3.9 times as many sequences, so about four and a half hours instead of 67 minutes (counted; in the base setting it was 174 minutes instead of 44), and five to
# six and a half with the practice and beside other jobs. For arc_barc it would be fourteen hours: refused.
# Why: an earlier network fell from 80.7 to 24.7% of the new grids of its known tasks without this, and stayed at 77.0% with it (research log, 12 December).
# Code and switches are those of <run>, which may have been started with ONLY=known. One trained with PRACTISED=1 goes on practising operations here, as many questions beside every batch as
# before; how often each kind was right is counted anew.
# The codebook stays as it was (KEPT=0 frees it). <run>_learned_replayed is a run like any other, with a folder of its own and its network in pretrain/tiny.pt; kept_tasks.py and mdl_paired.py find it.
# With WAIT=1 it looks every EVERY seconds (300) until the first network is there, both trainings of <run> are over and the GPU has room, so it can be given together with that run. EVERY=5 leaves nobody the time to
# take the memory between the evaluation of <run> and this training, which takes HOLD GiB (43, 0 for none) for itself as soon as it starts (reserve/sitecustomize.py):
#   WAIT=1 EVERY=5 nohup scripts/arc/external/mdlarc_neo_replay_run.sh neo_on_arc_rearc_bank_all6_known_arc_s42 1 > /data/minjun_dev/toy-NEO/runs_mdlarc/wait_replay.log 2>&1 &
# After the short test of the other script: TRY=1 mdlarc_neo_replay_run.sh try_bank_all6_arc_s42 3 1        BESIDE=1 allows other runs on that GPU. Epochs, batch, seed and views are those of <run>. If it breaks off, move its folder in mdl_work to another
# name and start it again. To stop it, kill the pid that this script prints as the training itself (runs_mdlarc/<run>_learned_replayed.pids), after ps has shown that the pid is still this run.
set -e
unset ${!MDLARC_NEO_@}
[[ $2 =~ ^[0-3]$ ]] || { echo "GPU 0 to 3 only"; exit 1; }
[[ $1 =~ _arc_s[0-9]+$ ]] || { echo "the name of a run of mdlarc_neo_known_run.sh with arc ends in _arc_s<seed>, $1 does not"; exit 1; }
[[ ${3:-4} =~ ^[1-9][0-9]*$ ]] || { echo "pairs of a training task an epoch: a number, not $3"; exit 1; }
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; PY=$E/venv_mdl211/bin/python; KEPT=${KEPT:-1}; HERE=$(cd "$(dirname "$0")" && pwd)
[[ ${TRY:-0} == 0 || $1 == try_* ]] || { echo "TRY=1 is for a run that begins with try_, not $1"; exit 1; }
if [ "${TRY:-0}" = 0 ]; then NEED=57; HOLD=${HOLD:-43}; else NEED=20; HOLD=${HOLD:-0}; fi
. $HERE/mdlarc_neo_held.sh
OLD=$E/mdl_work/$1; NEW=$1_learned_replayed; [ "$KEPT" = 1 ] || NEW=$1_learned_replayed_free; W=$E/mdl_work/$NEW
[ -d $W ] && { echo "$W exists"; exit 1; }
ready() {
  ls $R/${1//_/-}-d384-e*/pretrain/tiny.pt > /dev/null 2>&1 || { [ -f $R/$1.log ] && ! trains $1 && echo "$1 broke off without a network, see $R/$1.log" || echo "$1 has no first network yet"; return 1; }
  trains $1 && { echo "a training or an evaluation of $1 still runs"; return 1; }
  room $2 $NEED
}
[ ! -f $OLD/specs/neo/$1.environment.json ] || [ -f $OLD/specs/neo/$1_learned.json ] || { echo "no $OLD/specs/neo/$1_learned.json, where the recipe is read"; exit 1; }
SAID=
until SAYS=$(ready "$@"); do                                                     # says it again only when it is something else, so that EVERY=5 does not fill the log
  [ "${SAYS//[0-9]/}" = "$SAID" ] || echo "$(TZ=Asia/Seoul date +%H:%M) $NEW: $SAYS"; SAID=${SAYS//[0-9]/}
  [ -n "$WAIT" ] || exit 1; sleep ${EVERY:-300}
done
[ -d $W ] && { echo "$W exists"; exit 1; }
reserve $HOLD
grep -q MDLARC_NEO_BOOK_KEPT $OLD/src/neo_program.py || { echo "the code of $1 cannot keep its codebook"; exit 1; }
[ -f $OLD/specs/neo/$1_learned.json ] || { echo "no $OLD/specs/neo/$1_learned.json, where the recipe is read"; exit 1; }
rsync -a --exclude runs --exclude assets --exclude specs --exclude __pycache__ $OLD/ $W/
mkdir -p $W/specs/neo $W/assets
cp $OLD/assets/priv_challenges.json $OLD/assets/solutions.json $W/assets/; ln -s $(readlink -f $OLD/assets/rearc_challenges.json) $W/assets/rearc_challenges.json
$PY - "$1" $NEW "${3:-4}" $KEPT $R <<'PY'
import copy, json, sys
from pathlib import Path
old, new, pairs, kept, runs = sys.argv[1:]
work = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work")
read = lambda f: json.loads((work / old / f).read_text())
known, asked, generated = (read(f"assets/{n}.json") for n in ("challenges", "priv_challenges", "rearc_challenges"))
if len(asked) != 400 or (set(known) | set(generated)) & set(asked) or set(known) & set(generated):
    sys.exit("the known tasks and the 400 evaluation tasks are not apart")
if any("output" in p for t in asked.values() for p in t["test"]):
    sys.exit("a test output is in the file of the evaluation tasks")
(work / new / "assets/challenges.json").write_text(json.dumps({**known, **asked}))
first, second = read(f"specs/neo/{old}.json"), read(f"specs/neo/{old}_learned.json")
network = runs + "/" + first["run_name"] + "/pretrain/tiny.pt"
if second["checkpoint"] != network or not Path(network).is_file():
    sys.exit(f"{old}_learned did not start from {network}")
recipe = second["finetune_defaults"]                                             # reset_training_state: a stage that starts from a network but counts its own epochs, as the second training does
spec = dict(copy.deepcopy(first), run_name=new.replace("_", "-") + f"-d384-e{recipe['epochs']}", checkpoint=network, evals={"final": {"checkpoint": "pretrain.final", "mode": "full-decode"}},
            pretrain={**recipe, "checkpoint_epochs": [], "reset_training_state": True, "rearc_pairs_per_epoch": int(pairs)})
(work / new / f"specs/neo/{new}.json").write_text(json.dumps(spec, indent=2))
switches = dict(read(f"specs/neo/{old}.environment.json"), MDLARC_NEO_BOOK_KEPT=kept)
(work / new / f"specs/neo/{new}.environment.json").write_text(json.dumps(switches, indent=1, sort_keys=True) + "\n")
count = {n: sum(len(p["train"]) for p in t.values()) for n, t in (("new", asked), ("other known", known))}
print(f"sequences an epoch: {count['new']} of the {len(asked)} new tasks, {len(generated) * int(pairs)} of {len(generated)} training tasks, {count['other known']} of {len(known)} other known tasks; "
      f"{switches.get('MDLARC_NEO_BANK', 0)} practised questions beside every batch; {recipe['epochs']} epochs from {network}")
PY
cd $W
while IFS= read -r V; do export "$V"; done < <($PY -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' specs/neo/$NEW.environment.json)
MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} nohup $PY launch_run.py --config specs/neo/$NEW.json > $R/$NEW.log 2>&1 &
BACK=$!; echo "$NEW on GPU $2, log $R/$NEW.log"
pids $BACK $NEW
