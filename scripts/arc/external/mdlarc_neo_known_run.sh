#!/bin/bash
# mdlarc_neo_known_run.sh <name> <GPU 0-3> <known: arc|arc_barc> [epochs on known tasks] [epochs on new tasks] [training seed]
# NEO in the best setting that meets the evaluation tasks only after it has learned the known ones (docs/reports/2026-12-25-new-tasks-plan.md). Two trainings in a row on one GPU:
#   known    neo_on_arc_rearc_s42 with the demonstrations of the 400 evaluation tasks left out of its training, nothing else changed; then all 400 with every weight as it is. The network is
#            pretrain/tiny.pt as usual: scripts/arc/lists/new_tasks.py asks it whether known codes, put together anew, solve what it does not read
#   new      <name>_learned: 180 epochs on the demonstrations of the 400, with the recipe of the two-stage runs without codes, then all 400 again. The codebook stays as it was before
#            (MDLARC_NEO_BOOK_KEPT=1, mdlarc_neo_kept.patch), so a new task can only be written in known codes. Left free, every code that no new task uses is moved onto a new vector
# Both evaluations are votes over 80 views without likelihood, as in the other runs of NEO. What is known:
#   arc        907 tasks: ARC-AGI-1 training with RE-ARC, ConceptARC, the other tasks of ARC-AGI-2; 330 epochs. Two stages without codes, by votes: 41.00, then 76.88
#   arc_barc   the same and 2,721 BARC tasks; 75 epochs with as many updates
# PRACTISED=1 puts the practice of operations of neo_on_arc_rearc_bank_all6_s42 beside both trainings: its code, mdlARC_neo_bank_beside, and its switches, among them that every iteration reads
# all six codes. The first training then differs from that run in one thing: the demonstrations of the evaluation tasks are left out, and with them 17.5% of the updates and of the practised
# questions. Only with arc; the name has to contain _bank_all6, else neither bank nor all6:
#   PRACTISED=1 ONLY=known WAIT=1 nohup scripts/arc/external/mdlarc_neo_known_run.sh neo_on_arc_rearc_bank_all6_known_arc_s42 2 arc > /data/minjun_dev/toy-NEO/runs_mdlarc/wait_practised.log 2>&1 &
# It starts only when measure_operations.py has found the 22 practised kinds of that run right in 75% or more (the condition of the plan; OPERATIONS=<its file>, GATE=0 starts without asking).
# ONLY=known stops after the first; mdlarc_neo_replay_run.sh can go on from it. ONLY=new starts the second alone from the network of <name>, which stays as it is; with KEPT=0 the codebook is
# free, and the run is called <name>_learned_free.
# If a training breaks off: the second starts again with ONLY=new; for the first, move mdl_work/<name> to another name and give the same command. To stop one, kill the pid that this script prints as the
# training itself and keeps in runs_mdlarc/<name>.pids, after ps has shown that the pid is still this run; the pids above it then end by themselves.
# The training takes HOLD GiB of the GPU for itself as soon as it starts (43, what neo_on_arc_rearc_bank_all6_s42 reserves; HOLD=0 takes nothing beforehand; reserve/sitecustomize.py).
# TRY=1, only for a name that begins with try_, is a short test of the whole chain that fits beside others: batches of 2 with 2 practised questions, one pair of a training task an epoch, 2 views, a copy of the code
# of its own; it takes 12 GiB, wants 20 free, and with the second training needs 35 minutes. Nothing it says about accuracy means anything:  TRY=1 PRACTISED=1 ONLY=known mdlarc_neo_known_run.sh try_bank_all6_arc_s42 3 arc 2 1
# VIEWS=2 alone decodes 2 views instead of 80 and leaves the rest as it is.
# Refused when a file is missing, or when the GPU is held by another run or has less than the 57 GiB free that decoding needs (53 measured, with less it splits its batches). BESIDE=1 allows other
# runs on the same GPU. With WAIT=1 it looks again every EVERY seconds (300) instead; in a queue behind another
# training EVERY=5 leaves nobody the time to take the memory in between:
#   WAIT=1 nohup scripts/arc/external/mdlarc_neo_known_run.sh neo_on_arc_rearc_known_arc_s42 2 arc > /data/minjun_dev/toy-NEO/runs_mdlarc/wait_known_arc.log 2>&1 &
set -e
unset ${!MDLARC_NEO_@}
[[ $2 =~ ^[0-3]$ ]] || { echo "GPU 0 to 3 only"; exit 1; }
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; W=$E/mdl_work/$1; PY=$E/venv_mdl211/bin/python; HERE=$(cd "$(dirname "$0")" && pwd); TRY=${TRY:-0}
[[ $TRY == 0 || $1 == try_* ]] || { echo "TRY=1 is for a name that begins with try_, not $1"; exit 1; }
. $HERE/mdlarc_neo_held.sh
case "$3" in arc) A=$E/mdl_work/twostage_rearc/assets; SPEC=twostage_rearc_b16; USUAL=330;; arc_barc) A=$E/mdl_work/twostage_rearc_barc/assets; SPEC=twostage_rearc_barc_b16; USUAL=75;; *) echo "known: arc or arc_barc"; exit 1;; esac
[[ $1 =~ _$3_s[0-9]+$ ]] || { echo "the name $1 does not end in _$3_s<seed>"; exit 1; }
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32 MDLARC_NEO_OUTPUT_RULES=0
if [ "${PRACTISED:-0}" = 1 ] && [[ $1 == *_bank_all6* ]]; then
  [ "$3" = arc ] || { echo "PRACTISED=1 goes with arc: no run with BARC tasks practised"; exit 1; }
  FROM=$E/mdlARC_neo_bank_beside; C=${FROM}_kept; LIKE=$E/mdl_work/neo_on_arc_rearc_bank_all6_s42
  export MDLARC_NEO_PROGRAM_READ=all MDLARC_NEO_BANK=$([ $TRY = 0 ] && echo 8 || echo 2) MDLARC_NEO_BANK_WEIGHT=0.5
  for F in $FROM $FROM/src/bank_pool.py $FROM/src/bank_pool.npz; do [ -e $F ] || { echo "no $F, which the practice of operations needs"; exit 1; }; done
  if [ -f $LIKE/specs/neo/${LIKE##*/}.environment.json ]; then $PY - $TRY $LIKE $A $FROM $C <<'PY'
import filecmp, json, os, sys
from pathlib import Path
trial = sys.argv[1] != "0"
like, tasks, *copies = map(Path, sys.argv[2:])
read = lambda f: json.loads(f.read_text())
there, here = read(like / f"specs/neo/{like.name}.environment.json"), {k: v for k, v in os.environ.items() if k.startswith("MDLARC_NEO_")}
other = [f"{k} is {there.get(k, 'not set')} there and {here.get(k, 'not set')} here" for k in sorted({*there, *here} - {"MDLARC_NEO_BOOK_KEPT"}) if there.get(k) != here.get(k)]
for copy in filter(Path.is_dir, copies):                                         # the tree, and the patched copy of it if an earlier start has made one: that has another neo_program.py
    for f in (*sorted(p for p in (like / "src").iterdir() if p.is_file()), like / "launch_run.py"):    # the code, the pool of grids, the table of the operations and the compiled part
        ours = copy / f.relative_to(like)
        if (f.name, copy.name[-5:]) != ("neo_program.py", "_kept") and f.is_file() and not (ours.is_file() and ours.read_bytes() == f.read_bytes()):
            other.append(f"{f.relative_to(like)} of {copy.name} is not the one that run was trained with")
if other and trial:
    print("only a trial, so it goes on although", "; ".join(other))
elif other:
    sys.exit(f"this would not be {like.name} without the evaluation tasks: " + "; ".join(other))
ours, theirs = {**read(tasks / "challenges.json"), **read(tasks / "priv_challenges.json")}, read(like / "assets/challenges.json")
apart = [t for t in {**ours, **theirs} if ours.get(t) != theirs.get(t)] + ["the RE-ARC pairs"] * (not filecmp.cmp(tasks / "rearc_challenges.json", like / "assets/rearc_challenges.json"))
print(f"the switches and the code are those of {like.name}; its training tasks are these and the 400 evaluation tasks:", f"NO, {len(apart)} differ, among them {apart[:3]}" if apart else "yes")
PY
  else echo "no $LIKE/specs/neo/${LIKE##*/}.environment.json, so nothing is compared with that run"; fi
elif [[ ${PRACTISED:-0} == 0 && $1 != *bank* && $1 != *all6* ]]; then FROM=$E/mdlARC_neo_program; C=$E/mdlARC_neo_kept
else echo "PRACTISED=1 and _bank_all6 in the name belong together: PRACTISED is ${PRACTISED:-not set}, the name $1"; exit 1; fi
EPOCHS=${4:-$USUAL}; SECOND=${5:-180}; SEED=${6:-42}; ONLY=${ONLY:-both}; KEPT=${KEPT:-1}
if [ $TRY = 0 ]; then NEED=57; HOLD=${HOLD:-43}; else NEED=20; HOLD=${HOLD:-0}; C=$E/try_${C##*/}; VIEWS=${VIEWS:-2}; fi
[[ $KEPT == 1 ]] && NEXT=$1_learned || NEXT=$1_learned_free
FIRST=$R/${1//_/-}-d384-e$EPOCHS/pretrain/tiny.pt
started() {                                                                      # has this been started before?
  if [ "$ONLY" = new ]; then [ -f $FIRST ] || { echo "no first network $FIRST"; return 0; }                    # one that broke off may start again
    { trains $NEXT || trains $1; } && { echo "$NEXT runs, or waits for the first training"; return 0; }
    [ -f $W/runs/${NEXT//_/-}-d384-e$SECOND/evals/after_sleep/score.json ] && { echo "$NEXT is finished"; return 0; }
  else [ -d $W ] && { echo "$W exists"; return 0; }; fi
  return 1
}
[[ $ONLY =~ ^(known|new|both)$ ]] || { echo "ONLY is known or new, both unless set"; exit 1; }
started "$1" && exit 1
for F in challenges.json priv_challenges.json solutions.json rearc_challenges.json; do [ -e $A/$F ] || { echo "no $A/$F"; exit 1; }; done
ready() {
  local F=${OPERATIONS:-$HERE/../../../docs/reports/neo-on-arc/operations-neo_on_arc_rearc_bank_all6_s42.json}
  if [ $TRY = 0 ] && [ -n "$LIKE" ] && [ "$ONLY" != new ] && [ "${GATE:-1}" != 0 ]; then    # did the run with the evaluation tasks learn the operations? If not, this one will not either
    [ -f $F ] || { echo "no $F yet, so nobody knows whether the same practice worked beside the evaluation tasks"; return 1; }
    $PY -c 'import json, sys; r = json.load(open(sys.argv[1]))["practised kinds"]["its own fixed program"]["right"]; print(f"the 22 practised kinds of neo_on_arc_rearc_bank_all6_s42 are right in {r}%"); sys.exit(r < 75)' $F || { echo "the plan asks for 75% or more, so this does not start (GATE=0 starts it all the same)"; WAIT=; return 1; }
  fi
  room $2 $NEED
}
# No evaluation task may be among the known ones. Some share a pair with a known task of another name; the runs without codes had the same files, so they stay and are counted apart.
$PY - $A <<'PY'
import json, sys
known, asked, generated = (json.load(open(f"{sys.argv[1]}/{n}.json")) for n in ("challenges", "priv_challenges", "rearc_challenges"))
if len(asked) != 400 or set(known) & set(asked):
    sys.exit(f"{len(set(known) & set(asked))} of {len(asked)} evaluation tasks are in the training file")
if any("output" in p for t in asked.values() for p in t["test"]):
    sys.exit("a test output is in the file of the evaluation tasks")
wanted = {json.dumps([p["input"], p["output"]]) for t in asked.values() for p in t["train"]}
have = {k: name for name, t in {**known, **generated}.items() for p in t["train"] + [p for p in t.get("test", []) if "output" in p] if (k := json.dumps([p["input"], p["output"]])) in wanted}
pairs = {a: [have.get(json.dumps([p["input"], p["output"]])) for p in t["train"]] for a, t in asked.items()}
print(f"{len(known)} tasks in the training file, none of the 400 evaluation tasks; sharing a pair with one of them:", {a: f"{sum(map(bool, h))} of {len(h)} with {next(filter(None, h))}" for a, h in pairs.items() if any(h)})
PY
if [ ! -d $C ]; then                                                             # before the wait, in which the tree may change; under another name until the patch is in, so that no half copy stays
  T=$(mktemp -d $C.new.XXXXXX); rsync -a --exclude runs --exclude assets --exclude __pycache__ $FROM/ $T/; patch -d $T -p1 --no-backup-if-mismatch < $HERE/mdlarc_neo_kept.patch
  chmod 755 $T; mv -T $T $C 2> /dev/null || rm -rf "${T:?}"                      # another start was faster: its copy is the same
fi
CUDA_VISIBLE_DEVICES= $PY -I $HERE/mdlarc_neo_kept_check.py $C $FROM || exit 1
SAID=
until SAYS=$(ready "$@"); do                                                     # says it again only when it is something else, so that EVERY=5 does not fill the log
  [ "${SAYS//[0-9]/}" = "$SAID" ] || echo "$(TZ=Asia/Seoul date +%H:%M) $1: $SAYS"; SAID=${SAYS//[0-9]/}
  [ -n "$WAIT" ] && [[ $SAYS != *"does not start"* ]] || exit 1; sleep ${EVERY:-300}
done
[ -z "$SAYS" ] || echo "$SAYS"
started "$1" && exit 1
reserve $HOLD
if [ "$ONLY" != new ]; then
  rsync -a --exclude runs --exclude assets --exclude __pycache__ $C/ $W/
  ln -sfn $E/mdlARC/assets_tmp $W/assets_tmp
  mkdir -p $W/specs/neo $W/assets
  cp $A/challenges.json $A/priv_challenges.json $A/solutions.json $W/assets/; ln -s $(readlink -f $A/rearc_challenges.json) $W/assets/rearc_challenges.json
fi
$PY - "$1" $NEXT $SPEC $EPOCHS $SECOND $SEED ${VIEWS:-80} $TRY $FIRST $ONLY <<'PY'
import copy, json, sys
from pathlib import Path
name, later, spec, epochs, second, seed, views, trial, first, only = *sys.argv[1:4], *map(int, sys.argv[4:9]), *sys.argv[9:11]
d = json.loads(Path(f"/home/minjun_dev/toy-NEO/configs/arc_mdl/{spec}.json").read_text())
d.update(run_name=name.replace("_", "-") + f"-d384-e{epochs}", skip_data_build=True)
d["defaults"].update(epochs=epochs, seed=seed)
d["pretrain"]["epochs"], d["finetune_defaults"]["epochs"] = epochs, second
d["eval_defaults"].update(batch_size=96, inference_rescore=False)
if views != 80:
    d["eval_defaults"].update(max_augments=views, batch_size=32)
if trial:
    d["defaults"].update(batch_size=2, rearc_pairs_per_epoch=1)
    d["finetune_defaults"]["batch_size"], d["eval_defaults"]["batch_size"] = 2, 8
one, two = copy.deepcopy(d), copy.deepcopy(d)
one.update(enable_finetune=False, evals={"read_only": d["evals"]["read_only"]})
del one["finetunes"], one["finetune_defaults"]
two.update(run_name=later.replace("_", "-") + f"-d384-e{second}", finetune_only=True, checkpoint=first, evals={"after_sleep": d["evals"]["after_sleep"]})
folder = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work") / name / "specs/neo"
for n, s in ((name, one), (later, two)):                                         # the second also with ONLY=known: mdlarc_neo_replay_run.sh reads its recipe there
    if n == later or only != "new":
        (folder / f"{n}.json").write_text(json.dumps(s, indent=2))
like = folder.parents[2] / "neo_on_arc_rearc_bank_all6_s42/specs/neo/neo_on_arc_rearc_bank_all6_s42.json"
if "_bank_all6" in name and only != "new" and like.is_file():
    its = json.loads(like.read_text()); expected = {"run_name", "dataset.style", "evals"}                   # style finetune: with no data to build it only makes the evaluation read priv_challenges.json, the 400 tasks alone
    flat = lambda s: {f"{p}.{k}" if isinstance(v, dict) and p != "evals" else p: w if isinstance(v, dict) and p != "evals" else v for p, v in s.items() for k, w in (v.items() if isinstance(v, dict) and v else [("", v)])}  # noqa: E731
    a, b = flat(its), flat({"finetune_defaults": {}, "finetunes": {}, **one})
    print("settings that differ from neo_on_arc_rearc_bank_all6_s42:", [f"{k} is {a.get(k, 'not set')} there and {b.get(k, 'not set')} here" for k in sorted({*a, *b} - expected) if a.get(k, "not set") != b.get(k, "not set")] + (["the evaluation"] if list(its["evals"].values()) != list(one["evals"].values()) else []) or "none")
PY
cd $W
switches() { $PY -c 'import json, os, sys; json.dump({k: v for k, v in sorted(os.environ.items()) if k.startswith("MDLARC_NEO_")}, open(sys.argv[1], "w"), indent=1)' specs/neo/$1.environment.json; echo >> specs/neo/$1.environment.json; }
[ "$ONLY" = new ] || switches $1
[ "$ONLY" = known ] || MDLARC_NEO_BOOK_KEPT=$KEPT switches $NEXT
export MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]}
if [ "$ONLY" = known ]; then nohup $PY launch_run.py --config "specs/neo/$1.json" > $R/$1.log 2>&1 &
else nohup bash -c '
[ "$1" = new ] || "$2" launch_run.py --config "specs/neo/$3.json" > "$5/$3.log" 2>&1
[ -f "$6" ] || { echo "no network came out, so the new tasks are not learned" >> "$5/$3.log"; exit 1; }
MDLARC_NEO_BOOK_KEPT=$7 "$2" launch_run.py --config "specs/neo/$4.json" > "$5/$4.log" 2>&1
' both "$ONLY" "$PY" "$1" "$NEXT" "$R" "$FIRST" "$KEPT" > /dev/null 2>&1 &
fi
BACK=$!; NOW=$([ "$ONLY" = new ] && echo $NEXT || echo $1)
echo "$1 ($3, seed $SEED; $([ "$ONLY" = new ] || echo "$EPOCHS epochs on known tasks")$([ "$ONLY" = both ] && echo ", then ")$([ "$ONLY" = known ] || echo "$SECOND on new ones")) on GPU $2, log $R/$NOW.log"
pids $BACK $NOW
