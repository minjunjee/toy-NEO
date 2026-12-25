#!/bin/bash
# mdlarc_neo_program_run.sh <name> <GPU 0-3> <setting: base|rearc> <program: codes|vectors> [codebook entries] [code dimensions] [programs a pair] [epochs] [skip evals 0|1] [batch] [accumulation] [training seed]
# One training and evaluation of NEO on ARC (docs/reports/2026-12-23-neo-on-arc-design.md) in the modified copy mdlARC_neo_program:
# a demonstration pair is read alone, its end state is written as a program of one code (or of PROGRAM_CODES, below) for each of the six
# loop iterations, and the test side reads the code of its iteration and nothing else of the demonstrations.
#   base    the RE-ARC-free author setting (specs/data_squeeze/arc1_d384x6.json): 907 tasks with answers and the demonstrations of
#           the 400 evaluation tasks; the run it is compared with is neo_once_base
#   rearc   the best author setting (configs/arc_mdl/repro_rearc_b16.json) on the files of repro_rearc; compared with neo_once_rearc
# Both comparison runs pass one free vector a pair. The evaluation is votes over 80 views without likelihood re-ranking, as there.
# With fewer epochs than the setting's 330 the schedule is still that of a whole run of that many epochs. VIEWS=2 in the environment
# decodes 2 views instead of 80 and BESIDE=1 lets the run start beside another one, both for a short test of the whole chain only; SOURCE names another copy of the code. The run is refused when the GPU has less memory free than it
# will need: 55 GiB (base) or 44 GiB (rearc) to train, scaled with the batch, and 57 GiB to decode 80 views (the comparison runs peaked at 53.5 and
# 52.9 GiB there), whichever is more. PROGRAM_WRITE=executed takes a quarter more to train.
# More than one program a pair: each of the pair's last <programs a pair> tokens writes one, and the run it is compared with is
# neo_once_tail<programs a pair>_base.
# OUTPUT_RULES=0.25 in the environment puts one more operation, a turn or an exchange of two colours, on all outputs of that share of the
# training sequences (src/output_rules.py); 0 unless set, and with base only for now. The switches of the run are written to specs/neo/<name>.environment.json.
# Other forms of the program, with SOURCE=mdlARC_neo_next and named in the environment (src/common.py says what they mean):
#   PROGRAM_READ=all                    every iteration reads all codes at once: a model with a codebook and no program
#   PROGRAM_READ=all PROGRAM_LENGTH=1   one code a pair, as in latent action models
#   PROGRAM_WRITE=each                  code t is chosen after iteration t of the pair's own pass, which reads the codes before it
#   PROGRAM_WRITE=each PROGRAM_FEED=blank   the same without reading them
# and with SOURCE=mdlARC_neo_exec:
#   PROGRAM_WRITE=executed              the codes so far are run on the pair itself, and the next one reads the output tokens they do not give yet
#   PROGRAM_WRITE=executed PROGRAM_LEFT=random   the control: as many output tokens, drawn at random and without the run's own answer
#   PROGRAM_SLOTS=16 and PROGRAM_WRITE_LOOPS=6   how many of those tokens a code reads, and how many iterations each run on the pair has
# and with SOURCE=mdlARC_neo_added, together with SPLICED:
#   SPLICED_ADD=1                       the changed sequences stand beside the ordinary ones and no longer in their places, so that no question of a task is lost; about 16% (rearc) and
#                                       25% (base) more tokens. The name has to contain _added
#   SPLICED_ADD_WEIGHT=0.5              what a token of theirs weighs in the loss against an ordinary one; 1 unless set
# and with SOURCE=mdlARC_neo_bank_beside:
#   BANK=8 BANK_WEIGHT=0.5              so many short questions about one operation beside every batch, 27 kinds of them, a kind more often the more of its questions are answered wrong. They have
#                                       a loss of their own, a token of theirs weighing BANK_WEIGHT; nothing of the ordinary sequences changes. The name has to contain _bank. In mdlARC_neo_bank,
#                                       which does not know BANK_WEIGHT, they count as ordinary ones, there with 22 kinds and all equally often
# and with SOURCE=mdlARC_neo_parts, together with BANK:
#   PARTS=list TWO_GRIDS=24 PARTS_SHARE=0.14   24 questions about halves of ARC rules beside every batch (a choice alone, an act alone, what stands between), 14% of the answers' loss
#                                       (src/parts_practice.py); about 37% more tokens. The name has to contain choice_then_act
#   PARTS=told TWO_GRIDS=18 PARTS_SHARE=0.14   the control: the same rules in one go, told the same. The name has to contain told
# and with SOURCE=mdlARC_neo_slots:
#   PROGRAM_CODES=2                     every iteration reads 2 codes of the one codebook, each written by the matrix of its slot, added up. The name has to contain
#                                       slots2 (and with PROGRAM_CODES unset it must not contain "slots"). Not to be mixed up with PROGRAM_SLOTS above.
# and with SOURCE=mdlARC_neo_argument:
#   ARGUMENT=colour ARGUMENT_CARRY=1    besides its code every place of a program names one of the ten colours or none, and iteration t reads both; in that share of the training sequences the
#                                       demonstrations are read in another recolouring than the question and the colours are carried over (src/carried_programs.py). The name has to
#                                       contain _colour, and _carried; with ARGUMENT_CARRY=0, which has to be said, it must not contain _carried
#   ARGUMENT_WHOLE=1                    with ARGUMENT_CARRY, the control: the question is recoloured as the demonstrations are and nothing is carried over. The name has to contain
#                                       _recoloured and not _carried
#   ARGUMENT_PRICE=0.001                what naming a colour costs in the loss; 0.001 unless set
# and with SOURCE=mdlARC_neo_argument_centred, besides those four:
#   ARGUMENT_CENTRE=1                   what all pairs share is taken off before a place asks for its colour. Without it every place names none from the fifth epoch on, as in
#                                       neo_on_arc_rearc_colour_carried_s42. The name has to contain _centred
#   ARGUMENT_START=<checkpoint>         begins from epoch N of the same run without the colour place and with the same training seed, which is the control from there on (src/argument_start.py); the
#                                       whole path of a kept checkpoint, tiny.epochN.pt. It needs ARGUMENT_CENTRE=1. The name has to contain _fromN, as in _from100
# A run that stopped goes on from its last checkpoint with mdlarc_neo_go_on.sh <name> <GPU>.
set -e
unset ${!MDLARC_NEO_@}      # a switch left over in the calling shell would pass every check below and train something the name does not say; the switches of a run are set at the end
[ "$2" -ge 0 ] && [ "$2" -le 3 ] || { echo "GPU 0 to 3 only"; exit 1; }
[ "$3" = base ] || [ "$3" = rearc ] || { echo "setting base or rearc"; exit 1; }
[ "$4" = codes ] || [ "$4" = vectors ] || { echo "program codes or vectors"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; W=$E/mdl_work/$1; A=$E/mdl_work/repro_rearc/assets
[ -d $W ] && { echo "$W exists"; exit 1; }
# The memory of a GPU under evaluation swings by tens of GiB, so a single reading says little; ask who holds it as well.
[ -n "$BESIDE" ] || for P in $(pgrep -u "$(id -u)" -f "launch_run.py --config"); do grep -qz "^CUDA_VISIBLE_DEVICES=${U[$2]}" /proc/$P/environ 2>/dev/null && { echo "GPU $2 is held by pid $P"; exit 1; }; done
[[ $1 == *rules* && ! ${OUTPUT_RULES:-0} =~ [1-9] ]] && { echo "$1 is named for the output rules, but OUTPUT_RULES is not set"; exit 1; }
if [[ $1 == *spliced* ]]; then [[ ${SPLICED:-0} =~ [1-9] ]] || { echo "$1 is named for spliced programs, but SPLICED is not set"; exit 1; }
else [ -z "$SPLICED$SPLICED_PLACE" ] || { echo "SPLICED or SPLICED_PLACE is set, but the name $1 does not say spliced"; exit 1; }; fi
if [[ $1 == *spliced_off* ]]; then [ "$SPLICED_PLACE" = off ] || { echo "$1 is named for the control, but SPLICED_PLACE is not off"; exit 1; }
else [ "$SPLICED_PLACE" != off ] || { echo "SPLICED_PLACE=off is the control, but the name $1 does not say spliced_off"; exit 1; }; fi
if [[ $1 == *_past* ]]; then [ "$PROGRAM_PAST" = 1 ] || { echo "$1 is named for the codes before, but PROGRAM_PAST is not 1"; exit 1; }
else [ -z "$PROGRAM_PAST" ] || { echo "PROGRAM_PAST is set, but the name $1 does not say past"; exit 1; }; fi
if [[ $1 == *_bank* ]]; then [[ ${BANK:-0} =~ ^[1-9][0-9]*$ ]] || { echo "$1 is named for the bank, but BANK is not a number of questions a batch"; exit 1; }
else [ -z "$BANK$BANK_WEIGHT" ] || { echo "BANK or BANK_WEIGHT is set, but the name $1 does not say bank"; exit 1; }; fi
if [ "$3" = rearc ] && [ -n "$BANK" ] && [ -z "$PARTS" ]; then
  [ -n "$BANK_WEIGHT" ] && [ -z "$SPLICED" ] || { echo "BANK with rearc stands beside the ordinary sequences: it needs BANK_WEIGHT (SOURCE=mdlARC_neo_bank_beside) and no SPLICED"; exit 1; }
fi
if [[ $1 == *all6* ]]; then [ "$PROGRAM_READ" = all ] || { echo "$1 is named for reading all six codes in every iteration, but PROGRAM_READ is not all"; exit 1; }
else [ "$PROGRAM_READ" != all ] || [ -n "$PROGRAM_LENGTH" ] || { echo "PROGRAM_READ=all is set, but the name $1 does not say all6"; exit 1; }; fi
if [[ $1 == *choice_then_act* ]]; then [ "$PARTS" = list ] || { echo "$1 is named for halves asked apart, but PARTS is not list"; exit 1; }
elif [[ $1 == *_told* ]]; then [ "$PARTS" = told ] || { echo "$1 is named for the control that is told the halves, but PARTS is not told"; exit 1; }
else [ -z "$PARTS$PARTS_SHARE$TWO_GRIDS" ] || { echo "PARTS, PARTS_SHARE or TWO_GRIDS is set, but the name $1 says neither choice_then_act nor told"; exit 1; }; fi
if [ -n "$PARTS" ]; then [[ ${TWO_GRIDS:-0} =~ ^[1-9][0-9]*$ && $PARTS_SHARE =~ ^0?\.[0-9]*[1-9][0-9]*$ ]] || { echo "PARTS needs TWO_GRIDS, a number of questions a batch, and PARTS_SHARE between 0 and 1"; exit 1; }; fi
if [[ $1 == *_practice* ]]; then [[ ${PRACTICE:-0} =~ [1-9] ]] || { echo "$1 is named for practice, but PRACTICE is not set"; exit 1; }
else [ -z "$PRACTICE$PRACTICE_WEIGHT$SPLICED_FROM$SPLICED_KINDS" ] || { echo "PRACTICE, PRACTICE_WEIGHT, SPLICED_FROM or SPLICED_KINDS is set, but the name $1 does not say practice"; exit 1; }; fi
if [[ $1 == *_added* ]]; then [ "$SPLICED_ADD" = 1 ] || { echo "$1 is named for added sequences, but SPLICED_ADD is not 1"; exit 1; }
else [ -z "$SPLICED_ADD$SPLICED_ADD_WEIGHT" ] || { echo "SPLICED_ADD or SPLICED_ADD_WEIGHT is set, but the name $1 does not say _added"; exit 1; }; fi
if [[ $1 == *_colour* ]]; then [ "$ARGUMENT" = colour ] && [[ $ARGUMENT_CARRY =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] || { echo "$1 is named for a colour beside every code, but ARGUMENT is not colour or ARGUMENT_CARRY not a share"; exit 1; }
else [ -z "$ARGUMENT$ARGUMENT_CARRY$ARGUMENT_PRICE$ARGUMENT_WHOLE$ARGUMENT_CENTRE$ARGUMENT_START" ] || { echo "ARGUMENT, ARGUMENT_CARRY, ARGUMENT_PRICE, ARGUMENT_WHOLE, ARGUMENT_CENTRE or ARGUMENT_START is set, but the name $1 does not say _colour"; exit 1; }; fi
if [[ $1 == *_centred* ]]; then [ "$ARGUMENT_CENTRE" = 1 ] || { echo "$1 is named for taking off what all pairs share, but ARGUMENT_CENTRE is not 1"; exit 1; }
else [ -z "$ARGUMENT_CENTRE" ] || { echo "ARGUMENT_CENTRE is set, but the name $1 does not say _centred"; exit 1; }; fi
if [[ $1 =~ _from([0-9]+)(_|$) ]]; then N=${BASH_REMATCH[1]}
  [[ $ARGUMENT_START =~ ^/.*\.epoch0*$N\.pt$ ]] && [ -f "$ARGUMENT_START" ] && [ "$ARGUMENT_CENTRE" = 1 ] || { echo "$1 is named for a start at epoch $N of another run: ARGUMENT_START has to be the whole path of its tiny.epoch$N.pt, and ARGUMENT_CENTRE 1"; exit 1; }
else [ -z "$ARGUMENT_START" ] || { echo "ARGUMENT_START is set, but the name $1 does not say _from<epoch>"; exit 1; }; fi
if [[ $1 == *_recoloured* ]]; then [ "$ARGUMENT_WHOLE" = 1 ] && [[ $ARGUMENT_CARRY =~ [1-9] ]] || { echo "$1 is named for the control, but ARGUMENT_WHOLE is not 1 or ARGUMENT_CARRY not above 0"; exit 1; }
else [ -z "$ARGUMENT_WHOLE" ] || { echo "ARGUMENT_WHOLE is set, but the name $1 does not say _recoloured"; exit 1; }; fi
if [[ $1 == *_carried* ]]; then [[ $ARGUMENT_CARRY =~ [1-9] && -z $ARGUMENT_WHOLE ]] || { echo "$1 is named for carried programs, but ARGUMENT_CARRY is 0 or not set, or ARGUMENT_WHOLE is set"; exit 1; }
else [[ ! $ARGUMENT_CARRY =~ [1-9] || -n $ARGUMENT_WHOLE ]] || { echo "ARGUMENT_CARRY is set, but the name $1 does not say _carried"; exit 1; }; fi
if [ -n "$SPLICED_ADD" ]; then
  [[ ${SPLICED:-0} =~ [1-9] ]] && [ "${PROGRAM_WRITE:-end}" = end ] || { echo "SPLICED_ADD=1 needs SPLICED and PROGRAM_WRITE=end"; exit 1; }
fi
if [ -n "$PROGRAM_CODES" ]; then
  [[ $PROGRAM_CODES =~ ^[1-9][0-9]*$ ]] || { echo "PROGRAM_CODES is a number of codes an iteration, not '$PROGRAM_CODES'"; exit 1; }
  [[ $1 =~ slots([0-9]+) && ${BASH_REMATCH[1]} = "$PROGRAM_CODES" && ${1/slots$PROGRAM_CODES/} != *slots* ]] || { echo "PROGRAM_CODES=$PROGRAM_CODES is set, but the name $1 does not say slots$PROGRAM_CODES"; exit 1; }
else [[ $1 != *slots* ]] || { echo "$1 is named for several codes an iteration, but PROGRAM_CODES is not set"; exit 1; }; fi
if [ "${PROGRAM_CODES:-1}" != 1 ]; then
  [ "${PROGRAM_READ:-step}" = step ] && [ "${PROGRAM_WRITE:-end}" = end ] && [ -z "$PROGRAM_PAST" ] && [ "${7:-1}" = 1 ] || { echo "PROGRAM_CODES=$PROGRAM_CODES needs PROGRAM_READ=step, PROGRAM_WRITE=end, no PROGRAM_PAST and 1 as <programs a pair>"; exit 1; }
fi
RULES=${OUTPUT_RULES:-0}; C=$E/${SOURCE:-mdlARC_neo_program}
[[ $RULES =~ ^(0(\.[0-9]+)?|1(\.0+)?|\.[0-9]+)$ ]] || { echo "OUTPUT_RULES is a share between 0 and 1, not '$RULES'"; exit 1; }
if [[ $RULES =~ [1-9] ]]; then
  [ -f $C/src/output_rules.py ] || { echo "$C has no src/output_rules.py; OUTPUT_RULES=$RULES would do nothing"; exit 1; }
  [ "$3" = base ] || { echo "OUTPUT_RULES with rearc is not ready: grids enlarged more one way than the other distort quarter turns and diagonal flips"; exit 1; }
fi
for V in PROGRAM_READ PROGRAM_LENGTH PROGRAM_WRITE PROGRAM_FEED PROGRAM_LEFT PROGRAM_SLOTS PROGRAM_WRITE_LOOPS PROGRAM_PAST PROGRAM_CODES SPLICED SPLICED_PLACE BANK BANK_WEIGHT TWO_GRIDS PARTS PARTS_SHARE PRACTICE PRACTICE_WEIGHT SPLICED_FROM SPLICED_KINDS SPLICED_ADD SPLICED_ADD_WEIGHT ARGUMENT ARGUMENT_CARRY ARGUMENT_WHOLE ARGUMENT_PRICE ARGUMENT_CENTRE ARGUMENT_START; do
  [ -z "${!V}" ] || grep -q "MDLARC_NEO_$V\"" $C/src/common.py || { echo "$C does not know $V; it would do nothing"; exit 1; }
done
[ "$PROGRAM_WRITE" != executed ] || grep -q '"executed"' $C/src/common.py || { echo "$C does not know PROGRAM_WRITE=executed"; exit 1; }
[ "$PROGRAM_WRITE" = executed ] || [ -z "$PROGRAM_LEFT$PROGRAM_SLOTS$PROGRAM_WRITE_LOOPS" ] || { echo "PROGRAM_LEFT, PROGRAM_SLOTS and PROGRAM_WRITE_LOOPS need PROGRAM_WRITE=executed"; exit 1; }
if [ "$3" = base ]; then NEED=$((55 * ${10:-32} / 32)); else NEED=$((44 * ${10:-16} / 16)); fi
[ "$PROGRAM_WRITE" != executed ] || NEED=$((NEED * 5 / 4)); [ $NEED -lt 14 ] && NEED=14
[ -z "$PRACTICE" ] || NEED=$((NEED * 9 / 8))
[ -z "$SPLICED_ADD" ] || NEED=$((NEED * 5 / 4))
[ -z "$BANK_WEIGHT" ] || NEED=$((NEED * 9 / 8))
[ -z "$PARTS" ] || NEED=$((NEED * 11 / 8))
[ "${9:-0}" = 0 ] && [ "${VIEWS:-80}" = 80 ] && [ $NEED -lt 57 ] && NEED=57
FREE=$(($(nvidia-smi --id=${U[$2]} --query-gpu=memory.free --format=csv,noheader,nounits) / 1024))
[ $FREE -ge $NEED ] || { echo "GPU $2 has $FREE GiB free, this run needs $NEED"; exit 1; }
rsync -a --exclude runs --exclude assets --exclude __pycache__ $C/ $W/
ln -sfn $E/mdlARC/assets_tmp $W/assets_tmp
mkdir -p $W/specs/neo
if [ "$3" = rearc ]; then
  mkdir -p $W/assets; cp $A/challenges.json $A/solutions.json $W/assets/; ln -s $A/rearc_challenges.json $W/assets/rearc_challenges.json
fi
$E/venv_mdl211/bin/python - "$1" "$3" "${8:-330}" "${9:-0}" "${10:-}" "${11:-}" "${12:-42}" "${VIEWS:-80}" <<'PY'
import json, sys
from pathlib import Path
E = Path("/data/minjun_dev/toy-NEO/arc/external"); name, setting, epochs, skip, batch, accumulate, seed, views = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1", sys.argv[5], sys.argv[6], int(sys.argv[7]), int(sys.argv[8])
source, default = (E / "mdlARC/specs/data_squeeze/arc1_d384x6.json", (32, 2)) if setting == "base" else (Path("/home/minjun_dev/toy-NEO/configs/arc_mdl/repro_rearc_b16.json"), (16, 4))
d = json.loads(source.read_text())
d["run_name"] = name.replace("_", "-") + f"-d384-e{epochs}"
d["defaults"].update(epochs=epochs, batch_size=int(batch or default[0]), gradient_accumulation_steps=int(accumulate or default[1]), seed=seed)
d["pretrain"]["epochs"] = epochs
d["skip_evals"] = skip
d["eval_defaults"]["inference_rescore"] = False
if setting == "rearc":
    d["skip_data_build"] = True
    d["eval_defaults"]["batch_size"] = 96
if views != 80:
    d["eval_defaults"].update(max_augments=views, batch_size=32)
d["evals"] = {} if skip else {"final": {"checkpoint": "pretrain.final", "mode": "full-decode"}}
(E / "mdl_work" / name / "specs/neo" / f"{name}.json").write_text(json.dumps(d, indent=2))
PY
cd $W
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=${7:-1} MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=$4 MDLARC_NEO_BOOK_ENTRIES=${5:-512} MDLARC_NEO_BOOK_SIZE=${6:-32} MDLARC_NEO_OUTPUT_RULES=$RULES
for V in PROGRAM_READ PROGRAM_LENGTH PROGRAM_WRITE PROGRAM_FEED PROGRAM_LEFT PROGRAM_SLOTS PROGRAM_WRITE_LOOPS PROGRAM_PAST PROGRAM_CODES SPLICED SPLICED_PLACE BANK BANK_WEIGHT TWO_GRIDS PARTS PARTS_SHARE PRACTICE PRACTICE_WEIGHT SPLICED_FROM SPLICED_KINDS SPLICED_ADD SPLICED_ADD_WEIGHT ARGUMENT ARGUMENT_CARRY ARGUMENT_WHOLE ARGUMENT_PRICE ARGUMENT_CENTRE ARGUMENT_START; do [ -z "${!V}" ] || export MDLARC_NEO_$V=${!V}; done
$E/venv_mdl211/bin/python -c 'import json, os, sys; json.dump({k: v for k, v in sorted(os.environ.items()) if k.startswith("MDLARC_NEO_")}, open(sys.argv[1], "w"), indent=1)' specs/neo/$1.environment.json; echo >> specs/neo/$1.environment.json
MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} nohup $E/venv_mdl211/bin/python launch_run.py --config specs/neo/$1.json > $R/$1.log 2>&1 &
echo "$1 ($3; program of $4, ${5:-512} entries of ${6:-32} dimensions, ${7:-1} program$([ "${7:-1}" = 1 ] || echo s) a pair; output rules $RULES; read ${PROGRAM_READ:-step}, written ${PROGRAM_WRITE:-end}, fed ${PROGRAM_FEED:-code}, length ${PROGRAM_LENGTH:-0}${PROGRAM_LEFT:+, left $PROGRAM_LEFT}${PROGRAM_SLOTS:+, slots $PROGRAM_SLOTS}${PROGRAM_WRITE_LOOPS:+, write loops $PROGRAM_WRITE_LOOPS}${PROGRAM_PAST:+, past $PROGRAM_PAST}${PROGRAM_CODES:+, codes an iteration $PROGRAM_CODES}${SPLICED:+, spliced $SPLICED placed ${SPLICED_PLACE:-first}}${BANK:+, bank $BANK${BANK_WEIGHT:+ beside the batch with weight $BANK_WEIGHT}}${PARTS:+, halves of ARC rules ($PARTS): $TWO_GRIDS a batch with $PARTS_SHARE of the loss}${PRACTICE:+, practice $PRACTICE of weight ${PRACTICE_WEIGHT:-4}, joined from epoch ${SPLICED_FROM:-0}}${SPLICED_ADD:+, added beside the ordinary ones with weight ${SPLICED_ADD_WEIGHT:-1}}${ARGUMENT:+, a $ARGUMENT beside every code, $([ -z "$ARGUMENT_WHOLE" ] && echo "carried between two recolourings" || echo "whole sequences recoloured") in $ARGUMENT_CARRY, price ${ARGUMENT_PRICE:-0.001}}${ARGUMENT_CENTRE:+, what all pairs share taken off}${ARGUMENT_START:+, begun from $ARGUMENT_START}) on GPU $2 pid $!"
