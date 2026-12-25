#!/bin/bash
# run.sh <run> <GPU 0-3> <script.py> [arguments]     a script of this folder, or of another one if its name has a slash, on a trained run and under the switches the run was trained with
#   run.sh neo_on_arc_base_spliced_off_s42 2 measure_operations.py 40                      results in docs/reports/neo-on-arc, or in the folder after --out
# check.py               does this folder read, run and write the run's programs as the run itself does? Ask it first of a new kind of run
# measure_operations.py  one fixed program an operation, on new grids of tasks that never met it; with "40 <earlier run>" the programs that run had            early_gate.py  the same in a minute, turns and exchanges only
# library.py             a library of unnamed programs, found by running them                         library_bank.py  the same for a run that practised the bank      ordinary_use.py  which tasks one of them explains
# chain_greedy.py        lists of operations, every grid in between really written                     built.py  one unseen step: a rule and an operation shown as one pair (split.py: the search)
# one_new_step.py        the same with the library in place of the 52 known operations, also when the second step was never practised: what is left of a task when one step is new?
# write_lists.py         writes tasks as lists of library programs, at most one step of a task's own, and says which list is believed; built questions, false libraries and the ceiling (hand_lists.json, made by hand_lists.py)
# new_tasks.py           tasks the run never learned, answered by the codes it has: read, known programs, programs joined from two, any six codes, free vectors        kept_tasks.py  what learning new tasks did to the known ones
# known_lists.py         evaluation tasks a run never learned, written with up to three of its known programs, first the eleven that lists of the 27 practised kinds can write; library_bank.py first
# names.py              for the reader: what each program of an accepted list does
# test_loader.py         on the CPU and without this file: the training batches with the bank's questions. All of them stand on trained.py, which says how to load, read, run and write
#   CKPT=tiny.epoch100.pt run.sh neo_on_arc_base_spliced_off_all6_s42 0 measure_operations.py          a checkpoint in the middle of training
[ $# -ge 3 ] && [[ $2 =~ ^[0-3]$ ]] || { echo "run.sh <run> <GPU 0-3> <script.py> [arguments]"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
H=$(cd "$(dirname "$0")" && pwd); E=/data/minjun_dev/toy-NEO/arc/external; W=$E/mdl_work/$1; F=$W/specs/neo/$1.environment.json
[ -d "$W/src" ] || { echo "no run $W"; exit 1; }
FREE=$(($(nvidia-smi --id=${U[$2]} --query-gpu=memory.free --format=csv,noheader,nounits) / 1024)); [ $FREE -ge 8 ] || { echo "GPU $2 has $FREE GiB free, this needs 8"; exit 1; }
if [ -f "$F" ]; then while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' "$F")
else export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=${PROGRAM:-codes} MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32; fi   # runs before 23 December 20:59 wrote none; PROGRAM=vectors before run.sh for one without a codebook
export CUDA_VISIBLE_DEVICES=${U[$2]} OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$H
[[ $3 == */* ]] && S=$3 || S=$H/$3
exec $E/venv_mdl211/bin/python -B "$S" "$1" "${@:4}"
