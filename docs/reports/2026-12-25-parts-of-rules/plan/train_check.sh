#!/bin/bash
# train_check.sh <off|list|told> <codes|vectors> <steps a batch> <all|step> <spliced 0.33|0> [tree]   the project's own training check (tiny model, 30 smallest tasks, at most 3 GiB), GPU 2
D=$(cd $(dirname $0) && pwd); O=$D/out/train_$1_$2_$4_$5; rm -rf $O; export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=$2 MDLARC_NEO_PROGRAM_READ=$4 MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8 MDLARC_NEO_OUTPUT_RULES=0 MDLARC_NEO_BANK=12
[ $5 = 0 ] || export MDLARC_NEO_SPLICED=$5 MDLARC_NEO_SPLICED_PLACE=off
[ $1 = off ] || export MDLARC_NEO_TWO_GRIDS=$3 MDLARC_NEO_PARTS=$1 MDLARC_NEO_PARTS_SHARE=0.14
nice -n 10 timeout 1200 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -I -B /home/minjun_dev/toy-NEO/scripts/arc/external/mdlarc_neo_program_train_check.py ${6:-$D/tree} base $O; X=$?; rm -rf $O; exit $X
