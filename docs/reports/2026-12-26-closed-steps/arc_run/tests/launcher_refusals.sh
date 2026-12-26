#!/bin/bash
# launcher_refusals.sh     what mdlarc_neo_lists_run.sh refuses. Always with ONLY_FILES=1 and in the test folder, so nothing is ever started and the real run folders are not touched, also when a refusal fails.
# Needs the files of one earlier call for $N in $T/work. NOT covered here, because it needs the real folders or a real start: other settings without _x<word>, a held card, too little free memory.
B=$(cd "$(dirname "$0")/.." && pwd); T=${T:-/data/minjun_dev/toy-NEO/closed_steps_test}; N=neo_on_arc_base_spliced_off_bank_all6_many_lists_from200_s42; X=${N/_s42/_xno_s42}; export ONLY_FILES=1 MDL_WORK=$T/work MDL_RUNS=$T/runs; bad=0
no() { local w=$1; shift; local o; o=$(env "$@" 2>&1); local r=$?; [ $r != 0 ] && grep -q "$w" <<< "$o" && echo "ok     refused: $(tail -1 <<< "$o" | cut -c1-170)" || { echo "WRONG  exit $r: $(tail -1 <<< "$o")"; bad=1; }; }
R=$B/mdlarc_neo_lists_run.sh
no "GPU 0 to 3 only" $R $X 4;  no "the name is" $R neo_on_arc_base_spliced_off_bank_all6_many_s42 2;  no "the name is" $R ${N/from200/from200b} 2
no "HALF and PASTE" HALF=2 $R $X 2;  no "exists" $R $N 2;  no "no checkpoint to begin from" START=/nowhere.pt $R $X 2;  no "not finished" POOL=$T/runs $R $X 2
touch $T/runs/$X.log; no "holds a run or a log" $R $X 2; rm $T/runs/$X.log
no "no " $R ${N/_s42/_s43} 2
[ ! -e $T/work/$X ] && echo "ok     none of them made a folder" || { echo "WRONG  $T/work/$X was made"; bad=1; }; exit $bad
