#!/bin/bash
# the floor: the same search on the first 80 tasks with the code at every place taken from another program
cd "$(dirname "$0")"; O=$PWD/out
go() { local N=${2%.py}-$1; [ "$4" = shuffled ] && N=$N-shuffled; for i in $(seq 1 60); do ./run.sh $1 $2 "${@:3}" --out $O > $O/$N.log 2>&1; X=$?; [ "$(head -c 5 $O/$N.log)" = "GPU 1" ] || break; sleep 60; done; echo "$1 $2 ${@:3} $X $(TZ=Asia/Seoul date +%H:%M)" >> $O/done; }
B=neo_on_arc_base_spliced_off_bank_all6_s42; N=neo_on_arc_base_all6_s42; A=neo_on_arc_rearc_all6_s42
go $A own_lists.py 80 shuffled
