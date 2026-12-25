#!/bin/bash
# while the finished codes-together run of the best setting is awaited: the base run without practice; then that run; then the lists of the base runs. One after the other, never two at once
cd "$(dirname "$0")"; O=$PWD/out
go() { local N=${2%.py}-$1; [ "$4" = shuffled ] && N=$N-shuffled; for i in $(seq 1 60); do ./run.sh $1 $2 "${@:3}" --out $O > $O/$N.log 2>&1; X=$?; [ "$(head -c 5 $O/$N.log)" = "GPU 1" ] || break; sleep 60; done; echo "$1 $2 ${@:3} $X $(TZ=Asia/Seoul date +%H:%M)" >> $O/done; }
B=neo_on_arc_base_spliced_off_bank_all6_s42; N=neo_on_arc_base_all6_s42; A=neo_on_arc_rearc_all6_s42
go $N programs.py; go $N operations.py 60; go $N steps_use.py
for K in $(seq 1 60); do [ -f /data/minjun_dev/toy-NEO/runs_mdlarc/${A//_/-}-d384-e330/pretrain/tiny.pt ] && break; sleep 60; done
go $A programs.py; go $A operations.py; go $A steps_use.py; go $A own_lists.py 160
go $B own_lists.py 160; go $A own_lists.py 160 shuffled; go $N own_lists.py 160
