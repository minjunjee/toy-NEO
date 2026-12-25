#!/bin/bash
# after the lists of neo_on_arc_rearc_s42: the base run with the 22 kinds practised, then the finished codes-together run of the best setting, then the rest. One after the other, never two at once
cd "$(dirname "$0")"; O=$PWD/out
go() { local N=${2%.py}-$1; for i in $(seq 1 60); do ./run.sh $1 $2 "${@:3}" --out $O > $O/$N.log 2>&1; X=$?; [ "$(head -c 5 $O/$N.log)" = "GPU 1" ] || break; sleep 60; done; echo "$1 $2 $X $(TZ=Asia/Seoul date +%H:%M)" >> $O/done; }
B=neo_on_arc_base_spliced_off_bank_all6_s42; N=neo_on_arc_base_all6_s42; P=neo_on_arc_rearc_spliced_off_s42; A=neo_on_arc_rearc_all6_s42
go neo_on_arc_rearc_s42 own_lists.py 160; go $B programs.py; go $B operations.py 60; go $B steps_use.py
while [ ! -f /data/minjun_dev/toy-NEO/runs_mdlarc/${A//_/-}-d384-e330/pretrain/tiny.pt ]; do case $((K++)) in 0) go $P programs.py;; 1) go $P operations.py 60;; 2) go $P steps_use.py;; *) sleep 60;; esac; [ ${K:-0} -gt 60 ] && break; done
go $A programs.py; go $A operations.py; go $A steps_use.py; go $A own_lists.py 160
case ${K:-0} in 0) go $P programs.py; go $P operations.py 60; go $P steps_use.py;; 1) go $P operations.py 60; go $P steps_use.py;; 2) go $P steps_use.py;; esac
go $N programs.py; go $N operations.py 60; go $N steps_use.py; go $B own_lists.py 160; go $N own_lists.py 160
