#!/bin/bash
# one after the other, never two at once: the finished best-setting run, then the one with practice, then the base setting
cd "$(dirname "$0")"; O=$PWD/out
go() { for i in $(seq 1 40); do ./run.sh $1 $2 "${@:3}" --out $O > $O/${2%.py}-$1.log 2>&1; [ "$(head -c 5 $O/${2%.py}-$1.log)" = "GPU 1" ] || break; sleep 60; done; echo "$1 $2 $? $(TZ=Asia/Seoul date +%H:%M)" >> $O/done; }
go neo_on_arc_rearc_s42 operations.py; go neo_on_arc_rearc_s42 steps_use.py; go neo_on_arc_rearc_s42 own_lists.py 399
R=neo_on_arc_rearc_spliced_off_s42; go $R programs.py; go $R operations.py; go $R steps_use.py
R=neo_on_arc_base_spliced_off_bank_all6_s42; go $R programs.py; go $R operations.py; go $R steps_use.py
R=neo_on_arc_base_all6_s42; go $R programs.py; go $R operations.py; go $R steps_use.py
