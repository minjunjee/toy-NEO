# the marks tried: a tiny network with colours, then today's runs of the best setting. After second.sh
. $(dirname $0)/../env.sh; M=$F/marks
m() { local name=$1; shift; env "$@" > $F/logs/$name.log 2>&1; echo "$name $? $(TZ=Asia/Seoul date +%H:%M) $(tail -1 $F/logs/$name.log | cut -c1-300)"; }
(cd $F/review; go network MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32 MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1 $PY -B network_test.py $T)
TINY="SRC=$T/src PRETRAIN=$F/review/runs/whole/pretrain MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1 OUT=$F/out/tiny TASKS=40"
m marks_tiny $TINY $M/run.sh tiny marks.py
m whole_tiny $TINY $M/run.sh tiny whole.py
m parts_tiny $TINY $M/run.sh tiny parts.py
for r in neo_on_arc_rearc_s42 neo_once_rearc neo_on_arc_rearc_all6_s42; do m marks_$r $M/run.sh $r marks.py; done
echo done
