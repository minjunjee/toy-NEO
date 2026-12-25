cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh; T=$S/mdlARC_neo_argument; W=/data/minjun_dev/toy-NEO/arc/external/mdl_work; R=/data/minjun_dev/toy-NEO/runs_mdlarc
go() { local name=$1; shift; room > /dev/null && env $BASIC "$@" > $S/logs/$name.log 2>&1; echo "$name $? $(TZ=Asia/Seoul date +%H:%M) $(tail -1 $S/logs/$name.log | cut -c1-300)"; }
go marks_tiny MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1 MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8 timeout 900 $PY -B marks.py $T/src $S/out/base_carried/tiny.pt $S/out/marks_tiny.json 60
for s in 42 43; do go marks_base_s$s timeout 900 $PY -B marks.py $W/neo_on_arc_base_s$s/src $R/neo-on-arc-base-s$s-d384-e330/pretrain/tiny.pt $S/out/marks_base_s$s.json; done
echo done
