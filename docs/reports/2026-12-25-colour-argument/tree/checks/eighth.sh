cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh; T=$S/mdlARC_neo_argument
while ! grep -q "^done" $S/logs/seventh.log; do sleep 5; done; bash ninth.sh > $S/logs/ninth.log 2>&1
go() { local name=$1; shift; room > /dev/null && env $BASIC "$@" > $S/logs/$name.log 2>&1; echo "$name $? $(TZ=Asia/Seoul date +%H:%M) $(tail -1 $S/logs/$name.log | cut -c1-1100)"; }
L="MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=32 MDLARC_NEO_ARGUMENT=colour"
go learn_carried_sharp10 $L timeout 1500 $PY -B learn.py $T/src $S/out/learn_carried_sharp10.json --steps 1500 --carry 1 --sharp 10
go learn_carried_free $L MDLARC_NEO_ARGUMENT_PRICE=0 timeout 1500 $PY -B learn.py $T/src $S/out/learn_carried_free.json --steps 1500 --carry 1
go learn_half $L timeout 1500 $PY -B learn.py $T/src $S/out/learn_half.json --steps 1500 --carry 0.5
echo done
