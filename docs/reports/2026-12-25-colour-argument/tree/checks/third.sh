cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh; T=$S/mdlARC_neo_argument
go() { local name=$1; shift; room > /dev/null && env $BASIC "$@" > $S/logs/$name.log 2>&1; echo "$name $? $(tail -1 $S/logs/$name.log | cut -c1-180)"; }
B="MDLARC_NEO_BOOK_ENTRIES=16 MDLARC_NEO_BOOK_SIZE=32"
go program_16x32_old_tree_old_check $B timeout 600 $PY -B $S/work/original_check.py $S/old/src
go program_16x32_off $B timeout 600 $PY -B program_check.py $T/src
go program_16x32_on MDLARC_NEO_ARGUMENT=colour $B timeout 600 $PY -B program_check.py $T/src
