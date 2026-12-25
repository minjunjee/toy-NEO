cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh; T=$S/mdlARC_neo_argument
ORIG=/home/minjun_dev/toy-NEO/scripts/arc/external/mdlarc_neo_program_check.py; sed 's/set_per_process_memory_fraction(0.1) /set_per_process_memory_fraction(0.055) /' $ORIG > $S/work/original_check.py
go() { local name=$1; shift; room > /dev/null && env $BASIC "$@" > $S/logs/$name.log 2>&1; echo "$name $? $(tail -1 $S/logs/$name.log | cut -c1-180)"; }
go program_64x8_old_tree_old_check MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8 timeout 600 $PY -B $S/work/original_check.py $S/old/src
go program_64x32_old_tree_old_check MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=32 timeout 600 $PY -B $S/work/original_check.py $S/old/src
go program_64x32_off MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=32 timeout 600 $PY -B program_check.py $T/src
go program_64x32_on MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=32 timeout 600 $PY -B program_check.py $T/src
