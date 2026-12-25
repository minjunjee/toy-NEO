cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh; T=$S/mdlARC_neo_argument
SP="MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_PLACE=off MDLARC_NEO_PRACTICE=1 MDLARC_NEO_SPLICED_FROM=1 MDLARC_NEO_SPLICED_ADD=1"
A="MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1"
room && env $BASIC $A timeout 900 $PY -B argument_check.py $T neo_on_arc_base_s42 > $S/logs/argument_base.log 2>&1; echo "argument base $?"; tail -1 $S/logs/argument_base.log | cut -c1-200
room && env $BASIC $A MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8 timeout 900 $PY -B program_check.py $T/src > $S/logs/program_on.log 2>&1; echo "program check on $?"; tail -1 $S/logs/program_on.log | cut -c1-200
