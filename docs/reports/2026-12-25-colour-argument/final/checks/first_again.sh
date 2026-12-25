# the builder's checks on the final tree: the choice, the pairs' programs, the real training function, digests against the old tree. One process at a time
. $(dirname $0)/../env.sh; cd $F/checks
A="MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1"; B="MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8"
SP="MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_PLACE=off MDLARC_NEO_PRACTICE=1 MDLARC_NEO_SPLICED_FROM=1 MDLARC_NEO_SPLICED_ADD=1"
tr() { local name=$1 setting=$2; shift 2; rm -rf $F/out/$name; go train_$name $B "$@" timeout 900 $PY -B train_check.py $T $setting $F/out/$name; [ -n "$KEEP" ] || rm -rf $F/out/$name; }
go program_16x32_off MDLARC_NEO_BOOK_ENTRIES=16 MDLARC_NEO_BOOK_SIZE=32 timeout 600 $PY -B program_check.py $T/src
tr base_uncarried base MDLARC_NEO_ARGUMENT=colour
tr base_off base MDLARC_NEO_ARGUMENT=off
tr rearc_carried rearc $A
tr rearc_whole rearc $A MDLARC_NEO_ARGUMENT_WHOLE=1
tr base_half_added_practice base MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=0.5 $SP
tr rearc_carried_spliced_added rearc $A MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_ADD=1
go argument_rearc_added_practice $A $SP timeout 1200 $PY -B argument_check.py $T neo_on_arc_rearc_spliced_off_added_practice_s42 120
echo done
