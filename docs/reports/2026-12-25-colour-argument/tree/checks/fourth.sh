cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh; T=$S/mdlARC_neo_argument
go() { local name=$1; shift; room > /dev/null && env $BASIC "$@" > $S/logs/$name.log 2>&1; echo "$name $? $(tail -1 $S/logs/$name.log | cut -c1-180)"; }
B="MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8"; A="MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1"
SP="MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_PLACE=off MDLARC_NEO_PRACTICE=1 MDLARC_NEO_SPLICED_FROM=1 MDLARC_NEO_SPLICED_ADD=1"
mkdir -p $S/out; tr() { local name=$1 setting=$2; shift 2; rm -rf $S/out/$name; go train_$name $B "$@" timeout 900 $PY -B train_check.py $T $setting $S/out/$name; rm -rf $S/out/$name; }
go program_16x32_on MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_BOOK_ENTRIES=16 MDLARC_NEO_BOOK_SIZE=32 timeout 600 $PY -B program_check.py $T/src
tr base_carried base $A
tr base_uncarried base MDLARC_NEO_ARGUMENT=colour
tr base_off base MDLARC_NEO_ARGUMENT=off
tr rearc_carried rearc $A
tr base_half_added_practice base MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=0.5 $SP
tr rearc_carried_spliced_added rearc $A MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_ADD=1
echo done
