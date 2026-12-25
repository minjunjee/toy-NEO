# the builder's checks on the final tree: the choice, the pairs' programs, the real training function, digests against the old tree. One process at a time
. $(dirname $0)/../env.sh; cd $F/checks
A="MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1"; B="MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8"
SP="MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_PLACE=off MDLARC_NEO_PRACTICE=1 MDLARC_NEO_SPLICED_FROM=1 MDLARC_NEO_SPLICED_ADD=1"
tr() { local name=$1 setting=$2; shift 2; rm -rf $F/out/$name; go train_$name $B "$@" timeout 900 $PY -B train_check.py $T $setting $F/out/$name; [ -n "$KEEP" ] || rm -rf $F/out/$name; }
go argument_base $A timeout 1200 $PY -B argument_check.py $T neo_on_arc_base_s42
KEEP=1 tr base_carried base $A
KEEP=1 tr base_whole base $A MDLARC_NEO_ARGUMENT_WHOLE=1
go program_16x32_on MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_BOOK_ENTRIES=16 MDLARC_NEO_BOOK_SIZE=32 timeout 600 $PY -B program_check.py $T/src
go program_16x32_off MDLARC_NEO_BOOK_ENTRIES=16 MDLARC_NEO_BOOK_SIZE=32 timeout 600 $PY -B program_check.py $T/src
tr base_uncarried base MDLARC_NEO_ARGUMENT=colour
tr base_off base MDLARC_NEO_ARGUMENT=off
tr rearc_carried rearc $A
tr rearc_whole rearc $A MDLARC_NEO_ARGUMENT_WHOLE=1
tr base_half_added_practice base MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=0.5 $SP
tr rearc_carried_spliced_added rearc $A MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_ADD=1
go argument_rearc_added_practice $A $SP timeout 1200 $PY -B argument_check.py $T neo_on_arc_rearc_spliced_off_added_practice_s42 120
export BATCHES=5
for re in "neo_on_arc_base_spliced_off_practice_s42 7" "neo_on_arc_rearc_spliced_off_added_practice_s42 120"; do set -- $re
  for t in old old tree; do o=$F/out/d_$t.pt; [ -f $o ] && o=$F/out/d_again.pt; d=$F/tree; [ $t = old ] && d=$OLD; room > /dev/null && timeout 1200 $PY -B $F/work/digest.py $d/src $1 $2 $o 2>&1 | tail -1 | cut -c1-260; done
  $PY -B $F/work/same.py $F/out/d_old.pt $F/out/d_again.pt $F/out/d_tree.pt; rm -f $F/out/d_*.pt
done
echo done
