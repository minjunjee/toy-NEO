# the small world with two colours a rule, carried against the control, two seeds each; after second.sh and the marks
. $(dirname $0)/../env.sh; cd $F/checks
L="MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=32 MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1"
for s in 0 1; do go two_carried_s$s $L timeout 1500 $PY -B two_colours.py $T/src $F/out/two_carried_s$s.json --carry 1 --seed $s
  go two_whole_s$s $L MDLARC_NEO_ARGUMENT_WHOLE=1 timeout 1500 $PY -B two_colours.py $T/src $F/out/two_whole_s$s.json --carry 1 --whole --seed $s; done
echo done
