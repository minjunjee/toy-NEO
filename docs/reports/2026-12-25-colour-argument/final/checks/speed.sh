# a pass without the switch, with it, and in the control, in turn, three times over (the neighbour on the GPU disturbs all three alike)
. $(dirname $0)/../env.sh; O="MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32"; A="$O MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1"
for i in 1 2 3; do room > /dev/null; for s in "$O" "$A" "$A MDLARC_NEO_ARGUMENT_WHOLE=1"; do env $BASIC $s $PY -B $F/checks/step_time.py $T 2>&1 | tail -1; done; done; echo done
