# the extended training check on the final tree, one process at a time, at most 2.9 GiB each: checks.sh <GPU 0, 2 or 3>
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 x GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
export CUDA_VISIBLE_DEVICES=${U[$1]} OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python; F=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/final; T=$F/tree; O=$F/work/out; L=$F/logs; cd $F/checks; mkdir -p $O
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8
one() { local name=$1 setting=$2; shift 2; [ -z "$ONLY" ] || [[ $name =~ $ONLY ]] || return 0
  for i in $(seq 60); do [ $(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader,nounits) -ge 9500 ] && break; sleep 10; done
  rm -rf $O/$name; env "$@" timeout 900 $PY -B train_check.py $T $setting $O/$name > $L/check_$name.log 2>&1; echo "$name $? $(TZ=Asia/Seoul date +%H:%M) $(tail -1 $L/check_$name.log | cut -c1-250)"; }
A="MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1"; C=MDLARC_NEO_ARGUMENT_CENTRE=1; S=MDLARC_NEO_ARGUMENT_START; P="MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_PLACE=off MDLARC_NEO_PRACTICE=1 MDLARC_NEO_SPLICED_FROM=1 MDLARC_NEO_SPLICED_ADD=1"
one off_rearc rearc MDLARC_NEO_ARGUMENT=off
one off_base base MDLARC_NEO_ARGUMENT=off
one carried_rearc rearc $A
one carried_base base $A
one whole_rearc rearc $A MDLARC_NEO_ARGUMENT_WHOLE=1
one centre_rearc rearc $A $C
one centre_base base $A $C
one centre_whole_rearc rearc $A $C MDLARC_NEO_ARGUMENT_WHOLE=1
one centre_added_practice_rearc rearc $A $C $P
one begun_rearc rearc $A $C CHECK_EPOCHS=5 $S=$O/off_rearc/tiny.epoch02.pt
one begun_base base $A $C CHECK_EPOCHS=5 $S=$O/off_base/tiny.epoch02.pt
one begun_whole_rearc rearc $A $C MDLARC_NEO_ARGUMENT_WHOLE=1 CHECK_EPOCHS=5 $S=$O/off_rearc/tiny.epoch02.pt
echo done
