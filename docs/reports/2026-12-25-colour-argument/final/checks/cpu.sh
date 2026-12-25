# everything that needs no GPU: the reviewer's data, digest, program, edge and rounding tests, and the builder's full precision comparison with the old tree
. $(dirname $0)/../env.sh; export CUDA_VISIBLE_DEVICES=; cd $F/review
A="MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32 MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1"; O="MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32"
run() { local name=$1; shift; env $BASIC "$@" > $F/logs/$name.log 2>&1; echo "$name $? $(TZ=Asia/Seoul date +%H:%M) $(tail -1 $F/logs/$name.log | cut -c1-300)"; }
run edge $A $PY -B edge_test.py $T
run edge_whole $A MDLARC_NEO_ARGUMENT_WHOLE=1 $PY -B edge_test.py $T
run program_alone $O $PY -B program_test.py $T
for r in neo_on_arc_base_s42 neo_on_arc_rearc_s42; do
  run digest_old_$r $O $PY -B digest.py $OLD $r 3,200 20; run digest_new_$r $O $PY -B digest.py $T $r 3,200 20
  run digest_uncarried_$r $O MDLARC_NEO_ARGUMENT=colour $PY -B digest.py $T $r 3,200 20; done
run data_base $A timeout 1800 $PY -B data_test.py $T neo_on_arc_base_s42 0,7,200 25
run data_rearc $A timeout 1800 $PY -B data_test.py $T neo_on_arc_rearc_s42 0,7,200 25
run rounding $O $PY -B round_test.py
for re in "neo_on_arc_base_s42 7" "neo_on_arc_base_spliced_off_practice_s42 7" "neo_on_arc_rearc_spliced_off_added_practice_s42 120"; do set -- $re; rm -f $F/out/cpu.pt
  for t in $OLD $T; do timeout 900 $PY -B $F/work/cpu_grad.py $t/src $1 $2 $F/out/cpu.pt 2>&1 | grep -v "^Depth\|^Loop" | tail -1 | cut -c1-500; done; done; rm -f $F/out/cpu.pt
echo done
