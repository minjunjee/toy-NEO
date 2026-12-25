cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh
while ! grep -q "^done" $S/logs/twelfth.log; do sleep 5; done
export BATCHES=5
for re in "neo_on_arc_base_spliced_off_practice_s42 7" "neo_on_arc_rearc_spliced_off_added_practice_s42 120"; do set -- $re
  for t in old old mdlARC_neo_argument; do o=$S/out/d_$t.pt; [ -f $o ] && o=$S/out/d_again.pt; room > /dev/null && timeout 1200 $PY -B $S/work/digest.py $S/$t/src $1 $2 $o 2>&1 | tail -1 | cut -c1-260; done
  $PY -B $S/work/same.py $S/out/d_old.pt $S/out/d_again.pt $S/out/d_mdlARC_neo_argument.pt; rm -f $S/out/d_*.pt
done
echo done
