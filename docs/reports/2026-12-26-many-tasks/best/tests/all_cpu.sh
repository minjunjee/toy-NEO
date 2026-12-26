#!/bin/bash
# all_cpu.sh     the tests that need no card, one after another in three groups at once, some 10 minutes; what they print goes to out/. compare.txt says of every pair of runs whether they are the same
cd "$(dirname "$0")"; O=../out; PY="nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"; E=/data/minjun_dev/toy-NEO/arc/external; OLD=$E/mdlARC_neo_bank_beside; export OMP_NUM_THREADS=8
( $PY a_off.py $OLD $O/a_original.pt > $O/a_original.log 2>&1; $PY a_off.py ../tree $O/a_changed.pt > $O/a_changed.log 2>&1; $PY compare_cpu.py $O/a_original.pt $O/a_changed.pt > $O/a_compare.txt 2>&1; echo "a $?"; $PY c_loss.py ../tree > $O/c_loss.txt 2>&1; echo "c $?"; $PY d_resume.py ../tree > $O/d_resume.txt 2>&1; echo "d $?" ) &
( $PY b_batches.py $OLD 0 0,1,164,329 $O/b0.json > $O/b0.log 2>&1; echo "b0 $?"; $PY b_batches.py ../tree 1 0,1,164,329 $O/b1.json > $O/b1.log 2>&1; echo "b1 $?"
  SEED=43 $PY b_batches.py $OLD 0 0,164,289 $O/b0_s43.json > $O/b0_s43.log 2>&1; echo "b0_s43 $?"; SEED=43 $PY b_batches.py ../tree 1 0,164,289 $O/b1_s43.json > $O/b1_s43.log 2>&1; echo "b1_s43 $?"
  $PY - > $O/b_compare.txt <<'PYX'
import json
for s in ("", "_s43"):
    a, b = (json.load(open(f"../out/b{i}{s}.json")) for i in (0, 1)); e = [k for k in a if k != "updates"]; assert a.keys() == b.keys() and all(len(a[k]["rows"]) == len(b[k]["rows"]) == 480 for k in e)
    print(f"seed {s[2:] or 42}: {480 * len(e)} batches of epochs {', '.join(str(int(k) + 1) for k in e)}, different: {sum(x != y for k in e for x, y in zip(a[k]['rows'], b[k]['rows']))}; practice as in the log of the finished run: {all(d[k]['as_logged'] for d in (a, b) for k in e)}")
PYX
  echo "b_compare $?" ) &
( ./launcher.sh > $O/launcher.txt 2>&1; echo "launcher $?"; $PY b_further.py ../tree $E/mdl_work/neo_on_arc_base_spliced_off_bank_all6_many_s42 0,1,2,25,100,164,250,259,275,329 > $O/b_further.txt 2>&1; echo "b_further $?" ) &
wait; echo "all ended"
