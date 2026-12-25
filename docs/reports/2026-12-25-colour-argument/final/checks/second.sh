# the reviewer's GPU tests on the final tree, the launcher program end to end with a resume and three refusals, then the marks on tiny networks. After first.sh
. $(dirname $0)/../env.sh; cd $F/review
O="MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32"; A="$O MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1"; V="$A MDLARC_NEO_ARGUMENT_WHOLE=1"
SP="MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_PLACE=off MDLARC_NEO_PRACTICE=1 MDLARC_NEO_SPLICED_FROM=1 MDLARC_NEO_SPLICED_ADD=1"
rm -rf e2e runs; mkdir -p e2e/assets runs; rsync -a --exclude __pycache__ --exclude data_generation --exclude kaggle_submissions --exclude visualiser --exclude tests --exclude assets $T/ e2e/
$PY -B small_data.py; $PY -B specs.py; ln -sfn ../runs e2e/runs
grep -q '^import torch$' e2e/src/build.py && sed -i 's/^import torch$/import torch; torch.cuda.set_per_process_memory_fraction(0.055)/' e2e/src/build.py   # the launcher trains in a process of its own, which stage.py's limit does not reach
stage() { local name=$1 config=$2; shift 2; (cd e2e; go $name MDLARC_RUNS_DIR=$F/review/runs "$@" timeout 900 $PY -B ../stage.py launch_run.py --config specs/$config.json); }
go network $A $PY -B network_test.py $T
go loss $A $PY -B loss_test.py $T
go loss_added $A $SP $PY -B loss_test.py $T
go loss_whole $V $PY -B loss_test.py $T
stage launched whole $A
stage resumed resumed $A
stage refused_share resumed $O MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=0.5
stage refused_whole resumed $V
stage refused_codes resumed $O
go evaluated $A $PY -B eval_test.py $T
go tools $A $PY -B tools_test.py $T
for t in $OLD $T; do go steps_$(basename $t) $O $PY -B same_out.py $t $F/out/steps_$(basename $t).pt; done
$PY -B - <<P
import torch
a, b = (torch.load("$F/out/steps_%s.pt" % n) for n in ("mdlARC_neo_added", "tree"))
far = max(float((x[k] - y[k]).norm() / y[k].norm().clamp(min=1e-12)) for s, t in zip(a, b) for x, y in [(s[1], t[1])] for k in y)
print("switch off, old tree against final:", len(a), "steps, outputs equal:", all(torch.equal(s[0][k], t[0][k]) for s, t in zip(a, b) for k in s[0]), "worst relative gradient gap %.1e" % far)
P
rm -f $F/out/steps_*.pt
echo done
