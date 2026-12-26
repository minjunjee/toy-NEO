#!/bin/bash
# launcher.sh     CPU, one minute; starts nothing (ONLY_FILES=1). The files of seeds 42 and 43 against the finished runs of the same seeds, the refusals, and the strict checks of a real start.
B=$(cd "$(dirname "$0")/.." && pwd); X=$B/mdlarc_neo_many_best_run.sh; O=/data/minjun_dev/toy-NEO/many_best_test/files; E=/data/minjun_dev/toy-NEO/arc/external; PY="$E/venv_mdl211/bin/python -B"; F=neo_on_arc_rearc_bank_all6; mkdir -p $O/work $O/runs
export ONLY_FILES=1 MDL_WORK=$O/work MDL_RUNS=$O/runs; bad=0; ok() { echo "ok     $*"; }; no() { echo "WRONG  $*"; bad=1; }
for s in 42 43; do
  $X ${F}_many_s$s 1 > $O/$s.txt 2>&1 && ok "seed $s: $(grep '^specification\|^pool' $O/$s.txt | tr '\n' ' ')" || { no "seed $s"; cat $O/$s.txt; }
  d=$(diff -rq -x __pycache__ -x runs $E/mdl_work/${F}_s$s $O/work/${F}_many_s$s | grep -v "specs/neo" | sed "s#$O/work/##; s#$E/mdl_work/##g" | sort | tr '\n' ';'); echo "       differs from ${F}_s$s in: $d"
  $PY -I -c '
import json, sys; a, b = (json.load(open(f"{d}/specs/neo/{n}{e}")) for d, n, e in [sys.argv[1:4], sys.argv[4:7]]); x, y = (json.load(open(f"{d}/specs/neo/{n}.environment.json")) for d, n in [sys.argv[1:3], sys.argv[4:6]])
k = [k for k in {**a, **b} if a.get(k) != b.get(k)]; e = sorted(k for k in {**x, **y} if x.get(k) != y.get(k)); good = k == ["run_name"] and all(i.startswith("MDLARC_NEO_MORE") for i in e); print("ok    " if good else "WRONG ", "settings differ in", k, "switches in", e); sys.exit(not good)' $E/mdl_work/${F}_s$s ${F}_s$s .json $O/work/${F}_many_s$s ${F}_many_s$s .json || bad=1
  cmp -s $E/mdl_work/neo_on_arc_base_spliced_off_bank_all6_many_s42/src/more_tasks.py $O/work/${F}_many_s$s/src/more_tasks.py && ok "more_tasks.py is that of the base run with the further questions" || no "more_tasks.py"
done
refuses() { local w=$1; shift; local o; o=$(env "$@" 2>&1) && no "accepted: $*" || { [[ $o == *"$w"* ]] && ok "refuses: $(tail -1 <<< "$o" | cut -c1-150)" || no "refuses with other words: $o"; }; }
refuses "exists" $X ${F}_many_s42 1; refuses "GPU 0 to 3 only" $X ${F}_many_s44 5; refuses "another seed" $X ${F}_many_s44 1 330 43; refuses "the name is" $X neo_on_arc_base_spliced_off_bank_all6_many_s42 1; refuses "the name is" $X ${F}_s42 1
refuses "not finished" POOL=$O/none $X ${F}_many_s44 1; refuses "need _x<word>" -u MDL_WORK -u MDL_RUNS MORE=100 $X ${F}_many_s44 1; refuses "need _x<word>" -u MDL_WORK -u MDL_RUNS WEIGHT=0.3 $X ${F}_many_s44 1; refuses "are for tests" -u MDL_RUNS VIEWS=2 $X ${F}_many_s44 1
touch $O/runs/${F}_many_s45.log; refuses "holds a run or a log" $X ${F}_many_s45 1
mkdir -p $O/bin; printf '#!/bin/bash\n[ "$1" = -f ] && echo "1000000 * 4096" || exec /usr/bin/stat "$@"\n' > $O/bin/stat; chmod +x $O/bin/stat; refuses "less than 6 GiB free" PATH=$O/bin:$PATH $X ${F}_many_s46 1
refuses "GiB free, this run needs" -u ONLY_FILES NEED=200 BESIDE=1 $X ${F}_many_s46 2
w=$O/strict/${F}_many_s42; mkdir -p $w; ln -s $O/work/${F}_many_s42/pool $w/pool; o=$(env -u MDL_WORK -u MDL_RUNS $($PY -I -c 'import json, sys; print(*(f"{k}={v}" for k, v in json.load(open(sys.argv[1])).items()))' $O/work/${F}_many_s42/specs/neo/${F}_many_s42.environment.json) $PY $B/mdlarc_neo_many_best.py $w $E/mdl_work/${F}_s42 330 42 80 "" 2>&1) && cmp -s $w/specs/neo/${F}_many_s42.json $O/work/${F}_many_s42/specs/neo/${F}_many_s42.json && ok "the strict checks of a real start accept the files, the same settings come out" || no "strict: $o"
rm $w -r; mkdir -p $w; ln -s $O/work/${F}_many_s42/pool $w/pool; o=$(env -u MDL_WORK -u MDL_RUNS $($PY -I -c 'import json, sys; print(*(f"{k}={v}" for k, v in json.load(open(sys.argv[1])).items()))' $O/work/${F}_many_s42/specs/neo/${F}_many_s42.environment.json) MDLARC_NEO_BANK_WEIGHT=1 $PY $B/mdlarc_neo_many_best.py $w $E/mdl_work/${F}_s42 330 42 80 "" 2>&1) && no "accepts another switch" || ok "refuses another weight of the practice: $o"
ls -d $E/mdl_work/${F}_many_* 2> /dev/null && no "something was made in mdl_work" || ok "nothing was made in mdl_work"
chmod -R u+w $O; rm -rf "${O:?}"; [ $bad = 0 ] && echo "ALL PASSED" || { echo "NOT ALL PASSED"; exit 1; }
