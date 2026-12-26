#!/bin/bash
# small.sh     processor, about ten minutes, no card. Tests (a), (b), (d) with the real training loop, NorMuon, checkpoints, further questions, on a small network and 16 tasks (small_run.py).
B=$(cd "$(dirname "$0")/.." && pwd); cd $B/tests; PY="nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"; S=$B/scratch/small; OLD=$(cd $B/../../many_tasks/final/tree && pwd); export CPU=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} NUMBA_CACHE_DIR=$B/scratch/numba
rm -rf $S; mkdir -p $S; run() { local n=$1; shift; env "${@:4}" $PY small_run.py "$1" $n "$2" ${3#-} > $S/$n.log 2>&1; }
L="MDLARC_NEO_LISTS=64 MDLARC_NEO_LISTS_START=$S/many_old/tiny.epoch02.pt"; T=$B/tree
run many_old $OLD 6 - &  run many_new $T 6 - & wait
run zero $T 6 - $L MDLARC_NEO_LISTS_HALF=1 MDLARC_NEO_LISTS_WEIGHT=0 &  run half $T 6 - $L MDLARC_NEO_LISTS_HALF=1 &  run whole $T 6 - $L MDLARC_NEO_LISTS_HALF=0 &  run plain $T 6 - $L MDLARC_NEO_LISTS_HALF=1 MDLARC_NEO_LISTS_PASTE=0 & run stopped $T 6 4 $L MDLARC_NEO_LISTS_HALF=1 & wait
run goes_on $T 6 - $L MDLARC_NEO_LISTS_HALF=1 FROM=$S/stopped/tiny.rolling.pt
bad=0; ok() { echo "ok     $*"; }; no() { echo "WRONG  $*"; bad=1; }; cmp() { local w=$1; shift; local o; o=$($PY compare_small.py "$@" 2>&1) && ok "$w: $o" || no "$w: $(tail -1 <<< "$o")"; }
cmp "(a) switched off, 6 epochs, 48 updates, against the MANY tree" $S/many_old/tiny.pt $S/many_new/tiny.pt
cmp "(b) switched on with weight 0, begun after epoch 2, against MANY gone on by itself: what MANY has" $S/many_old/tiny.pt $S/zero/tiny.pt usual
cmp "(d) stopped after epoch 4 and gone on, against the run that was not stopped: everything" $S/half/tiny.pt $S/goes_on/tiny.pt
$PY - $S <<'P' || bad=1
import json, sys; S = sys.argv[1]; j = lambda n: json.load(open(f"{S}/{n}/seen.json")); a, b, c = j("half"), j("stopped"), j("goes_on"); good = a["lists"] == b["lists"] + c["lists"] and a["seen"] == b["seen"] + c["seen"] and len(set(a["lists"])) == len(a["lists"]) and a["seen"] == j("zero")["seen"] == j("many_old")["seen"][len(j("many_old")["seen"]) // 3:]
print("ok    " if good else "WRONG ", f"(d) {len(a['lists'])} batches of questions of the two steps, all different, the same after a stop; {len(a['seen'])} ordinary batches and parts, the same after a stop and the same as MANY's"); sys.exit(not good)
P
refuses() { local w=$1; shift; run refused $T 6 - "$@"; grep -q "$w" $S/refused.log && ok "refused: $(grep "$w" $S/refused.log | tail -1 | cut -c1-200)" || no "not refused: $*"; }
refuses "was trained with the two steps" $L MDLARC_NEO_LISTS_HALF=0 FROM=$S/stopped/tiny.rolling.pt; refuses "was trained with the two steps" $L MDLARC_NEO_LISTS_HALF=1 MDLARC_NEO_LISTS_WEIGHT=0.5 FROM=$S/stopped/tiny.rolling.pt
refuses "was trained with the two steps\|Unexpected key\|Error" MDLARC_NEO_LISTS=0 FROM=$S/stopped/tiny.rolling.pt; refuses "needs a run without the two steps" MDLARC_NEO_LISTS=64 MDLARC_NEO_LISTS_START=$S/half/tiny.epoch04.pt
for n in half whole plain zero; do echo "--- $n"; grep "^lists \|^Two\|^MDLARC" $S/$n.log | cut -c1-420; done; [ $bad = 0 ] && echo "ALL PASSED" || { echo "NOT ALL PASSED"; exit 1; }
