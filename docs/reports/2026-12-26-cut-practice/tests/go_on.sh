#!/bin/bash
# tests/go_on.sh <GPU 0-3> [epoch]     after trial.sh: the stopped trial goes on from its newest checkpoint with the project's own mdlarc_neo_go_on.sh, until that epoch is done (7), and is stopped again.
# Shows that the run can be resumed with the 51 counts, and what an epoch costs on a card where nothing else computes. The project's script knows only the true folders, so a copy with the trial's folders is made.
P=$(cd "$(dirname "$0")/.." && pwd); T=${TRIAL:-/data/minjun_dev/toy-NEO/arc/cutbank/trial}; N=neo_on_arc_rearc_cutbank_all6_s42; LAST=${2:-7}; L=$T/runs/$N.log; H=$(cd "$P/../../../scripts/arc/external" && pwd)
[ -f $L ] || { echo "no trial in $T"; exit 1; }; [ -n "$1" ] || { sed -n 2,3p "$0"; exit 1; }
sed -e "s#R=/data/minjun_dev/toy-NEO/runs_mdlarc;#R=$T/runs;#" -e "s#W=\$E/mdl_work/\$1;#W=$T/work/\$1;#" $H/mdlarc_neo_go_on.sh > $T/go_on.sh
[ $(diff $H/mdlarc_neo_go_on.sh $T/go_on.sh | grep -c '^>') = 1 ] && grep -q "R=$T/runs; W=$T/work/" $T/go_on.sh || { echo "the copy is not right"; exit 1; }
B=$(wc -l < $L); TZ=Asia/Seoul date '+%F %H:%M:%S KST'
# the launcher takes 46 GiB at once, the project's script does not; here as in the launcher
O=$(RESERVE_GIB=46 PYTHONPATH=$H/reserve bash $T/go_on.sh $N $1) || { echo "$O"; exit 1; }; echo "$O"; A=${O##*pid }
for I in $(seq 90); do for C in $(pgrep -P $A); do tr '\0' ' ' < /proc/$C/cmdline | grep -q -- --train-stage && K=$C; done; [ -n "$K" ] && break; kill -0 $A 2> /dev/null || break; sleep 2; done; echo "own processes: $A $K"; echo "$A $K" > $T/runs/$N.pids
while kill -0 $A 2> /dev/null && ! tail -n +$B $L | grep -q "^epoch_stats epoch=$LAST "; do sleep 3; done; sleep 15
[ -n "$K" ] && kill $K 2> /dev/null; for I in $(seq 60); do kill -0 $A 2> /dev/null || break; sleep 1; done; kill -0 $A 2> /dev/null && kill $A
TZ=Asia/Seoul date '+%F %H:%M:%S KST'; echo stopped; tail -n +$B $L | grep -E "^(== |epoch=[0-9]+ lr|bank |codebook |epoch_stats |reserved)|[Rr]esum|Error|error" | cut -c1-900
