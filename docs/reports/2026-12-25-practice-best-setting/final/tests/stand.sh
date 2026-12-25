# the measuring tools on a stand-in: my code with the control's weights of epoch 200
F=$(cd "$(dirname "$0")/.." && pwd); cd $F/tmp/t; export WORK=$F/stand/work RUNS=$F/stand/runs CKPT=tiny.epoch200.pt TREE=$F/tree/mdlARC_neo_bank_beside/src
r() { timeout 1500 ./run.sh neo_on_arc_rearc_bank_all6_s42 1 "$@" --out $F/tmp/stand > $F/log/stand-$1.txt 2>&1; echo "$(TZ=Asia/Seoul date +%T) $1 exit $?: $(tail -n 1 $F/log/stand-$1.txt | cut -c1-200)"; }
unset TREE; r measure_operations.py; r library_bank.py 3; export TREE=$F/tree/mdlARC_neo_bank_beside/src; r held_colours.py; r early_gate.py
