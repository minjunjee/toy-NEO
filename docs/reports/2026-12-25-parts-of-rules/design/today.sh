#!/bin/bash
# today.sh <run>   the outside plan's measuring tool on a finished run, GPU 2, at most 5 GiB
R=$1; E=/data/minjun_dev/toy-NEO/arc/external; F=$E/mdl_work/$R/specs/neo/$R.environment.json; D=$(cd $(dirname $0) && pwd)
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32
[ ! -f $F ] || while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $F)
export CUDA_VISIBLE_DEVICES=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
C=$E/mdl_work/$R/src; K=/data/minjun_dev/toy-NEO/runs_mdlarc/$(echo $R | tr _ -)-d384-e330/pretrain/tiny.pt
exec timeout 1700 nice -n 10 $E/venv_mdl211/bin/python -B $D/capped.py 5.0 $D/mdl_joined.py --code $C --checkpoint $K --tasks $D/made/test_packed --out $D/out/today-$R.json --tokens 48000 --families 40
