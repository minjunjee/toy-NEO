#!/bin/bash
# one training on GPU 2:  ./go.sh <arm> <seed> <updates>   with OTHERS=.. NAME=..
cd "$(dirname "$0")"; export CUDA_VISIBLE_DEVICES=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 OMP_NUM_THREADS=4 TMPDIR=$PWD/tmp TORCHINDUCTOR_CACHE_DIR=$PWD/tmp/inductor
n=${NAME:-$1_$([ "${OTHERS:-0.5}" = 0 ] && echo own || echo both)}
exec nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B train.py "$@" > out/${n}_s$2.log 2>&1
