#!/bin/bash
export OMP_NUM_THREADS=$1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B train.py --name speed$1 --dev cpu --seed 2 --steps 4400 --rounds 4 $(sed 's/--steps 4800 --rounds 4//' $PWD/../../design2/small/G_args.txt)
