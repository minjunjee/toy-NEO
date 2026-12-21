#!/bin/bash
# launch.sh <work copy> <spec path inside the copy> <GPU number 0-6>   one mdlARC run in its own copy of the repository, pinned by UUID
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31 GPU-6c3df329-6760-6320-4613-e6a25973be69 GPU-446f0d79-347a-62cb-f394-be4a9f8b410e GPU-23d6f53a-13cb-5e0e-0db3-e9eeb686e419)
[ "$3" -ge 0 ] && [ "$3" -le 3 ] || { echo "GPU 0 to 3 only"; exit 1; }
cd /data/minjun_dev/toy-NEO/arc/external/mdl_work/$1 || exit 1
export MDLARC_RUNS_DIR=/data/minjun_dev/toy-NEO/runs_mdlarc
export CUDA_VISIBLE_DEVICES=${U[$3]}
nohup /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python launch_run.py --config $2 > /data/minjun_dev/toy-NEO/runs_mdlarc/$1.log 2>&1 &
echo "$1 on GPU $3 pid $!"
