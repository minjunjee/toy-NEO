# source env.sh: GPU 2, 4 threads, and a function that starts only when 10 GiB stay free beside 6 of its own
export CUDA_VISIBLE_DEVICES=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 OMP_NUM_THREADS=4
PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python
BASIC="MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes"
room() { for i in $(seq 60); do f=$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader,nounits); [ $f -ge 16500 ] && { echo "$(TZ=Asia/Seoul date '+%H:%M:%S') KST, $f MiB free"; return 0; }; sleep 10; done; echo "no room on the GPU"; return 1; }
