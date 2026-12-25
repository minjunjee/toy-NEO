# the one real profile beside another training on the GPU: batches of 8 with 8 to an update in place of 32 with 2, so the same tokens an update; at most 15 GiB for at most 590 seconds, and only with 10 more free
. $(dirname $0)/../env.sh
free() { nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader,nounits; }
echo "$(TZ=Asia/Seoul date '+%H:%M:%S') KST, $(free) MiB free"; [ $(free) -ge 25600 ] || { echo "not enough"; exit 1; }
D=$F/work/profile; rm -rf $D; mkdir -p $D/assets $D/runs; rsync -a --exclude __pycache__ --exclude data_generation --exclude kaggle_submissions --exclude visualiser --exclude tests --exclude assets $T/ $D/
cp $W/neo_on_arc_base_s42/assets/challenges.json $D/assets/; echo '{}' > $D/assets/solutions.json; cd $D
sed -i 's/^import torch$/import torch; torch.cuda.set_per_process_memory_fraction(15 \/ (torch.cuda.get_device_properties(0).total_memory \/ 2 ** 30))/' src/build.py; grep -c "per_process_memory" src/build.py
python3 - <<P
import json
d = json.load(open("$W/neo_on_arc_base_s42/specs/neo/neo_on_arc_base_s42.json"))
d.update(run_name="profile", skip_data_build=True, skip_evals=True, score_results=False, evals={}, validate_cuda=False); d["defaults"].update(batch_size=8, gradient_accumulation_steps=8)
json.dump(d, open("specs/profile.json", "w"), indent=1)
P
env $BASIC MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32 MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1 MDLARC_RUNS_DIR=$D/runs setsid $PY -B launch_run.py --config specs/profile.json > $F/logs/profile.log 2>&1 &
P=$!; t0=$SECONDS
while kill -0 $P 2>/dev/null && [ $((SECONDS - t0)) -lt 590 ]; do echo "$((SECONDS - t0)) s, $(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.free,utilization.gpu --format=csv,noheader)" >> $F/logs/profile_memory.log; [ $(free) -ge 6000 ] || { echo "too little left, stopped"; break; }; sleep 5; done
kill -- -$P; sleep 5; echo "ended $(TZ=Asia/Seoul date +%H:%M:%S); still there: $(pgrep -g $P | wc -l)"; rm -rf $D/runs $D/assets
