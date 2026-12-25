# the real trainer at full width within 6 GiB: only tasks whose whole sequence has at most 600 tokens, batches of 8 with 8 to an update (64 sequences an update, as in the real runs), not compiled, 13 minutes for each of three arms
. $(dirname $0)/../env.sh
free() { nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader,nounits; }
one() { local name=$1 D=$F/work/$1; shift; [ $(free) -ge 16500 ] || { echo "$name: only $(free) MiB free, not started"; return; }
rm -rf $D; mkdir -p $D/assets $D/runs; rsync -a --exclude __pycache__ --exclude data_generation --exclude kaggle_submissions --exclude visualiser --exclude tests --exclude assets $T/ $D/; echo '{}' > $D/assets/solutions.json; cd $D
sed -i 's/^import torch$/import torch; torch.cuda.set_per_process_memory_fraction(5.4 \/ (torch.cuda.get_device_properties(0).total_memory \/ 2 ** 30))/' src/build.py
python3 - <<P
import json
d = json.load(open("$W/neo_on_arc_base_s42/assets/challenges.json")); n = lambda g: len(g) * (len(g[0]) + 1) + 1; pair = lambda p: n(p["input"]) + n(p["output"]) + 1 if p.get("output") else 0
json.dump({t: v for t, v in d.items() if sum(map(pair, v["train"])) + max([0, *map(pair, v.get("test", []))]) <= 600}, open("assets/challenges.json", "w"))
s = json.load(open("$W/neo_on_arc_base_s42/specs/neo/neo_on_arc_base_s42.json"))
s.update(run_name="$name", skip_data_build=True, skip_evals=True, score_results=False, evals={}, validate_cuda=False); s["defaults"].update(batch_size=8, gradient_accumulation_steps=8, compile_scope="none"); json.dump(s, open("specs/$name.json", "w"), indent=1)
P
env $BASIC MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32 "$@" MDLARC_RUNS_DIR=$D/runs setsid $PY -B launch_run.py --config specs/$name.json > $F/logs/$name.log 2>&1 &
P=$!; local t0=$SECONDS; while kill -0 $P 2>/dev/null && [ $((SECONDS - t0)) -lt 780 ]; do sleep 5; done
kill -- -$P 2>/dev/null; sleep 5; echo "$name ended $(TZ=Asia/Seoul date +%H:%M:%S), still there: $(pgrep -g $P | wc -l), $(grep -c 'step=' $F/logs/$name.log) lines of 10 updates"; cd $F/checks; rm -rf $D; }
C="MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1"; one short_off; one short_carried $C; one short_recoloured $C MDLARC_NEO_ARGUMENT_WHOLE=1; echo done
