# one job after the other on GPU 2, once the training checks are through
F=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/final; T=$F/../try/runs; M=$F/marks; export GPU=2
until grep -q "^done" $F/logs/checks.log; do sleep 5; done
CHECKPOINT=tiny.epoch115.pt bash $M/run.sh $T/centre100 look.py > $F/logs/look_centre100_115.log 2>&1; echo "look $? $(TZ=Asia/Seoul date +%H:%M)"
bash $F/checks/chain.sh 2 > $F/logs/chain.log 2>&1; echo "chain $? $(TZ=Asia/Seoul date +%H:%M)"
