. $(dirname $0)/../env.sh; cd $F/checks
while ! grep -q "^done" $F/logs/worlds.log; do sleep 3; done
for s in profile speed fourth; do bash $s.sh > $F/logs/$s.log.queue 2>&1; mv $F/logs/$s.log.queue $F/logs/${s}_queue.log; done
