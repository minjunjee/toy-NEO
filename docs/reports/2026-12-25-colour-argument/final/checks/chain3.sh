# the short runs of the real trainer, after everything else
. $(dirname $0)/../env.sh
while [ ! -f $F/logs/fourth_queue.log ]; do sleep 3; done
$F/marks/run.sh neo_on_arc_rearc_s42 ../checks/again.py > $F/logs/again.log 2>&1
bash $F/checks/short.sh > $F/logs/short_queue.log 2>&1
