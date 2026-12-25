. $(dirname $0)/../env.sh; cd $F/checks
for s in first_again second third worlds; do bash $s.sh > $F/logs/$s.log 2>&1; done
