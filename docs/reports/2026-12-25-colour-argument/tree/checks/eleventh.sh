cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh
while ! grep -q "^done" $S/logs/tenth.log; do sleep 5; done
bash ninth.sh
