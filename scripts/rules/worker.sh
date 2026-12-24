#!/bin/bash
# worker.sh <GPU 0-3> [wait for this pid first]   takes commands off runs/rules/queue.txt one line at a time and runs them on one GPU, pinned by UUID.
# A line is "<log name> <command ...>"; lines are taken under a lock, so any number of workers can share the queue. Ends when it is empty.
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
[ "$1" -ge 0 ] && [ "$1" -le 3 ] || { echo "GPU 0 to 3 only"; exit 1; }
cd /home/minjun_dev/toy-NEO || exit 1
Q=runs/rules/queue.txt; L=runs/rules/logs
[ -n "$2" ] && while kill -0 "$2" 2>/dev/null; do sleep 10; done
while true; do
  line=$( ( flock 9; head -n 1 $Q; sed -i 1d $Q ) 9> $Q.lock )
  [ -z "$line" ] && break
  name=${line%% *}; command=${line#* }
  echo "$(TZ=Asia/Seoul date '+%m-%d %H:%M:%S') GPU $1 start $name" >> runs/rules/worker.log
  CUDA_VISIBLE_DEVICES=${U[$1]} bash -c "$command" > $L/$name.log 2>&1
  code=$?
  echo "$(TZ=Asia/Seoul date '+%m-%d %H:%M:%S') GPU $1 end   $name exit $code" >> runs/rules/worker.log
done
