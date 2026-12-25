#!/bin/bash
# takes the lines of queue.txt one after another:  <arm> <seed> <updates> <OTHERS> [NAME=..] [S=..] ...   one process at a time, at most 30 minutes each; stops when the file is empty or `stop` exists
cd "$(dirname "$0")"
while [ -s queue.txt ] && [ ! -e stop ]; do
  read -r arm seed up others rest < queue.txt; sed -i 1d queue.txt; echo "$(TZ=Asia/Seoul date +%H:%M) start $arm $seed $up $others $rest" >> queue.log
  env OTHERS=$others $rest timeout 1790 ./go.sh $arm $seed $up; echo "$(TZ=Asia/Seoul date +%H:%M) end $arm $seed $others code $?" >> queue.log
done
