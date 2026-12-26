#!/bin/bash
# trial_clean.sh      removes what trial.sh and memory.sh made, when none of it runs any more
T=${TRIAL:-/data/minjun_dev/toy-NEO/arc/cutbank/trial}; [[ $T == */cutbank/* ]] || { echo "not a trial folder: $T"; exit 1; }
for F in $T/runs/*.pids; do for I in $(cat $F 2> /dev/null); do [ -r /proc/$I/cmdline ] && tr '\0' ' ' < /proc/$I/cmdline | grep -q "$T" && { echo "pid $I of the trial still runs"; exit 1; }; done; done
rm -rf "$T"; echo "removed $T"
