# Sourced by mdlarc_neo_known_run.sh and mdlarc_neo_replay_run.sh: is there room, who trains, memory for the training from its start, and the literal pids to stop a run by. Needs $PY, $R and $HERE.
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)

trains() {                                                                       # trains <run>: does a training of this run go on, or of the second training that the same launcher joined to it? Looks at whole arguments, so
  local P                                                                        # that a shell which only has the name somewhere in its text does not count
  for P in $(pgrep -u "$(id -u)" -f "launch_run.py --config"); do tr '\0' '\n' < /proc/$P/cmdline 2> /dev/null | grep -qxE "$1|(.*/)?specs/neo/$1(_learned|_learned_free)?\.json" && return 0; done
  return 1
}

room() {                                                                         # room <GPU 0-3> <GiB>
  local P FREE
  for P in $(pgrep -u "$(id -u)" -f "launch_run.py --config"); do grep -qz "^CUDA_VISIBLE_DEVICES=${U[$1]}" /proc/$P/environ 2> /dev/null && [ -z "$BESIDE" ] && { echo "GPU $1 is held by pid $P"; return 1; }; done
  FREE=$(nvidia-smi --id=${U[$1]} --query-gpu=memory.free --format=csv,noheader,nounits 2>&1)
  [[ $FREE =~ ^[0-9]+$ ]] || { echo "nvidia-smi does not tell the free memory of GPU $1: $FREE"; return 1; }
  [ $((FREE / 1024)) -ge $2 ] || { echo "GPU $1 has $((FREE / 1024)) GiB free, this run needs $2"; return 1; }
}

reserve() {                                                                      # reserve <GiB>: the training takes that much of its card into its own allocator as soon as it starts (reserve/sitecustomize.py), so that nobody
  [ "$1" = 0 ] || export RESERVE_GIB=$1 PYTHONPATH=$HERE/reserve${PYTHONPATH:+:$PYTHONPATH}         # else's test fills the card while it compiles. Not held from outside: that starved the training itself on 25 December
}

pids() {                                                                         # pids <pid of launch_run.py, or of the shell that joins two trainings> <run>: waits up to three minutes for the training's own process
  local I P T=
  for I in $(seq 90); do
    for P in $1 $(pgrep -P $1); do T=$(for C in $(pgrep -P $P); do tr '\0' ' ' < /proc/$C/cmdline 2> /dev/null | grep -q -- "--train-stage" && echo $C; done | head -1); [ -z "$T" ] || break 2; done
    kill -0 $1 2> /dev/null || { echo "$2 ended within $((2 * I)) s, see $R/$2.log"; return 1; }
    sleep 2
  done
  echo "$1 $T" > $R/$2.pids
  [ -z "$RESERVE_GIB" ] || { for I in $(seq 45); do grep -q "^reserved\|^nothing could be reserved" $R/$2.log && break; sleep 2; done; grep "^reserved\|^nothing could be reserved" $R/$2.log || echo "$2: no memory reserved yet"; }
  if [ -n "$T" ]; then echo "$2: the training itself is pid $T, started by pid $1 (kept in $R/$2.pids). To stop it: ps -o pid,args -p $T, and if that is this run, kill $T; pid $1 then ends by itself"
  else echo "$2: pid $1 has no training process after three minutes, see $R/$2.log"; fi
}
