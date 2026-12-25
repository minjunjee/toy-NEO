#!/bin/bash
# mdlarc_neo_when_free.sh <GPU 0-3> <MiB> <command> [arguments]     runs the command once, as soon as no training of launch_run.py is on that GPU and MiB of it are free; looks every 5 seconds
# The command inherits the environment. WAIT=<seconds> gives up after that time (86400). Stop the waiting with kill <the pid printed below>.
[[ $# -ge 3 && $1 =~ ^[0-3]$ && $2 =~ ^[0-9]+$ ]] || { sed -n 2,3p "$0"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
g=$1 want=$2; shift 2; say() { echo "$(TZ=Asia/Seoul date '+%d %b %H:%M') $*"; }
held() { local p; for p in $(pgrep -u "$(id -u)" -f "launch_run.py --config"); do grep -qz "^CUDA_VISIBLE_DEVICES=${U[$g]}" /proc/$p/environ 2> /dev/null && return 0; done; return 1; }
end=$(($(date +%s) + ${WAIT:-86400})); say "waiting for $want MiB on GPU $g, pid of the waiting $$: $*"
while :; do
  [ "$(date +%s)" -lt $end ] || { say "GPU $g did not become free in time"; exit 1; }
  free=$(nvidia-smi -i ${U[$g]} --query-gpu=memory.free --format=csv,noheader,nounits)
  [[ $free =~ ^[0-9]+$ ]] && [ "$free" -ge "$want" ] && ! held && break; sleep 5
done
say "GPU $g has $free MiB free"; exec "$@"
