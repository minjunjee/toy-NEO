#!/bin/bash
# exam.sh <run> <GPU 0-3> [parts] [more arguments of exam.py]      does a practised program mean the same on tasks never met? One command: the library of unnamed programs when it is missing, then the exam.
# Stands beside run.sh of scripts/arc/lists, or beside a folder tools with it.      OUT=<folder of the results>, else docs/reports/neo-on-arc of the repository, else ./out      CKPT=tiny.epoch100.pt for an earlier epoch
H=$(cd "$(dirname "$0")" && pwd); L=$H; [ -f "$H/run.sh" ] || L=$H/tools; D=$H/../../../docs/reports/neo-on-arc; O=${OUT:-$([ -d "$D" ] && echo "$D" || echo "$H/out")}; mkdir -p "$O"
T=$1; [ -n "$CKPT" ] && [ "$CKPT" != tiny.pt ] && { T=${CKPT#tiny.}; T=$1-${T%.pt}; }
[ -f "$O/library_bank-$T.json" ] || "$L/run.sh" "$1" "$2" library_bank.py --out "$O" || exit 1
exec "$L/run.sh" "$1" "$2" "$H/exam.py" "${@:3}" --out "$O"
