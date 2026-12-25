#!/bin/bash
# install.sh <new folder>     the installed bank tree, copied, with the change of PLAN.md and the table; nothing that exists is touched
set -e
S=/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank; P=$(cd $(dirname $0) && pwd); T=$1
[ -n "$T" ] && [ ! -e "$T" ] || { echo "give a folder that does not exist yet"; exit 1; }
rsync -a --exclude __pycache__ --exclude .pytest_cache --exclude runs --exclude assets --exclude assets_tmp $S/ $T/
(cd $T && patch -p1 --no-backup-if-mismatch < $P/mdlarc_neo_parts.patch)
cp $P/made/parts_table.npz $T/src/
diff -r -x __pycache__ $P/tree/src $T/src && echo "$T/src is the tested source"
