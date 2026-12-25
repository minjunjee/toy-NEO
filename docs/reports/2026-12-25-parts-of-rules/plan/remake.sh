#!/bin/bash
# plan/tree/src = the installed bank tree + the two-grids patch (sequence/b) + the changes of apply_edits.py; mdlarc_neo_parts.patch = everything against the installed tree
D=$(cd $(dirname $0) && pwd); Q=$D/../sequence; rm -rf $D/tree; mkdir -p $D/tree $D/a; cp -r $Q/b/src $D/tree/src; for F in launch_run.py; do cp $Q/b/$F $D/tree/; done; cp -r $Q/b/tests $D/tree/tests
for L in dataset_building_scripts specs; do ln -sfn $(readlink $Q/b/$L) $D/tree/$L; done
python3 -B $D/apply_edits.py && cp $D/parts_practice.py $D/tree/src/parts_practice.py
rm -rf $D/a/src; cp -r /data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src $D/a/src; mkdir -p $D/ab; rm -rf $D/ab/a $D/ab/b; mkdir -p $D/ab; ln -sfn $D/a $D/ab/a; ln -sfn $D/tree $D/ab/b
cd $D/ab && diff -ruN -x __pycache__ -x '*.npz' -x fast.so a/src b/src > $D/mdlarc_neo_parts.patch; rm -rf $D/ab; grep -c '^[+-][^+-]' $D/mdlarc_neo_parts.patch
[ ! -f $D/made/parts_table.npz ] || cp $D/made/parts_table.npz $D/tree/src/parts_table.npz
