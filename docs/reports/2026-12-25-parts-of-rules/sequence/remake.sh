#!/bin/bash
# b/src = the installed tree plus the changes; the patch is the difference of a and b
D=$(cd $(dirname $0) && pwd); rm -rf $D/b/src; cp -r $D/a/src $D/b/src
python3 -B $D/apply_edits.py && cp $D/two_grids.py $D/b/src/two_grids.py
cd $D && diff -ruN -x __pycache__ a/src b/src > $D/mdlarc_neo_two_grids.patch; diffstat -p1 $D/mdlarc_neo_two_grids.patch 2>/dev/null || grep -c '^[+-][^+-]' $D/mdlarc_neo_two_grids.patch
