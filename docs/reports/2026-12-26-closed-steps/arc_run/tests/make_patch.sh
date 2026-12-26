#!/bin/bash
# make_patch.sh    mdlarc_neo_lists.patch = the difference between MANY's tree and build/tree (src only), and a check that the patch makes exactly this tree. Run it after every change in tree/src.
B=$(cd "$(dirname "$0")/.." && pwd); OLD=$(cd $B/../../many_tasks/final/tree && pwd); t=$(mktemp -d -p $B/scratch); mkdir $t/a $t/b; rsync -a --exclude __pycache__ $OLD/src $t/a/; rsync -a --exclude __pycache__ $B/tree/src $t/b/
(cd $t && diff -ruN a/src b/src > $B/mdlarc_neo_lists.patch); rm -rf $t/a/x; patch -s -d $t/a -p1 --no-backup-if-mismatch < $B/mdlarc_neo_lists.patch && diff -r $t/a/src $t/b/src && echo "patch: $(grep -c '^+++' $B/mdlarc_neo_lists.patch) files, $(grep -c '^+[^+]' $B/mdlarc_neo_lists.patch) lines added, $(grep -c '^-[^-]' $B/mdlarc_neo_lists.patch) taken out; MANY's tree with it is build/tree, byte for byte"
diff -rq -x __pycache__ -x src $OLD $B/tree; rm -rf $t; grep '^+++' $B/mdlarc_neo_lists.patch | cut -f1
