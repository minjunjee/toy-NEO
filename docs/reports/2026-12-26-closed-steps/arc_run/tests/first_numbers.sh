#!/bin/bash
# first_numbers.sh <weights/as_run_X.pt> <name> <evaluation|training|held|usual> <views> <minutes>     one search under the lock of card 2, out/<name>_<what>.{txt,json}
cd "$(dirname "$0")/.."; source tests/env.sh; MIN=$5 gpu $((60 * $5 + 120)) $PY tests/lists_found.py $1 $3 $4 tests/out/$2_$3.json > tests/out/$2_$3.txt 2>&1
