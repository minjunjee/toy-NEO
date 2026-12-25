#!/bin/bash
# the extended training check on the two older source trees, as they stand
cd "$(dirname "$0")"; . ./env.sh; E=/data/minjun_dev/toy-NEO/arc/external; L=../log
( unset MDLARC_NEO_PROGRAM_READ; MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_PLACE=off MDLARC_NEO_SPLICED_ADD=1 MDLARC_NEO_PRACTICE=1 timeout 900 ./gpu.sh $P -I train_check.py $E/mdlARC_neo_added rearc ../tmp/check-added > $L/train-check-added.txt 2>&1; echo "added exit $?"; tail -1 $L/train-check-added.txt | cut -c1-300 )
MDLARC_NEO_BANK=2 timeout 900 ./gpu.sh $P -I train_check.py $E/mdlARC_neo_bank base ../tmp/check-bank > $L/train-check-bank.txt 2>&1; echo "bank exit $?"; tail -1 $L/train-check-bank.txt | cut -c1-300
