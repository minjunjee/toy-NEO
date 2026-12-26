#!/bin/bash
# The arguments of every arm of the final comparison: ./arms.sh <A|B|C|D|E> <seed> [name]    prints them, for ./gpu.sh 1 "$(./arms.sh E 1)" or ./cpu.sh "..."
# second stage of E (goes on from the finished run E_s<seed> or, with a fourth argument, from that run):   ./arms.sh E2 <seed> <name> <run to go on from>
NET="--k 2 --loops 4 --book 512 --apart 1 --batch 112 --muon 0.01 --pairup 0.1"
ALL="$NET --steps 9000 --rounds 6"
EXTRA="--tries 6 --cand_every 2 --tries_from 0.1 --bits 2 --enough 4 --split 1 --merge_from 0.6 --bits2 4 --enough2 6 --cand_until 0.97 --dream 0.1 --dream_from 5900"
case $1 in
 A) X="--arm once";; B) X="--arm loop";; C) X="--arm grid";; D) X="--arm marks --ink 1";;
 A+) X="--arm once $EXTRA";; B+) X="--arm loop $EXTRA";; C+) X="--arm grid $EXTRA";; D+) X="--arm marks --ink 1 $EXTRA";;      # trying whole programs, prices and dreams, but no guessed states
 E) X="--arm marks --ink 1 --guess 1 --kl0 0.1 --kl1 0.1 --tries 6 --cand_every 2 --tries_from 0.1 --bits 2 --enough 4 --split 1 --cand_until 0.95 --dream 0.1 --dream_from 4000";;      # no merging phase
 Em) X="--arm marks --ink 1 --guess 1 --kl1 0.2 $EXTRA";;                                                                                                                      # with a merging phase
 E2) ALL="$NET --steps 8000 --rounds 4"; X="--init ${4:-E_s$2} --peak 0.5 --arm marks --ink 1 --guess 1 --kl0 0.2 --kl1 0.2 --tries 6 --cand_every 2 --tries_from 0 --bits 2 --enough 4 --split 1 --merge_from 0.5 --bits2 4 --enough2 6 --cand_until 0.97 --dream 0.1 --dream_from 0";;
esac
echo "--name ${3:-$1_s$2} --seed $2 $ALL $X"
