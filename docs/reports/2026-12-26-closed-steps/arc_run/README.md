# Training with programs of two closed steps

State: 26 December 2026, 20:10 KST. The package runs at full size from epoch 200 to the start of epoch 205, stops and goes on. The training is NOT started, and the gates so far do not allow it (last section).

The run goes on from epoch 200 of `neo_on_arc_base_spliced_off_bank_all6_many_s42` (MANY, 61.75) to epoch 330, with questions about programs of two steps beside every update: *which* marks things, *do* paints them. MANY itself is the control. HALF=1 reads the first code from "picture -> the marked things alone", HALF=0 from the whole pairs.

## Commands
`B` holds the launcher, its patch and `marks/`. The scratchpad can be cleared: copy `mdlarc_neo_lists_run.sh`, `mdlarc_neo_lists.py`, `mdlarc_neo_lists.patch` and `marks/` to a lasting folder first and set `B` to it. The run has its own copy of the code and the tasks; the watcher has not.

    B=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/closed_steps/build
    X=/home/minjun_dev/toy-NEO/scripts/arc/external
    HALF1=neo_on_arc_base_spliced_off_bank_all6_many_lists_from200_s42
    HALF0=neo_on_arc_base_spliced_off_bank_all6_many_lists_from200_xwhole_s42
    RUN=$HALF1                                                  # or $HALF0

**Start on card 2** (one of the two; both do not fit on one card)

    HALF=1 $B/mdlarc_neo_lists_run.sh $HALF1 2
    HALF=0 $B/mdlarc_neo_lists_run.sh $HALF0 2

It asks for 60 GiB free and holds 55. If it says "held by pid ..." and that is only a small or a waiting job, put `BESIDE=1` in front. It prints the pid of the training and the command that stops it; stop it by this pid only. Log: `/data/minjun_dev/toy-NEO/runs_mdlarc/$RUN.log`, pids: `$RUN.pids` beside it.

**Watcher** (reads only, stops nothing; it may be started late)

    cd $B/marks; nohup ./watch.sh $RUN 2 > out/watch-$RUN.log 2>&1 &

**Read the verdicts**

    cat $B/marks/out/verdict-$RUN-epoch205.txt                  # then -epoch220, -epoch250, -epoch300, -epoch330, -end
    /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B $B/marks/verdict.py $RUN      # at any time, processor, seconds
    $B/marks/look.sh $RUN 2 220                                 # one look by hand

The word STOP is for a person. The first one can come after epoch 205: the ordinary loss more than 5% above MANY's.

**Go on after a stop** (at most ten epochs are lost)

    RESERVE_GIB=55 PYTHONPATH=$X/reserve $X/mdlarc_neo_go_on.sh $RUN 2

`BESIDE=1` as above. `RESERVE_GIB` and `PYTHONPATH` are needed, or nothing holds the memory for the run. `$RUN.pids` is old after this; the script prints the new pid. A watcher that has ended (log unmoved for two hours) is started again.

**Search again by hand**, if the log says that the 12 minutes were not enough: `list_search.py <checkpoint> <challenges.json> <submission.json> <new folder>` in the run's `src/`, under the switches in `specs/neo/$RUN.environment.json`.

## Time and memory at full size
**The seconds of an epoch on a free card are not measured**: card 2 always had other jobs. Measured beside them:

| on the card | an update | an epoch |
|---|---|---|
| no other job known, 7 updates only | 1.70 to 1.82 s | about 150 s [calculated] |
| one small job | 2.2 to 2.9 s | about 240 s [calculated] |
| three to five small jobs | 3.8 to 11 s | 468, 478, 786, 972 s (HALF=1), 693 s (HALF=0) |

MANY alone took 66 to 69 s. From epoch 213 on every second update also tries other codes; its questions take about 1.5 times as long.

**Memory:** the questions of the two steps at most 45.6 GiB (HALF=1) and 44.5 (HALF=0), the ordinary batches 55.0, reserved at most 55.23 GiB. **Disk:** about 1.8 GB (MANY's size); 39 GB are free on /data.

**Expected end, counted from the start** [calculated]: first update after 5 to 6 minutes.

| | epoch 205 | 220 | 250 | 330 |
|---|---|---|---|---|
| quiet card | 20 min | 1 h | 2 h 15 | 5.5 to 6 h |
| one small job beside | 25 min | 1.5 h | 3.5 h | 9 h |
| three to five beside | 45 to 85 min | 3 to 5.5 h | 7 to 13.5 h | 17 to 35 h |

Then 10 to 30 min of evaluation and up to 12 min of search. The 3.5 h in DESIGN.md are too few.

**The search needs a quiet card.** One view took 58 s on a quiet card and 654 s with four small jobs beside; then 12 minutes are enough for about one of the views.

## What was repaired after the two checks
- **The questions about two steps no longer take over the network's update.** Their gradient in the network is cut to length 0.15 (`CUT`), WEIGHT stays 0.6. Ordinary loss against MANY's, HALF=1:

  | epoch | 201 | 202 | 203 | 204 |
  |---|---|---|---|---|
  | without the cut (the checker) | +13% | +35% | - | - |
  | with it | +2.6% | +2.9% | +4.3% | -0.6% |

  The steps still learn: right over the guess 9.3% in epoch 203 and 14.1% in 204, marks right 4.4% and 13.7%. The cut acts in every update.
- The nearest code is looked up in full precision (in half precision training and reading could name different codes).
- The log says how often another task's code was taken, how long the gradient was and how often it was cut.
- The verdict compares exact shares; it did not at the limits before. New limit at epochs 202 to 205. The watcher may start late.
- An old submission or score of the search is deleted before a new search; before, the verdict could read it.
- HALF=0 needs its own name (`_xwhole`).

Not repaired: the tries still hardly change a code (rule of 4 nats). The left-out check of the search is weaker for the smallest demonstration; a wider search changed none of 31 verdicts and costs half of the views.

## Checks run after the repairs, all passed
- `tests/small.sh`, `small_moves.sh`: switched off and with weight 0 the run is MANY bit for bit; stop and go on bit for bit.
- `tests/compare_trial.py`, both arms: losses and codes as in the trial. `tests/real_start.py`, both arms: MANY's 124 tensors and 108 averages, goes on at epoch 201.
- `tests/test_no_answers.py`: the solutions are opened only after the submission is written. `test_exact.py`, `test_verdict.py`, `test_stale.py`, `test_list_search.py`, the launcher's files and refusals, `make_patch.sh`.
- `tests/full_size.sh`: the real launcher in a test folder, HALF=1 epochs 201 to 204, HALF=0 167 updates; stopped after 202 and gone on, first ten updates with the same printed losses.
- `tests/end_of_evaluation.py` on the real checkpoint of epoch 203, one view: first attempts unchanged, 29.0% with and without lists.
- `tests/watch_try.sh`: all looks and verdicts from 205 to the end, on the gate's network under a made-up log and made-up scores.

## Not tested
- Anything after the start of epoch 205 at full size, so also whether ordinary loss and steps live together over 130 epochs. 5% is a limit, not a forecast.
- An epoch on an empty card.
- The tries (from epoch 213) at full size with the cut: only 29 updates without it.
- Another cut than 0.15. A run with 0.08 was planned and not made.
- The launcher and `mdlarc_neo_go_on.sh` on the real folders. For going on, the script's text was run on the test folder.
- The whole evaluation: 80 views and the 12-minute search with all its views.
- `marks/many.sh` in the watcher (switched off in its test).
- A second seed. The noise between seeds is 2 to 4 points of the score.
- After the change of the nearest code the comparison with the trial was run on the processor only, not on the card.

## When reading the marks
- *which* counts right answers, not right marks: in the test 10 of 20 had right marks. Read "marks alone" beside it.
- In 5 of 260 *which* squares the "wrong part" is the same choice under another name.
- *do* changes by about 1 point with the batches.
- A list needs to hold in one view only, even if the other views refuse it.

## The gates
- Gate 1: "between". The same first code for the same choice in 2.5% against 1.1% of the pairs (HALF=1) and 3.4 against 1.2 (HALF=0); at least 10% and 3 times were asked.
- Gate 2, both finished arms (*right*): marks right 56.7 and 58.2%, but sharing 6.8 against 2.2% and 2.6 against 0.8%: missed. The two *cost* arms still run.
- Gate 3 (single choices practised beside) runs since 19:16. Its test of 100 updates is no result.

**This package is the design of gate 1.** What gates 2 and 3 add (a colour beside each code, 64 codes, a code is taken when all cells come out right, easy tasks first, practice) is not in `tree/`. If one of them says go, that has to be built in and checked first; a start of this package as it is would train the design that did not pass.
