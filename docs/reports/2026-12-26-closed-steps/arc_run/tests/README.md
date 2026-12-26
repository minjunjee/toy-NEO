# Tests of the two closed steps (26 December 2026, KST)

**This file is the builder's, from 13:10 to 16:10 KST. After the repairs (18:00 to 19:40 KST) the tests were run again; what holds now stands in `../README.md`, section "Tests". The full-size test that was missing here is `full_size.sh`, read with `beside.py`.**

Run from this folder. PY = `/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B`. Outputs in `out/`, big files in `../scratch/`. Card 2 only through `./gpu.sh <GiB free> <minutes> <command>` (gpu2.lock); without it the scripts see no card.
Of the other part (search and marks): `as_run.py`, `env.sh`, `debug.py`, `speed.py`, `lists_found.py`, `by_reading.py`, `test_list_search.py`, `test_verdict.py`, `standin/`.

## What was run

| | command | card | result |
|---|---|---|---|
| tasks | `PY list_tasks.py` as in the launcher | no | 14,391 pool tasks + 125 ARC training tasks, 86,605 pairs, `fe37bdf112ef4983`, 3 s; the launcher made the same file again, twice |
| same as the trial | `SMOKE=cpu PY trial_side.py half <file> 4`, `PY compare_trial.py half <file>`, and `whole` -> `out/compare_*.txt` | no | **passed**: batch the same tensor for tensor, losses to all printed digits (half 3.1121578 without tries, 3.1067708 with 6; whole 3.0593445, 3.0425839), codes, vectors and moved codes the same, whole gradient 2e-7 off, worst tensor 8.4e-6; also with 11 or all 28 layer applications computed again |
| same on the card | `./gpu.sh 12 8 bash ../scratch/trial_gpu.sh`, 24 tasks; again with the final code: `./gpu.sh 12 6 ./compare_gpu.sh` -> `out/compare_gpu.txt` | yes | **losses passed** to 7 digits (half 3.7072978 / 3.6993313, whole 3.7774200 / 3.7646909), same codes, vectors within 3.3e-6, whole gradient 1.1e-3 to 1.3e-3 off. Single small tensors are up to 11% off (41% in the first run) and change from run to run: the card's sums do not repeat |
| (a) switched off | `./small.sh` -> `out/small.txt` | no | **passed**: small network, 6 epochs, 48 updates, NorMuon, further questions: 434,111 weight numbers, 499,754 of the optimizer, 5,056 of the random state the same to the last bit as with MANY's tree |
| (b) on, weight 0 | same | no | **passed**: begun after epoch 2, at epoch 6 everything MANY has is the same to the last bit as in MANY gone on by itself |
| (d) stop and go on | same | no | **passed**: stopped after epoch 4 and gone on: weights (464,621), optimizer (559,650), random state, questions and ordinary batches the same to the last bit |
| (d) with moved codes | `./small_moves.sh` -> `out/small_moves.txt` | no | **passed**, the same to the last bit; 20 epochs, stopped after 13, codes moved from epoch 12 to 17. Run with the code before `again` was put in |
| refusals of the training | `small.sh` | no | **passed**: other HALF, other weight, steps switched off, a start file that has steps already |
| (a), (b) on the card | `./gpu.sh 12 12 ./small_gpu.sh` -> `out/small_gpu_none.txt`, `./gpu.sh 12 6 ./resumed_gpu.sh` -> `out/resumed_gpu.txt` | yes | **as far as the card can say**: nothing repeats to the last bit there, not even MANY's tree twice (weights up to 0.070 apart, resumed twice 0.012). Tree switched off against MANY 0.117; weight 0 against MANY resumed from the same checkpoint 0.011. The random state is the same to the last bit in both |
| compiled as in the run | `SCOPE=model` in `small_gpu.sh` -> `out/small_gpu.txt` | yes | MANY's tree and `half` ran through (417 s and 311 s, nearly all compiling); then the 14 minutes were over (exit 124), the other four runs were made without compiling |
| the real start | `PY real_start.py <run folder made with ONLY_FILES=1>` -> `out/real_start.txt` | no | **passed**: full network, all data, MANY's own epoch 200: seed and data the same, all 124 tensors and the averages of 108 tensors the old ones, goes on at epoch 201 after 17,000 updates. Stopped before the first batch. `SEED=43`: refused |
| launcher, files | `ONLY_FILES=1 MDL_WORK=<test> MDL_RUNS=<test> ../mdlarc_neo_lists_run.sh neo_on_arc_base_spliced_off_bank_all6_many_lists_from200_s42 2` | no | -> `out/launcher_files.txt`, HALF=0 and 1: **passed**: only `checkpoint_epochs [] -> [220]` and the run's name differ from MANY's settings, the two arms only in HALF; `real_start.py` passed for both |
| launcher, refusals | `./launcher_refusals.sh` -> `out/launcher_refusals.txt` | no | **passed**: 9 refusals, no folder made |
| launcher, a whole small run | `./gpu.sh 12 15 ./launcher_small.sh many`, then `lists` -> `out/launcher_small*.txt` | yes | **passed after one repair** (below): tiny network, all data; MANY 3 epochs, then the steps from its epoch 2 to 5 through validation, training, checkpoints and into the evaluation. `foretell` 0.50, 0.28, 0.20; `marks_right` 0.02, 0.94, 0.57%; 201 s with compiling, then 61 s an epoch (MANY 28 s). Stopped by its pid after 660 s, in the fourth of eight views of the search: the score line was not reached |
| going on, through launch_run.py | `PY real_start.py <that run's folder> <its tiny.epoch04.pt>` -> `out/real_go_on.txt` | no | **passed**: goes on at epoch 5 with the same weights, averages and questions ("begun" 2). `mdlarc_neo_go_on.sh` itself was not run (its folders are fixed); it writes the same settings file |
| size of an update | `PY tokens.py 1700` | no | 47.55 questions; 59,116 tokens with a gradient, most 92,751; 0.06 s to make a batch, most 0.51 |
| patch | `./make_patch.sh` | no | MANY's tree with the patch is `tree/`, byte for byte. To be run after every change in `tree/src` |

## (g) Time and memory
`./gpu.sh 12 10 bash ../scratch/g2.sh` -> `out/timing_beside.txt`, `g3.sh` -> `out/timing_token.txt`: the questions alone, full network, BESIDE MANY's training on the same card.
- States kept in every layer: 0.74 GiB a thousand tokens (38 updates of 2 tasks, 9.4 GiB at 12,503 tokens). At the mean update that is 44 GiB, at the largest 69 GiB [calculated], more than MANY's 55. So `list_tasks.again` computes the
  first layer applications again as soon as an update has more than 60,000 tokens; the numbers stay the same (table), the memory stays near 45 GiB [calculated].
- All layers computed again: 4.6 GiB at 77,832 tokens. Time of an update beside MANY's training: 1.80 s with tries, 1.30 s without (HALF=1), 1.54 and 1.00 s (HALF=0).
- Partly computed again, full-size updates, limit set to 5,000 tokens (`g4.sh` -> `out/timing_partly.txt`): 7.2 GiB at most (HALF=1), 6.4 (HALF=0). With the limit of the run, 60,000, that makes 45 to 50 GiB [calculated].
- **Not measured: a full-size update with the run's own limit, and an epoch with the ordinary training.** Card 2 was never free. Done later: `../README.md`.

## What the tests found
- `ablation_validation.py`, which launch_run.py runs before every training, builds small networks without a program and stopped the first start of the launcher. It now leaves the two steps out.
- My first estimate of the memory (17 GiB) was wrong by more than twice, see (g).

## Not run
- The launcher's refusals that need the real folders or a real start: other settings without `_x<word>`, a held card, too little free memory. Read in the code only; the last two are `room` of mdlarc_neo_held.sh, unchanged.
- One launcher test command was refused by the permission system and was not run: a loop of refusal checks, part of it against the real run folders. `launcher_refusals.sh` tests only what needs neither those nor a start.

## A mistake
At 13:13 KST two runs of `compare_trial.py` went to card 0 instead of the processor, for under a minute, with up to about 9 and 7 GiB; one ended by its own limit. The training there (pid 28522) went on at its usual 81 to 85 s an epoch. `env.py` and `trial_side.py` now hide every card unless `gpu.sh` gives one.

## Differences from the trial (arc/trial.py), on purpose
- The gradient of the steps and that of the network are cut to length 1 separately (the trial: together), so that weight 0 cannot touch the ordinary training.
- The rate of the steps follows the training's schedule after a warm-up of 60 updates; the trial had its own schedule.
