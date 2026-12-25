# MANY and FEW: the training code (toy-NEO, 26 December 2026, 01:00 to 02:20 KST)

**It is ready to start.** The finished run `neo_on_arc_base_spliced_off_bank_all6_s42` can now practise 4,000 further questions an epoch about tasks of the BARC pool. Its own batches stay exactly what they were. MANY and FEW differ in the list of ids and in nothing else. No long training was started, nothing in the repository or in /data was written.

Words: *measured* = timed or read off a card, *counted* = counted over real batches, *read* = from logs or code, *worked out* = calculated from those, *guessed* = said so.

## One example

Task `s099110` of the pool: a small checkered strip is repeated once more, `4949 / 9494` becomes `49494949 / 94949494`. It has 10 pairs and is in both lists.

- MANY: it comes 13 times in 330 epochs. First in epoch 12, update 40: pair 1 is asked, pairs 3, 5 and 6 are shown, turn 3. Then in epoch 49: pair 8 asked, pairs 2, 4, 9 and 10 shown, turn 6. All 10 pairs are asked before one is asked again (epoch 256).
- FEW: the same questions in the same order, but the first four already in epoch 1. It comes 1,320 times, so every pair is asked 132 times, with other shown pairs, turns and colours.

## How to start

Copy the three files of `launcher/` into `/home/minjun_dev/toy-NEO/scripts/arc/external` (they also work from where they are), then

    mdlarc_neo_many_run.sh neo_on_arc_base_spliced_off_bank_all6_many_s42 <GPU 0-3>
    mdlarc_neo_many_run.sh neo_on_arc_base_spliced_off_bank_all6_few_s42 <GPU 0-3>

- It takes the code of `mdlARC_neo_bank`, applies `mdlarc_neo_many.patch`, checks every other source file against the finished run, and takes switches, settings, task file and evaluation (80 views, 400 tasks) from the finished run's folder.
- It copies the pool into `<run folder>/pool`, read-only: about 0.6 GB on /data a run. **Reason:** the loader reads the pool through a memory map. When another agent rewrote the pool during one of my tests, the loader died with "Bus error".
- It reserves 55 GiB as the training starts, wants 60 GiB free, and prints the literal pid.
- `ONLY_FILES=1` makes the files and starts nothing. Tests: `MDL_WORK`, `MDL_RUNS`, `VIEWS`, `OVER`, as in `tests/few_run.sh`.
- A stopped run goes on with the existing `mdlarc_neo_go_on.sh <name> <GPU>`. Wait about ten seconds after the stop: a loader process lives a little longer, and the script then says "is alive". This happened in my test.

## What was decided

| question | decision | why |
|---|---|---|
| How do extras enter? | As further batches inside every update, before its two ordinary ones, from a loader of their own. 47 or 48 questions an update, in 2 parts. | The ordinary loader is not touched, so its batches cannot change. |
| Updates, learning rate | 85 updates an epoch and the same learning rates as before | A difference to the finished run then comes from the extra questions, not from more steps. |
| Weight | update = mean loss of the ordinary batches + 0.6 x mean loss over the answer tokens of the extras | Extras have 0.61 times as many answer tokens, so one answer token counts about as much in both. Same number for MANY and FEW. |
| Clipping | unchanged, on the sum | The extras therefore also take part in the limit of the step. |
| Which question | a function of (seed, epoch, update) only | A run that goes on needs no memory of what was asked. |
| Colours | rule of the earlier tasks with many pairs: all colours exchanged at random, one that stands only in the answer keeps its place | Otherwise an answer could need a colour that nothing shows. |

The running means of the codebook count the extras as one more batch. The extras carry no name, are never spliced, and do not end up in the checkpoint; it only keeps their number, the number of tasks, a fingerprint of the pool and the weight. Going on with other values is refused.

## Differences to the original tree

`launcher/mdlarc_neo_many.patch` is the exact difference. `src/more_tasks.py` is new; `src/train.py` has one changed line and otherwise only additions. All other files are the same byte for byte, among them the evaluation. Switches: `MDLARC_NEO_MORE`, `_MORE_FROM`, `_MORE_IDS`, and two I added, `_MORE_WEIGHT` (0.6) and `_MORE_TOKENS` (60,000, the most tokens of one part).

## Size, time, memory

Counted on the final pool (written 01:28; 100,149 tasks in many.txt, 1,000 in few.txt), extras over all 330 epochs, ordinary batches over epochs 1 to 3:

| an epoch | ordinary | extras MANY | extras FEW |
|---|---|---|---|
| questions | 5,440 + 2,040 practised | 4,000 | 4,000 |
| tokens | 8,552,002 | 5,480,121 (+64.1%) | 5,538,625 (+64.8%) |
| answer tokens | 1,111,440 | 682,062 | 691,572 |
| largest batch or part | 75,678 | 50,657 | 48,747 |
| times a task comes in 330 epochs | | 13 to 14 | 1,320 |

- **Time.** Measured with the full network, compiled, on GPU 2 beside another training, with batches of about 8,000 tokens (a sixth of the real size): an extra token costs 0.975 of an ordinary one (median of 110 neighbouring pairs, middle half 0.92 to 1.06). Read: the finished run took 41.2 s an epoch when alone. Worked out: **about 67 s an epoch, 1.63 times as long**, 6.2 hours of training and about 6.5 with compiling and evaluation. With a neighbour on the card the seed 43 run took 73 s an epoch; that would become about 119 s, 11 hours.
- **Memory.** Measured: 0.620 GiB per 1,000 tokens for extras, 0.636 for ordinary batches. Worked out: the largest part needs about 32 GiB, the largest ordinary batch about 48. So the peak should stay the finished run's (read: 54.0 GiB allocated, 55.0 reserved). **Not measured at full size**, because of the 9 GiB limit.
- **Loader.** Measured: 2.0 s for the extras of a whole epoch with 4 processes; the training never waited for them (0.0 s).

## Tests

| what | result |
|---|---|
| Ordinary batches with 4,000 extras beside them, against the original tree without | **all 330 epochs, 56,100 batches: none differs.** Practised questions are part of the batches. Same initial network, same random numbers. |
| `MDLARC_NEO_MORE` unset, changed against original tree, CPU, full precision | losses of 40 batches, gradients of 2 updates, weights after 20 updates: same to the last bit |
| Gradient of an update with extras against one worked out by hand, double precision | apart by at most 2.4e-15 at weight 0.6, by 0 at weight 0 |
| Questions, final pool, 330 epochs, both lists | no (task, coming) twice; every round holds every task once; 6,824 questions read back from their tokens equal the raw pairs, turned and recoloured by one map |
| Stopped after 2 of 4 epochs and gone on, against not stopped, CPU, no loader processes | 128 batches and parts, all log lines and all weights the same |
| Same on GPU 2 with loader processes | 160 batches and parts the same; figures differ slightly, see below |
| Going on with another weight, another pool, or without the extras | refused |
| Launcher, tiny network, final evaluation with 2 views | MANY: 3 epochs. FEW: 4 epochs, stopped by its pid after 2, gone on with the go-on script. Both through to the score, 0 of 400 as expected of so short a training. Peak 6.2 GiB. |
| Folders of MANY and FEW made by the launcher | differ in the run name and the two paths alone |
| Launcher refuses | wrong name, GPU 5, wrong seed, other settings without a word in the name, test options without test folders, card held by a training, too little memory, existing run, existing log, unfinished pool, a kept-out task in many.txt |

Log lines of an epoch, from the FEW test (the usual `epoch=` line counts ordinary questions only):

    more epoch=4 asked=4000 right=0.82% color_accuracy=88.81% loss=0.3259 ... tasks_this_epoch=1000 tasks_so_far=1000/1000 round=16 parts=170 waited=0.0s

`right` is counted like `exact_output_accuracy` of the ordinary line: every answer token is predicted from the right tokens before it, with dropout. It is easier than solving a task. For FEW it will rise because the tasks are known, so compare MANY and FEW by the evaluation, not by this number.

## Failures and limits

1. **A run that goes on gets the same questions but not the same dropout**, already in the original code. Measured on the original tree: with loader processes 4 of 8 log lines differ after going on, without them none. The likely reason (read, not proved): the loader draws one random number when it first starts.
2. My first counts used an earlier state of the pool (100,627 tasks, another few.txt). The pool was rewritten at 01:28; the figures above and the FEW test use the final one. The MANY launcher test, the resume tests and the time and memory measurement used the earlier one, the 330-epoch batch comparison a still smaller one. `pool_final/`, which the counts and the FEW test read, equals the pool on /data byte for byte (compared at 02:18). The fingerprints a checkpoint must show: `a0a28ca47c2b74f0` for MANY, `9edcb34a3fb8f802` for FEW.
3. The pool holds 5 to 10 pairs a task, not about 30, so "another pair each time" ends after at most 10 comings. From then on only shown pairs, turn and colours are new. In MANY that is the last 3 or 4 comings of a task with 10 pairs, more for a task with fewer.
4. Exchanging colours spoils rules that hang on a colour's own value. `h041633` sorts pixels "according to their RGB values"; after the exchange its answer can no longer be found. The ordinary tasks are recoloured too. How many tasks of the pool are like this was not counted.
5. Weight 0.6 is a decision, not tuned.
6. Not tested: the full network at full batch size, seed 43, the refusal at less than 6 GiB of disk, and whether `launch_run.py` writes into the shared `assets_tmp` that every launcher links to.

## Used

About 27 of 60 minutes of GPU time (GPU 1 and 2, under 9 GiB, under the locks). My copies of the earlier pool and the pool folders of the test runs are deleted again; `pool_final/` is a copy of the final pool. Tests are in `tests/`, their logs in `out/`, the runs in `run/` and `run2/`.
