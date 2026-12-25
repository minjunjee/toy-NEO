# Which repair of the colour place deserves the long run

Trials from 19:12 to 22:05 KST on 25 December 2026, GPU 3. Marks and limits were written at 19:12, before the first trial (`MARKS.md`).
**[m]** measured by me, **[r]** read in a log or in the other parts' reports, **[c]** counted, **[g]** guessed. Brackets are 95% intervals over tasks. Training tasks and their new grids only; no evaluation task was read.

## Answer

**Start from epoch 100 of the finished run (START) and take off what all pairs share before a place asks for its colour (CENTRE). Leave the price at 0.001. Nothing else.**
It passes all four marks, with two different draws of the new parameters. Starting from epoch 100 alone does not: every place is at "none" and stays there.

| | epoch 115, first draw | epoch 108, second draw | run without the colour place |
|---|---|---|---|
| 1. pairs that name a colour, of those that paint one new colour | 98.5% | 98.3% | - |
| 1. "none" at places 5 and 6: three epochs before, last three | .79 .69, then .80 .69 | .84 .70, then .81 .70 | - |
| 2. read in one recolouring, asked in another, rules naming one colour, right | **46.9 [39, 54]** | **43.9 [36, 51]** | 10.1 [7, 14] at 100, 9.9 [6, 14] at 150 |
| 2. as a share of one recolouring | 101% | 99% | 22%, 20% |
| 3. whole answers in the log, mean of the last three epochs | 27.85% | 26.72% | 27.66%, 26.95% (the same epochs) |
| 4. pairs that name the painted colour (by chance) | **96.9% (4.5)** | **96.2% (4.1)** | - |

All [m], the log of the run without the colour place [r].

**One example** [m]. Task 00d62c1b fills holes with yellow. Its six pairs are read in a colouring where yellow is called 3: place 6 names 3 in all six. Where yellow is called 8 it names 8 in all six.
The colour is then carried over and new grids are asked in the ordinary colouring: 11 and 9 of 16 are right. After START alone all places name nothing, and 2 of 16 are right in both cases.

## All arms

"Right colour": pairs on new grids, each in random recolourings, of the 89 tasks that paint exactly one new colour; in brackets what the program of another task gives. "Other colouring": mark 2, rules naming one colour, % right.
"Whole": mean of the last three epochs of the log (fewer if fewer ran), in brackets the run without the colour place in the same epochs.

| arm | epochs | "none" at places 1 to 6, last epoch | right colour, % | other colouring, % right | whole, % | verdict |
|---|---|---|---|---|---|---|
| **A `centre100`** START 100 + CENTRE | 101-115 | .99 .91 .85 .89 .80 .69 | 96.9 (4.5) | 46.9 [39, 54] | 27.85 (27.66) | **passes** |
| **F `centre100_other`** A, other draw | 101-108 | 1 .99 .93 .90 .81 .70 | 96.2 (4.1) | 43.9 [36, 51] | 26.72 (26.95) | **passes** |
| C `centre100_free` A with price 0 | 101-108 | .98 .92 .92 .85 .76 .67 | 97.8 (4.6) | 47.6 [39, 55] | 26.71 (26.95) | passes, names more that is wrong |
| B `plain100` START 100 alone, on from `full100` | 104-105 | 1 at all six since epoch 102 | 0 (0) | 10.1 [7, 14] | 20.49 (26.80) | dead, stopped by my rule |
| D `centre_scratch` from nothing + CENTRE, no price; on from `centre_scratch_free` | 5-12 | .37 .28 .34 .26 .42 .21 | 54.9 (41.6) | 0.0 | 1.02 (1.11) | fails; open, see below |
| E `centre50` on to epoch 60 | not run | | | | | left out, reason below |
| G the winner on to epoch 150 | not run | | | | | no time |
| *Trained by the other part, measured by me:* | | | | | | |
| `apart100` = A in their test copy | 101-103 | 1 1 1 1 .82 .71 | 95.8 (3.9) | 40.6 [33, 48] | 24.42 (26.21) | too short |
| `centre50` START 50 + CENTRE, half-size batches | 51-53 | 1 1 1 .97 .82 .69 | 97.2 (4.2) | 29.7 [23, 37]; without the place 5.7 [3, 9] at 50 | 14.38 (15.41) | works, short |
| `full100` START 100 alone | 101-103 | 1 at all six | 0 (0) | 9.2 [6, 13] | 19.43 (26.21) | dead |
| `ban100` START 100, "none" barred | 101-103 | barred | 60.4 (60.3) | 7.8 [4, 12] | 18.59 (26.21) | names a fixed colour a place |
| `free100` START 100, price 0 | 101-103 | 1 1 1 1 .96 1 | 0 (0) | not measured | 19.34 (26.21) | dead |
| `draw100` START 100, 10% drawn | 101-103 | 1 at all six | 0 (0) | not measured | 19.17 (26.21) | dead |
| `apart100_mean_only` CENTRE without its parts 2 and 3 | 101-102 | .79 .68 .65 .70 .61 .59 | 95.4 (15.3) | not measured | 22.92 (26.16) | right, but 74% of the pairs of rules without a colour name one |
| `apart100_no_keys_half` CENTRE without its part 2, half-size batches | 101-102 | 1 1 1 1 .87 .72 | 94.2 (4.1) | not measured | 23.38 (26.16) | like A |
| `scratch_three` from nothing: ban, late price, drawing | 1-2 | 0 .01 0 0 0 0 | 60.5 (60.3) | not measured | 0.01 (0.01) | names a fixed colour a place |

## What each arm says

**CENTRE is needed.** Without it nothing is named in epochs 102 to 105, and the recolouring then does harm: rules that name a colour are right in 13.9% instead of about 45, and whole answers stay 6 points behind [m].

**The price is not needed to hold the naming, but it keeps the rest silent** [m]. With price 0, epoch 108: 18.7% of the pairs that paint one colour name a wrong one besides (with the price 8.6 at the same epoch, 6.7 at 115); 9.0% of the pairs of rules without a colour name one (4.0 and 2.6).
Marks 2 and 3 are the same either way. The price is the old value, so keeping it adds no switch.

**The finished run as a start is needed, as far as I saw.** From nothing the places go on naming without a price, 3.6 colours a program at epoch 12. The painted colour is among them in 47% (chance 39) at epoch 5, 38% (39) at 10 and 55% (42) at 12, with a wrong one besides in 99% [m].
- My written rule (at chance after ten epochs) calls it dead. At epoch 12 it was above chance for the first time clearly, so I do not say it can never work.
- It has more against it: only 21 codes can be told apart at epoch 12, and it needs the price switch on top.
- Rules asked in another colouring say nothing there: at epoch 12 hardly anything is right yet (0.7% of new grids).

**From 50 or 100?** Both name the right colour after three epochs. I left out `centre50` on to 60 because it could not have changed the choice: from 100 costs less, and the finished run has a checkpoint at 100 to compare with.
A start at 50 leaves the codes 50 more epochs to lose their colour. Whether that helps is not known.

## What changes beyond the marks (first draw)

| | epoch 103 (`apart100`) | 105 | 115 | second draw, 108 | without the place, 100 / 150 |
|---|---|---|---|---|---|
| pairs that name both colours, 16 tasks that paint two new ones | 22.7% | 21.9% | 46.1 [30, 62] | 52.3 [36, 68] | - |
| the same, all 62 rules that name two or more | 8.9% | 9.1% | 18.5 [12, 26] | 20.8 [14, 28] | - |
| these 62 rules, other colouring, right | 11.3% | 12.9% | 15.3 [10, 22] | 12.5 [7, 18] | 0.8 / 2.4 |
| codes that stay when only the painted colour changes (mark 6) | 64.1% | 65.3% | 75.3 [72, 79] | 71.6 [69, 75] | 55.9 / 58.4 |
| the same at place 6 | 11% | 7% | 44% | 20% | 2% / 2% |
| rules without a colour, another rule's colours beside the codes: still right (mark 5b) | 84.6% | 85.4% | 84.0% | 89.9% | - |
| codes that can be told apart | 419 | 418 | 395 | 411 | 424 / 431 |

- Programs begin to name two different colours, and the colour begins to leave the codes. Both are far from finished: in the example code 6 is 417 where yellow is called 3 and 245 where it is called 8. The executor no longer goes by it.
- START alone also raises mark 6 (78.3% at 105), because there nothing can say the colour any more. Mark 6 alone proves nothing.
- **Against the run without the place on new grids** (its value drawn as a straight line between epochs 100 and 150), epoch 115: all rules +2.6 points [+1.0, +4.3]. I would not call this a gain. Rules without a colour are 2 to 4 points higher in every arm from 100, the dead ones too, so the checkpoint at 100 may simply be a low one [g].
  Rules with one colour +1.3 [-2.1, +4.7], with two or more +2.7 [-1.3, +7.0]: not separable from zero.
- No sign yet that tasks share codes. I did not measure it.

## Cost

| run | epochs left | hours of training | control |
|---|---|---|---|
| **from epoch 100** | 230 | 6.0 | the finished run, same seed and order of data, with checkpoints at 150, 200, 250, 300 |
| from epoch 50 | 280 | 7.3 | the same, one checkpoint more |
| from nothing | 330 | 8.6 | the same |

Hours are the sum of the control's own epochs [c], with the card alone. The colour place takes 2 to 3% more [r]. The evaluation comes on top. Largest memory in my full-size trials 36.5 GiB [m]; the control's log shows 39.2 [r].
On GPU 3, beside other jobs, my epochs took 112 to 227 seconds instead of 94 [m].

## The long run

1. Copy `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/tree/mdlARC_neo_argument` to a new folder in `/data/minjun_dev/toy-NEO/arc/external`, for instance `mdlARC_neo_argument_start`.
2. The launcher does not know the two names. A patch is ready, `try/launcher/launcher.patch`. It applies, a wrong name and a tree without the switches are refused [m]. **A real start through it was not tried.**
   `cd /home/minjun_dev/toy-NEO && git apply /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/try/launcher/launcher.patch`
3. Then:
```
SOURCE=mdlARC_neo_argument_start ARGUMENT=colour ARGUMENT_CARRY=1 ARGUMENT_CENTRE=1 \
ARGUMENT_START=/data/minjun_dev/toy-NEO/runs_mdlarc/neo-on-arc-rearc-s42-d384-e330/pretrain/tiny.epoch100.pt \
bash scripts/arc/external/mdlarc_neo_program_run.sh neo_on_arc_rearc_colour_carried_centred_s42 <GPU> rearc codes
```

What to look at (limits are guesses, taken from the trials):

| when | what | trial | stop or look if |
|---|---|---|---|
| epoch 105 | log, `none=` at place 6 | .70, .70 | above .90 |
| epoch 110 | log, whole answers | 27.0% (control 27.4) | under 26.4 |
| epoch 150 | `marks.py`, other colouring, one colour | 46.9% at 115 | under 30 |
| epoch 150 | `right.py`, the painted colour | 97% | under 70 |
| epoch 150 | `marks.py`, codes that can be told apart | 395 at 115 | under 300; the number fell from 418 to 395 |

## Failures

- **The arm from nothing began 25 minutes late.** `trial.sh` refused it at 20:51 (22 GiB free) and five times from 21:04, because it counted small trainings of another part at 44 GiB each. `trial_wait.sh` counts them with their own limits. It ran from 21:16 to 21:57.
- Two planned arms were not run: `centre50` to epoch 60, and the winner to epoch 150, where the control has a checkpoint.
- The control has no checkpoint between 100 and 150 and I did not resume it. Comparisons on new grids stand between those two values; the log comparisons are epoch for epoch.
- The planned length of A's repeat and of the price-0 arm was 10 epochs; they had 8.
- `right.py` failed once on a mistake in it (repaired), and four measurements asked for checkpoints of arms that had not run.

## Not checked

- The ARC score. More than 15 epochs. A second seed of the whole training: the second draw changes only the new parameters.
- Whether naming holds as the learning rate falls and the answers get nearly all right.
- The control in which demonstrations and question are recoloured alike.
- Which of the three parts of CENTRE matter in a long run. The other part's two-epoch trials say part 1 is the repair and part 3 keeps places silent; part 2 is not shown to be needed.
- "Right colour" is the colour that is new in the output. Where the rule names one colour but it already stands in the input, less is named: over all 106 such rules 78.3% name it and 20% name nothing (epoch 115) [m].

## State of the machine

- The dead run (626676, 627950) was already gone when I began, stopped at 18:02:46 KST in its 43rd epoch, not by me [r]. Its files are untouched.
- I stopped one process, my own `plain100` (1331592), at 21:04.
- **At 22:04 nothing of mine runs on any card.** GPU 3 is not empty: `neo_on_arc_base_spliced_off_bank_all6_known_arc_s42` (1506914, 57 GiB, begun about 22:02) and two small jobs are on it, none of them mine, and the two paused processes. The launcher wants 57 GiB free, so the long run cannot start there before that job ends.
- I used GPU 3 only, wrote nothing to `/data` and nothing to the repository. This folder holds 1.8 GB.

## Files

In `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/try`: `runs/` (checkpoints with optimizer state), `marks/run.sh <trial folder> <checkpoint> <tag> right.py marks.py`, `marks/show.py`, `marks/against.py`, `table.py` (every epoch beside the control's), `marks/example.py`, `logs/`.
