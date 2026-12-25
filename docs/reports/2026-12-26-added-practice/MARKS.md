# The marks of section 19 for `neo_on_arc_rearc_spliced_off_added_practice_s42`

25 December 2026, measured 18:00 to 19:38 KST, one seed of every run. **Measured**: a network was run by me today. **Read**: taken from a file that was there before. **Counted**: from files, no network. **Guessed** is said where it stands. Intervals are 95%, tasks drawn again.

Runs, all in the best setting, last checkpoint (epoch 330):

- *no practice*: `neo_on_arc_rearc_s42`
- *all six codes read at once, no practice*: `neo_on_arc_rearc_all6_s42`
- *practice replaced questions*: `neo_on_arc_rearc_spliced_off_s42`
- *practice added*: `neo_on_arc_rearc_spliced_off_added_practice_s42`

The last two differ in two things, not one (read, section 19). The run with added practice keeps all original questions, and it also gets 16 short practice questions on small grids whose answers count 4 times. No run separates the two, so what I write about "added" against "replaced" may come from either.

## In short

1. The score mark fails. Both marks on shared operations pass with room, and so does the mark on wrong codes. The mark on tasks written in two shared parts lies between pass and fail.
2. No loss of six points shows on new grids of the training tasks. There the run with added practice minus the run without practice is -0.9 points [-3.0, 1.4], measured the way the score is (80 views, two answers). On the evaluation tasks it is -5.9 [-9.2, -2.6]. The loss on evaluation tasks is larger by 5.0 points [1.0, 9.0].
3. The run where practice *replaced* questions is different. It loses on both: 4.1 points on new grids of training tasks [1.8, 6.5] and 5.4 on evaluation tasks. So the two runs have nearly the same score and do not fail in the same place.
4. Added practice gave each of the 45 colour exchanges a name of its own, not a program made of two colours. Those programs hardly share codes with ARC's own rules.

## The table

| mark, as fixed on 25 December 06:48 | pass / fail | no practice | practice replaced questions | **practice added** | verdict |
|---|---|---|---|---|---|
| 1. score, 400 evaluation tasks | 67.5 / under 64.5 | 67.50 (read) | 62.12 (read) | **61.62** (read) | **fail** |
| 2. exchange of two colours in tasks that never met one | 47 / under 30 | 1.2 [0.3, 2.4] (measured) | 49.8 [41.9, 57.2] (read) | **63.6 [54.8, 72.3]** (measured) | **pass** |
| 3. the four turns that shared a spelling, in tasks that never met them | 30 / under 15 | 0.1 [0.0, 0.2] (measured) | 8.9 [6.9, 10.9] (read) | **57.7 [50.7, 64.1]** (measured) | **pass** |
| 2 and 3 with another operation's codes: exchanges, four turns | 5 / over 10 | 0.1, 0.0 (measured) | 1.1, 4.3 (read) | **0.1, 0.3** (measured) | **pass** |
| 4. tasks in two parts, each shared with a task of another rule, both needed, equal code numbers | 24 / 7 or fewer | 24 [15, 35] (measured again: 24) | 7 [2, 13] (measured again: 7) | **19 = 4.8% of 400 [11, 28 tasks]** (measured) | **neither** |
| beside 4: the same counted by what the parts do | no mark | 41 [30, 53] (read) | 40 [29, 52] (read) | **37 = 9.2% [26, 49 tasks]** (measured) | - |

Paired with the run without practice the score differs by -5.88 [-9.25, -2.62] (counted from the runs' own answers).

**What the marks mean by the words fixed in section 19.** The row that applies is "2 and 3 pass, 1 fails": the score is not lower because questions were taken away. That holds for this run. It does not hold for the run where practice replaced questions, which does lose on its training tasks (below). The sentence in that row that operations take up room in the codebook or the model is not shown by the marks.

**On mark 4.** 19 is under 24, so the last row of section 19's second table ("4 below 24": practice hinders sharing) is met to the letter, but the text of 10:07 says that this alone must not be read as "practice prevents sharing". By what the parts do it is 37 against 41 and 40, inside one another's intervals. Only 20 tasks are in both the list of 41 and the list of 37.

**Example for marks 2 and 3 (measured).** A task that never met an exchange in training is shown its own pairs, so its programs are its own. One more pair of single cells hands over the six codes of "swap red and blue", read on grids of other tasks. The answer has to be the task's answer with red and blue swapped. It is, in 63.6% of the questions the run had right without the swap. With the codes of another swap the answer is still wanted for red and blue, and 0.1% are right.

**Example for mark 4 (counted).** Task 6cf79266 covers empty 3 x 3 squares with blue: 495 495 495 48 48 412. The front comes from a8d7556c, which covers empty squares with red (495 495 495 495 495 146). The back comes from tasks that paint blue, such as 3aa6fb7a (379 48 48 48 48 412).

## Is the loss also there on new grids of the training tasks?

Same grids for all four runs: `lists-new.json`, 16 new grids for each of the 400 training tasks. None of the 6,400 inputs is in the training file (counted by me again). All four runs were trained on the same files (same checksums).

### One view, one answer (measured)

An answer is right when every token is the most likely one.

| | no practice | all six at once | practice replaced | practice added |
|---|---|---|---|---|
| **new grids, the run writes the programs from the task's own pairs** (6,400) | 69.5 | 71.8 | 64.2 | **69.3** |
| minus no practice | - | +2.3 [0.6, 3.9] | -5.3 [-7.1, -3.5] | **-0.2 [-2.0, 1.6]** |
| new grids, one fixed program of six codes handed over (6,400) | 67.4 | 70.5 | 63.3 | 67.6 |
| minus no practice | - | +3.2 [1.1, 5.3] | -4.1 [-6.1, -1.9] | +0.3 [-1.8, 2.4] |
| known grids, 16 a task from the training file (6,400) | 67.9 | 70.7 | 63.2 | 68.2 |
| minus no practice | - | +2.8 [1.3, 4.3] | -4.7 [-6.4, -3.0] | +0.3 [-1.4, 2.0] |
| evaluation tasks, for describing only (419) | 41.1 | 45.1 | 41.1 | 38.7 |
| minus no practice | - | +4.1 [-0.2, 8.3] | 0.0 [-4.1, 4.1] | -2.4 [-6.6, 1.9] |

`mdl_primitives.py` gives nearly the same on its own list of new grids for 380 tasks: 69.2, 63.9 and 69.1 (the second read, the others measured).

### 80 views, two answers, the run's own evaluation (measured)

This is what the score is, so only this row can be compared with six points. Two new grids of each training task, 800 questions.

| | no practice | practice replaced | practice added |
|---|---|---|---|
| **new grids of the 400 training tasks** | 82.0 | 77.9 | **81.1** |
| minus no practice | - | -4.1 [-6.5, -1.8] | **-0.9 [-3.0, 1.4]** |
| questions lost / won | - | 59 / 26 | 36 / 29 |
| evaluation tasks, score | 67.50 | 62.12 | 61.62 |
| minus no practice | - | -5.4 [-9.0, -1.9] | **-5.9 [-9.2, -2.6]** |
| how much more is lost on evaluation tasks | - | 1.2 [-2.9, 5.6] | **5.0 [1.0, 9.0]** |

All six codes at once, on the first grid only: 82.0 against 82.5 without practice, -0.5 [-3.2, 2.2].

### How to read this

- The score of the run with added practice falls on the evaluation tasks and not measurably on the training tasks. The interval still allows a loss of up to 3 points there.
- These two groups differ in more than one way. A training task has about 1,000 pairs in the training file. An evaluation task has only its own 2 to 7 demonstration pairs there (counted; mean 3.4), never the answer. So "unseen task" and "task with few pairs" cannot be told apart by this measurement.
- The run where practice replaced questions took them only from tasks whose answers are in the training file (read, section 14 of the design). The evaluation tasks kept all their sequences in both practice runs, and both lose there.
- The loss in single views is small everywhere. The share of the 80 views that is right is 1.0 points lower on evaluation tasks [-0.6, 2.6] and 0.5 lower on training tasks [-0.9, 2.0]. The score falls more because evaluation tasks have more questions where a few right views decide. Questions with 8 to 31 right views of 80 went from 101 to 78 of 419, those with 1 to 7 from 47 to 65 (counted). A question of the first kind is won in about 88% of the cases, of the second in 25% (counted over all four runs).
- No kind of training task loses clearly with added practice. I split the 400 by the colours a rule names, by domain, by length of the solution and by answer size: 17 groups, none with an interval away from zero. The largest is filling and framing, -3.5 [-7.2, 0.1]. With replaced practice several groups lose clearly: tiling -10.1 [-19.3, -2.7], filling and framing -7.3 [-10.7, -4.2], tasks that name no colour -6.9 [-9.3, -4.7].

## Extras, not among the marks

**One fixed program an operation, on grids of tasks that never met it** (`measure_operations.py`, all three measured today with the same tool, 120 to 860 questions a row):

| right % | no practice | practice replaced | practice added |
|---|---|---|---|
| exchanges | 5.8 | 95.8 | 100.0 |
| turns 2, 4, 5 | 64.4 | 100.0 | 100.0 |
| turns 1, 3, 6, 7 | 2.3 | 30.2 | 100.0 |
| the same four with another turn's program | 1.5 | 23.1 | 0.0 |
| 22 kinds none of these runs practised | 32.7 | 32.4 | 32.3 |
| 5 kinds held out | 40.0 | 38.0 | 42.0 |
| new combinations of parts | 3.8 | 4.5 | 4.7 |

Practice makes exactly the practised operations reliable and changes nothing for the others.

**The exchanges are names, not two colours** (measured, `colour_codes.py`). With replaced practice, a program put together from the codes of the two colours, learned from the other 44 exchanges, does an exchange in 99.6% (read). With added practice it does so in 8.3% [6.2, 11.2]. Places 1 to 5 hold 45 different codes for the 45 exchanges. "Swap black and blue" is 104 104 104 104 104 423 and "swap black and red" is 170 170 170 170 13 64. This is what the base setting did too (read).

**Those names stand apart from ARC's rules** (counted). The commonest programs of the exchanges use 92 of the 512 codes. Only 14 of these 92 occur in the programs of the 400 training tasks, in 13 tasks. With replaced practice it is 20 codes, 16 of them in ARC programs, in 63 tasks. The 400 tasks' programs use 392 different codes without practice, 388 with replaced and 324 with added practice. That added practice takes room in the book from ARC's rules is a **guess** that fits these counts. It did not cost right answers on the training tasks.

**Colours in painting rules are still shared** (measured, `colour.py`). Codes 5 and 6 taken from tasks with other rules paint the new colour in 87.0% [81.5, 91.9] of the questions, a third colour's codes in 0.0%. Without practice it is 95.3, with replaced practice 88.0 (read). When only the colour of a task changes, 3.2 of its six codes change, against 2.3 without practice and 2.0 with replaced practice (counted from the earlier files of the same tool).

**The last step of a longer rule exchanged for another operation** (measured): right in 6 of 95 questions on new grids, 13 tasks, and 3.2% with a wrong code. As before, longer rules do not come apart.

## How it was done, and where I left the fixed way

- **Marks 2 and 3 and wrong codes**: `mdlarc_neo_primitives_measure.sh`, then `by_turn.py`, the lines "never met, strictly", "its codes beside" and "another operation's codes beside". These are the lines that hold the fixed comparison values 49.8, 8.9, 1.1 and 4.3. The tool makes its own new grids for this setting: 6,384 pairs for 399 tasks, not in the training file, the same for all runs. It does not read `lists-new.json`; the run with replaced practice was measured in the same way. I only added `--memory 0.08`, to stay under 8 GiB.
- **Mark 4**: the numbers 24 and 7 do not come from `number.py` alone. It gives only the first step (76 for this run, 77 and 58 for the others). The last two conditions are in `final.py`, which is not in the repository. I took it and `programs.py` from the scratchpad folder `colour/acts` and changed only the output folder. As a check both old runs were done again from the start and gave 24 and 7.
- **Beside mark 4**: `table.py` unchanged, with cut after the fourth code, as for 41 and 40. It stopped at its own time limit once and went on.
- **80 views on new grids**: the run's own evaluation code with its own settings, but with batches of 24 for memory. First I checked for every view whether it would be written right. Only questions with 1 to 31 right views were then written and voted. None right was counted as lost and 32 or more as won, which held for all 389 and all 733 such questions of the four runs' evaluations. Checked on the evaluation tasks: 31.40 right views a question counted, 31.37 written, correlation 0.9998.
- The grids were fixed before looking: the first and the second new grid of each task.

## Failures, and what I did not check

- One seed of every run. Nothing here says how much a second seed would move the table. `neo_on_arc_rearc_s43` is still training.
- The training `neo_on_arc_rearc_all6_s43` on GPU 0 ended with an out-of-memory error at 18:01 KST. I had nothing on that card then: my start there was refused for lack of memory. I reported it to the main conversation. It was started again about 18:14 by somebody else. My processes stayed under 8 GiB each and ran on GPU 0 and 1, beside trainings, which they will have slowed.
- Some of my steps on GPU 0 ran after I had written that I would stay off it if the training was restarted. It was steady at 40 GiB and at least 13 GiB were free at every reading after that.
- The first start of the 80 views failed because the checkpoint had been moved; repeated.
- The training fit in the logs (70.6 against 67.4%) is not what I find on known grids (67.9 against 68.2). I did not look into what the log counts.
- Not checked: whether the evaluation tasks lose because their rules are unseen or because they have few pairs; which codes the evaluation tasks' programs use; the all-six run on the second new grid and on marks 2 to 4; how many of the exchange codes are shared with the seven turns.
- The 17 groups were looked at after the fact and without correction for their number.
- Writing the 80 views inside 8 GiB ran out of my own memory cap in some batches. The evaluation's code then split the batch and says that the attempts are unchanged; I did not check that apart.
- Known grids have no size limit and new ones have at most 900 tokens, so "known" being lower than "new" says nothing about learning by heart.
- Evaluation answers were used here only to describe, never to choose anything.

## Files

In this folder: `out/by_turn.txt`, `out/compare.txt` (all groups), `out/score.txt`, `out/own-<run>.json` (every single answer), `views/check-*.json` (every view), `shared/out/` (programs, parts, final lists), `out/neo_on_arc_rearc_s42-primitives.json` (the run without practice; not copied to the repository), `out/operations-*.json`, `logs/`. Scripts: `own.py`, `compare.py`, `views.py`, `score.py`, `run.sh`.

Written by the tools outside this folder, for the marks: `docs/reports/neo-on-arc/neo_on_arc_rearc_spliced_off_added_practice_s42-primitives.json` (not committed), `runs_mdlarc/programs/neo_on_arc_rearc_spliced_off_added_practice_s42-primitives.json`, and `programs-`, `parts-`, `final-`, `table-` and `seen-` files of this run in `runs_mdlarc/colour_codes/out`. About 21 MB on /data.
