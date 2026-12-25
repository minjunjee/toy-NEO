# Why practice costs score in the best setting although the task questions were unchanged

Written 2026-12-25 22:26 KST. Folder: /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/added_practice/cause

Marks: (m) measured by me, (c) counted, (r) read in a log, a file or a colleague's report, (g) guessed. Ranges in square brackets are 95% ranges over tasks (tasks drawn again, 2,000 times or so);
they do not contain the luck of a second training.

## Answer

1. **The practised runs learn the tasks' own pairs less well, and that is enough to explain the part of the loss that can be repeated.** Final right answers on the evaluation tasks' own demonstrations, one view:
   plain 74.0%, all six 74.8%, replaced 69.8%, added 67.5% (m). A plain run at the epoch where it has the added run's fit is worth the same score: 63.2 against the added run's 63.1 (m, estimated from 16 views).
2. **The distance opens at the start, not at the end.** It is there at epoch 50 (11.4% against 6.7%), is full at about epoch 150, and stays the same until 330 (m). The last epochs are not where it is lost.
3. **Practice is not "beside" the tasks for the optimizer.** One update has a fixed length whatever the size of the gradient. While the practice is new, it takes about half of the update: the tasks' questions advance
   0.53 of what they would without it. Once it is learned it takes 1 to 4% (m). This explains the start; it does not fully explain why the distance still grows between epochs 50 and 150.
4. **About a third of the known loss is the luck of the views that were drawn.** Both practised less both plain: official -5.6 points, with 80 newly drawn views -3.8 [-5.7, -1.9] (m).
5. **Practice need not cost fit.** The run with a light practice (8 short questions a batch at weight 0.5) is above its own plain run at epoch 50 (+2.2 [0.8, 3.7]) and not below it at epoch 100 (+1.5 [-0.2, 3.4]) (m). It stopped at epoch 110,
   so its score is unknown, and it differs from the added run in more than the weight.

The other reasons (codes, tasks read as an operation, size, one program for all pairs) are refuted or have little support; see the table.

A concrete example (m; picked by me because it shows both effects, so it proves nothing). Task 4364c1c4, one of 10 tasks that both plain runs win and both practised runs lose. Its demonstrations are answered right in 75% (plain) and 67% (all six)
of the tries, against 67% (replaced) and 42% (added): less fit. Of its 80 stored views 6 (plain) and 19 (all six) are right, 0 and 0 in the practised runs. But with 80 new views the plain run has 0 right as well: that win was also luck.

## What was measured

* Runs: plain `neo_on_arc_rearc_s42` 67.50, all six `neo_on_arc_rearc_all6_s42` 67.50, replaced `neo_on_arc_rearc_spliced_off_s42` 62.12, added `neo_on_arc_rearc_spliced_off_added_practice_s42` 61.62, free vector `neo_once_rearc` 73.25 (r).
  Second seeds (43) of plain, all six and replaced at epochs 50 and 100 (all six: 50 only), and the light practice `neo_on_arc_rearc_bank_all6_s42` at 50 and 100.
* LOO: each of the 1,363 demonstrations of the 400 evaluation tasks (c) is asked from the others, 4 views, forced check (right = every token is the most likely one). No test output is opened.
  **Warning: these pairs were training questions, once an epoch. LOO is therefore fit on the evaluation tasks, not a held-out test.** It is still the right thing to compare here, because the network learns the evaluation tasks only through these pairs.
* ONE: one demonstration's program answers another demonstration of the task. FEW: the same for the 507 other tasks with few pairs. NEW: new grids of the 400 training tasks.
  UNSEEN: 2,721 BARC tasks (c) that none of the runs trained on, the only clean test of a rule never seen.
* TEST: 16 views of the 419 evaluation questions, and 80 new views at the end. For describing only; nothing was chosen with it.
* My predictions stand in PREDICTIONS.md (19:46 KST, before my measurements). The prediction for "less fit" was not blind: I had already seen the training logs.

Right answers in %, every task the same weight (m):

| run | epoch 50 | 100 | 150 | 200 | 250 | 300 | 330 | score |
|---|---|---|---|---|---|---|---|---|
| LOO plain | 11.4 | 22.2 | 28.5 | 34.0 | 36.3 | 54.2 | 74.0 | 67.50 |
| LOO all six | 11.1 | 22.8 | 30.6 | 35.8 | 38.5 | 58.2 | 74.8 | 67.50 |
| LOO replaced | 8.4 | 18.6 | 24.4 | 31.2 | 33.8 | 51.8 | 69.8 | 62.12 |
| LOO added | 6.7 | 15.7 | 22.3 | 26.6 | 30.4 | 49.0 | 67.5 | 61.62 |
| LOO free vector | 14.9 | 27.1 | not run | 46.6 | not run | 67.2 | 83.6 | 73.25 |
| score estimated from 16 views: plain | 24.7 | 35.1 | 40.7 | 44.0 | 45.5 | 57.5 | 66.0 | |
| the same, all six | 24.4 | 35.5 | 43.5 | 47.3 | 49.3 | 59.0 | 66.2 | |
| the same, replaced | 22.1 | 31.7 | 34.6 | 41.1 | 43.7 | 54.1 | 63.0 | |
| the same, added | 19.4 | 29.9 | 34.6 | 39.8 | 41.4 | 55.7 | 63.1 | |

Added less plain at the end: LOO -6.5 [-8.1, -4.9], ONE -6.4 [-8.8, -4.0], FEW -7.0 [-9.1, -5.0], NEW +0.6 [-1.6, 3.0], UNSEEN +1.7 [0.4, 2.9].
Replaced less plain: -4.2 [-5.7, -2.8], -4.1 [-6.5, -1.8], -3.6 [-5.5, -1.7], -4.9 [-7.2, -2.4], +0.4 [-0.8, 1.5].
So the added run loses only on tasks that have few pairs and are asked once an epoch. Training tasks with 1,000 pairs catch up by epoch 150, and rules never seen are read no worse, even a little better.

## The reasons one by one

| reason | verdict | what decided it |
|---|---|---|
| (a) luck of a seed | **refuted for the fit; a part of the score loss is luck of the views** | LOO between two seeds of one kind: 0.1 to 0.6 points at epoch 50, 0.8 and 1.1 at epoch 100. Practised less plain, every pairing of seeds: replaced -2.3 to -3.0 and -2.5 to -4.4, added -4.1 to -4.7 and -5.4 to -6.5. Score: official -5.6, new views -3.8 |
| (b) less fit | **supported** | equal fit, equal score (below) |
| (g) mine: practice shares an update of fixed length | **supported for the first epochs, not enough for epochs 50 to 150** | step measured with and without practice (below) |
| (f) the last epochs | **refuted** | the distance is full at epoch 150. From 250 to 330 LOO gains 37.6 plain, 36.3 all six, 35.9 replaced, 37.1 added |
| (c) codes | **not supported as the common cause** | the replaced run uses as many codes as plain (295 and 293) and loses as much; ONE falls no more than LOO; UNSEEN does not fall |
| (d) read as an operation | **refuted for added, open and weak for replaced** | 380 of 400 tasks use no operation's code in the added run and lose -5.9 [-9.3, -2.6] all the same |
| (e) short questions shift size | **refuted as stated** | size marks are 2.9% (added), 3.3% (replaced), 3.2% (plain) of the wrong places in LOO |
| (h) mine: one program for all pairs helps practised runs more | **refuted** | it costs all runs the same: -2.6 plain, -2.4 all six, -2.6 replaced, -3.0 added |
| (i) mine: right views stand in fewer questions | **true as a description, not a cause** | questions with 8 to 31 right of 80: plain 101, all six 78, replaced 76, added 78 (c), so it does not separate the all-six run |

### (b) How much follows from the fit alone (m)

Plain at the point where its LOO equals the practised run's (straight lines between checkpoints), estimated score:

| practised run | its own | plain, same epoch | plain, same fit | all six, same fit |
|---|---|---|---|---|
| added, 330 | 63.1 | 66.0 | 63.2 | 63.0 |
| added, 300 | 55.7 | 57.5 | 54.0 | 54.5 |
| added, 200 | 39.8 | 44.0 | 39.0 | 39.4 |
| replaced, 330 | 63.0 | 66.0 | 64.2 | 64.0 |
| replaced, 300 | 54.1 | 57.5 | 55.9 | 55.9 |
| replaced, 200 | 41.1 | 44.0 | 42.3 | 43.9 |

For the added run the whole estimated loss of 2.9 points goes with the fit; for the replaced run about 1.8 of 3.0, with 1 to 2 points left over. That rest is within what I cannot tell from chance.
In time: the added run stands at epochs 100 to 250 where plain stood at 0.67 to 0.70 of the epoch; at 330 it stands where plain stood at about 320, because fit rises steeply at the end.

Two limits. The estimate goes through a table (right views of 16 against the official result), not through a real vote. And task by task the link is weak: the change in a task's LOO says almost nothing about whether that task is won or lost
(correlation 0.03 to 0.10). With each run's own LOO beside it the official loss only shrinks from -5.6 to -5.0, the 16-view loss from -2.1 to -0.5. Fit explains the average, not which tasks fall.
The lost points sit in tasks that other runs answer right in 2 to 40% of the views: 4.75 of the added run's 5.9 points, 3.4 of the replaced run's 5.4.

### (g) What one update does (m)

The added run's own batches (1,280 sequences: half make the update, half test it), its own update rule for the matrices, with and without the practice loss. "Progress" = how much the ordinary loss of the other half falls, without practice = 1.

| weights | gradient of tasks / of practice | length of the step without / with | evaluation tasks | RE-ARC | others | all |
|---|---|---|---|---|---|---|
| plain 50 (practice is new) | 0.078 / 0.352 | 0.644 / 0.652 | 0.54 | 0.62 | 0.42 | 0.53 |
| plain 200 (practice is new) | 0.044 / 0.677 | 0.639 / 0.655 | 0.39 | 0.31 | 0.26 | 0.31 |
| added 50 (practice is learned) | 0.087 / 0.041 | 0.653 / 0.652 | 0.97 | 0.97 | 0.94 | 0.96 |
| added 200 | 0.104 / 0.028 | 0.648 / 0.644 | 0.99 | 0.96 | 1.02 | 0.99 |

With new practice at an eighth of its weight the progress is 0.95 (plain 50) and 0.75 (plain 200), at a quarter 0.85 and 0.58. So weight matters, and starting practice late is dearer per update, not free.
I had guessed 10 to 40% less progress throughout: too little for the start, too much later.

What stays unexplained: between epochs 50 and 150 the added run still gains less (LOO 15.6 against 17.2 and 19.5; FEW 12.8 against 16.8 and 19.6), though practice takes only some 4% of an update there. Either this first-order measure misses a cost
(it leaves out momentum, dropout and curvature), or weights that hold the practice are missing for rarely shown tasks. I could not separate the two. Against the second: the light practice trains 27 kinds of operation (c, in its log) and shows no loss of fit up to epoch 100.

### (c) Codes (m)

Evenly used codes on evaluation tasks: plain 293, all six 411, replaced 295, added 238. Two demonstrations of one evaluation task have the same code in 71.0% (plain), 61.8% (all six, which scores the same as plain), 66.2% (replaced), 68.5% (added) of the places.
Added less plain -2.5 [-5.2, 0.3], replaced less plain -4.8 [-7.7, -2.0]. The all-six run agrees least and loses nothing, so agreement does not decide the score.

### (d) Tasks read as an operation (m)

Turned right answer likelier than the right one, on demonstrations: plain 4.70%, all six 4.40%, replaced 5.72%, added 5.06%; two colours exchanged: 5.21, 5.06, 4.18, 5.14%. No difference in their mean probability is clear of zero.
In the replaced run the 91 tasks whose programs hold an operation's code lose -13.7 against -2.9 for the rest (difference -10.8 [-19.8, -2.2]). But the same 91 tasks also lose more in the added run (-4.5 more) and in all six (-5.0 more), and against all six
the difference is -5.8 [-15.4, 3.0]. These tasks look easier to lose in general. Open, weak.

### (e) Size (m)

On small inputs (up to 100 cells) both practised runs lose more LOO (added -10.4 against -4.3 on larger ones, replaced -6.7 against -3.0). The replaced run has no short practice, so the short questions are not the reason. I have no explanation.

## The leave-one-out number as a cheap stand-in for the score (m)

* **Over the five finished runs it follows the score well:** correlation 0.98 at the end, and already 0.99 at epoch 50 and 0.98 at epoch 100. One point of final LOO is worth about 0.75 points of score. A run's score foretold from the other four misses by 1.2 points on average, 2.5 at worst.
  It orders practised below not practised at every epoch. It cannot order plain and all six (same score, 74.0 and 74.8). Five points in all, so take the correlation as a sign, not a law.
* **Within a run, over tasks, only roughly:** rank correlation 0.52 to 0.61 with the share of right views, 0.40 to 0.50 with won or lost.
* **It is blind to better reading at equal fit.** The free vector at epoch 300 has the added run's final LOO (67.2 and 67.5) but an estimated score of 67.3 against 63.1. Use it to see lost fit within one design, not to compare designs.
* UNSEEN does not follow the score (0.77 over five runs, 0.00 over the four with codes). NEW follows it less well (0.86, 0.59).
* **When the distance opens:** by epoch 50. Added less the mean of the two plain runs, LOO gained in epochs 0-50: -4.5 [-5.7, -3.4]; 50-150: -2.8 [-4.5, -1.0]; 150-250: +0.3 [-1.7, 2.3]; 250-330: +0.1 [-1.9, 2.2]. Replaced: -2.8, -2.3, +1.6, -1.1.
  The logs show it at epoch 25: exact training answers 5.33% plain, 4.99% all six, 2.90% replaced, 4.17% added (r).

## What this suggests (g), not tested

* A trial needs only 50 epochs: seeds differ by about 0.6 points of LOO there, the practised runs by 2.3 to 4.7.
* First candidate: carry the light practice on from where it stopped (epoch 110) to the end; it is the only practised run without a loss of fit. Second: the added run with its short practice at weight 0.5 in place of 4.
* Not promising: switching practice off for the last epochs. Practised runs gain as much there as plain ones, and practice takes 1% of an update by then.
* A practised run needs its loss in fit back, for instance by a longer constant phase. How much longer I cannot say.

## Failures and what I did not check

* Every finished practised run has one seed. Second seeds exist only up to epoch 100 to 130. The final loss of 3 to 6 points is therefore not tested against a second training.
* No training was made to prove the cause. "Less fit costs the score" rests on comparing epochs of plain runs, which differ from practised runs in more than fit (learning rate at that epoch, for instance).
* The light practice differs from the added one in weight, number, kinds of operation, grids and base run. That its weight is what saves the fit is a guess.
* The update measurement covers the matrices only. My imitation of Adam for the other weights is not valid (columns "all weights" in out/update-*.json: do not use). Momentum was left out, dropout was off, one draw of 1,280 sequences, no range computed.
* Plain has no checkpoint before 50, so equal-fit comparisons for practised runs at epoch 50 mean nothing and are left out. The free vector was not measured at 150 and 250.
* First attempts that failed and were repeated: update.py ran out of its own memory cap once, measure.py stopped once on the free vector, more.py once on plain. One command of mine hung for four minutes and was stopped by its task id. "status 0" in logs/lines*.log is not proof of success; I checked the results instead.
* (e) was judged by the kind of wrong places and by input size, not by counting answers of a wrong size in the real votes.
* The 80 new views replace the vote by a table (right views of 80 against won). That table cannot see how wrong answers gather.

## Files here

PREDICTIONS.md; lists.py (questions), measure.py, more.py, update.py, views80.py (GPU); a1.py right answers by epoch, a2.py and a14.py LOO against scores, a3.py by hardness, a4.py estimated score, a5.py codes, a6.py size, a7.py equal fit, a8.py and a9.py turned answers,
one program and operation codes, a10.py seeds, a11.py task by task, a12.py new views, a13.py gains between checkpoints, ex.py the example; out/ results, logs/ logs. GPUs 0 and 1 only, under 8 GiB each. Nothing in the repository or on /data was changed.
