# Attack on the three reports about practice in the best setting

25 December 2026, 22:32 to 23:32 KST. Reports: `../marks/MARKS.md`, `../lost/LOST.md`, `../cause/CAUSE.md`.
**Measured** = a network was run by me tonight. **Counted** = from stored files with my own code. **Read** = taken from a file or log. Ranges are 95%, tasks drawn again; none of them contains the luck of a second training.
"Fit" below always means: a demonstration of an evaluation task is asked from the task's other demonstrations. These pairs were training questions.
"Plain" = `neo_on_arc_rearc_s42`. "All six" = `neo_on_arc_rearc_all6_s42`. "Replaced" and "added" = the two practised runs of the best setting.

## Verdict

1. **The marks of section 19 stand.** They were applied as written, and I got the same numbers from the single answers. The run fails the score mark and passes the marks on shared operations.
2. **The loss is there, about 5 points in these runs.** It is not "one third luck of the views".
3. **The cause is not found.** "Practice lowers the fit, and the lower fit costs the score" is not shown. In the base setting practice lowers the same fit by 4 to 6 points, and the score does not clearly fall in any of six comparisons. Without a codebook it rises by almost 5.
4. **Do not judge trials by the fit at epoch 50.**
5. **One statement is false and could do harm:** the light-practice training did not stop at epoch 110. It is running.

## Findings, worst first

### 1. "It stopped at epoch 110" is false (CAUSE)

- **Fault.** `neo_on_arc_rearc_bank_all6_s42` was at epoch 119 at 22:34 KST and at epoch 153 at 23:29 (read in its log; process 764690). Epoch 110 is only the date of its last rolling checkpoint.
- **Why it matters.** The report's first proposal is to "carry it on from where it stopped". That would start a second copy beside the first.
- **Repair.** Strike the sentence and the proposal. Wait for the run. At 97 seconds an epoch the remaining 177 epochs take about 4.8 hours (counted; slower if other jobs share the card).

### 2. The fit number does not follow the score outside the five runs it was tried on (CAUSE)

- **Fault.** The correlation of 0.98 comes from five runs in one setting. They form three groups: free vector, two not practised, two practised. I measured the same 5,452 questions on 15 finished base runs. My tool gives 73.97 for plain, as in the report.

| practised less not practised, base setting | score | fit, epoch 50 | fit, epoch 100 | fit, epoch 330 |
|---|---|---|---|---|
| NEO, replaced (2 and 2 seeds) | **+2.6** [-0.1, 5.3] | -2.7 | -4.7 | **-3.8** [-4.9, -2.8] |
| NEO, practice first (2 and 2) | -0.2 [-2.7, 2.2] | -7.5 | -16.4 | **-6.0** [-7.3, -4.8] |
| all six, replaced (1 and 2) | -1.2 [-4.2, 1.9] | -1.8 | -3.7 | **-4.2** [-5.3, -3.1] |
| all six, 22 kinds (2 and 2) | +0.8 [-1.7, 3.4] | -0.8 | -3.4 | **-4.4** [-5.5, -3.4] |
| six vectors, replaced (1 and 2) | **+4.6** [1.7, 7.7] | -3.4 | -5.7 | **-4.6** [-5.7, -3.5] |
| six vectors, 22 kinds (1 and 2) | **+4.8** [1.6, 8.0] | -0.4 | -0.7 | **-3.8** [-5.0, -2.7] |

(fit measured, scores counted from the runs' own answers. The last row is not a clean pair: the practised run reads all six vectors in every iteration, the other two read one.)

- Over the 15 base runs the correlation of the final fit with the score is 0.52; over the 11 with a codebook, 0.32.
- **Example.** Six vectors with 22 kinds of practice: fit 89.9%, score 61.4. Without practice: fit 93.6 and 93.8%, scores 58.0 and 55.1.
- **Why it matters.** The best setting loses 4 to 7 points of fit and 5 to 6 of score. The base setting loses 4 to 6 points of fit and no clear score. So the fall in fit alone does not decide the score. "Practice shares an update of fixed length" also holds in the base setting (same optimizer and learning rates, read in the run files) and costs no clear score there.
- **What it leaves open.** Fit is higher in the base setting (88% against 74%), so the same fall may weigh less there. Fit can still be part of the cause in the best setting.
- **Repair.** Say "goes with the loss in the best setting". Drop "accounts for most of it".

### 3. "A trial needs only 50 epochs" and "light practice shows no loss of fit" (CAUSE)

- **Fault.** The table has two counterexamples. With 22 kinds of practice the fit is level at epoch 50 (-0.8 [-1.9, 0.2] with codes, -0.4 [-1.7, 1.0] with vectors) and clearly lower at the end (-4.4 and -3.8).
- **Why it matters.** The light practice is the same sort of practice, read at epochs 50 and 100, with one seed. Its good early numbers do not foretell its last ones.
- **Repair.** Keep the numbers and drop the forecast. Judge the run at epoch 330 by the marks of section 23.

### 4. "Lower fit accounts for most of the loss" does not hold inside its own data (CAUSE)

- **By task (counted).** Of the added run's 5.88 lost points against plain, 2.88 (49%) sit in the 235 tasks whose fit did not fall. Against all six it is 1.00 of 5.88. For the replaced run it is 2.38 and 2.88 of 5.38. The report's own regression takes the loss only from -5.6 to -5.0; it says so in the text, not in the answer.
- **Equal fit, equal score has a wide range (counted).** Added less plain at equal fit is -0.1 [-2.2, 2.0]. Replaced less plain is -1.2 [-3.7, 0.9]. A rest of 2 points cannot be excluded.
- **It explains an estimate, not the score.** 2.9 points of a table estimate are explained. The official loss is 5.9.
- **Another fit gives another answer (counted).** At equal fit on new grids of the training tasks, the added run is still 2.9 points below plain [-5.2, -0.7]. The report shows only the fit that explains the loss.
- **The written prediction failed in part.** `PREDICTIONS.md` says practised runs are lower at every epoch on new grids too, and that all runs lie on one curve. The added run is level on new grids at the end. The free vector lies off the curve (67.3 against 63.1 at the same fit). The verdict "supported" does not mention this.
- **Repair.** Verdict "fits the best setting, not shown to be the cause". Name the failed parts.

### 5. "About a third is luck of the views" is wrong (CAUSE)

- **Fault.** The new views were not voted on. A table from right views to won questions stood in for the vote. The same table on the **old** 80 views gives the same smaller loss:

| two practised less two plain (counted) | points |
|---|---|
| official votes, stored views | -5.6 [-8.1, -3.3] |
| table, the same stored views | -3.9 [-5.6, -2.3] |
| table, 80 new views | -3.8 [-5.7, -1.9] |
| new less stored, both by the table | **0.1 [-1.0, 1.3]** |

- The report's script `a12.py` prints the middle row; the report leaves it out.
- **Check with real votes (counted).** I drew part of each question's 80 answers without putting any back, and voted. The loss is -4.5 with 40 views, -4.9 with 60, -5.1 with 70 and -5.3 with all 80. So the expected loss lies close to the official one. One draw of 80 views moves it up or down by about 0.7 (standard deviation, from the spreads in LOST's `part5.txt`), not by a third in one direction.
- LOST's redraw to -4.2 has a similar flaw: drawing with replacement lowers every run by 1 to 3 points.
- **Repair.** "In these runs the loss is about 5 points; other views would move it by a point or so." What a second training would do stays unknown.

### 6. "The loss on evaluation tasks is 5.0 points larger than on training tasks" depends on how one counts (MARKS)

- **Fault.** The interval [1.0, 9.0] is right for votes. The same questions counted by right views, or by the table, do not show it. `score.txt` holds the numbers; the report gives the right views but does not draw the consequence.

| added less plain (counted) | evaluation | training, new grids | difference |
|---|---|---|---|
| two answers | -5.9 | -0.9 | -5.0 [-9.0, -1.0] (read) |
| table from right views | -3.5 | -1.5 [-3.1, 0.1] | -2.0 [-4.7, 0.7] |
| right views | -1.0 | -0.5 | -0.5 [-2.6, 1.7] |

- **Repair.** "On new grids of the training tasks no loss is shown; up to 3 points are possible." Not: "practice hurts only the evaluation tasks".

### 7. The update measurement shows a state the added run was never in (CAUSE)

- **Fault.** The factors 0.53 and 0.31 come from *plain* weights at epochs 50 and 200 that suddenly meet practice. The added run practises from epoch 0. In its own weights the factor is 0.96 at epoch 50 and 0.99 at 200 (read). Nothing was measured before epoch 50, where most of the gap opens, nor between 100 and 150, after new practice begins.
- **Repair.** "Once learned, practice takes little of an update. What it takes in the first 50 epochs was not measured." The verdict "supported for the first epochs" is a guess.

### 8. "Practice breaks no fixed list of tasks" is only "none was found" (LOST)

- **Fault.** The ranges for shared score changes reach +0.18 and +0.28 (counted). They include values that the base setting shows (0.15 to 0.39).
- In **fit** the two practised runs do fall on the same tasks: changes that share no run correlate at +0.19 [0.07, 0.31] and +0.20 [0.09, 0.32]. With hardness held fixed they are +0.14 and +0.17 (counted).
- **Repair.** "In the scores we found no shared list; in the fit there is a weak one."

### 9. One seed

- All three reports say so, but their first sentences do not always carry it. The p value of 0.008 treats plain and all six as independent draws, both with seed 42. It also pools two different kinds of practice as if they were two seeds of one.
- I get the same noise: 1.7 points a run, so 3.3 standard deviations two against two, and 2.4 for added against plain alone (counted).
- At epoch 100 the second plain seed reads 1.6 points lower than the first in the 16-view estimate (read). So part of the loss may be a lucky seed 42.
- **Repair.** No size without "one seed". Redo the comparison when `neo_on_arc_rearc_s43` ends; it was at epoch 170 at 23:11.

### 10. Smaller faults

- **"Rules never seen are read a little better" (CAUSE).** True against plain (+1.7 [0.4, 2.9]), not against all six (-0.5 [-1.8, 0.9]). Say "no worse for the added run". The replaced run is lower than all six (-1.8 [-3.0, -0.5]) (counted).
- **"None of the 6,400 new grids is in the training file" (MARKS).** True as they stand. After undoing turns and colour names, which training varies, 216 are there, 27 of them among the 800 used for the 80 views (counted). That is 3.4% and the same for all runs.
- **Small inputs (LOST, CAUSE).** Found after looking. It shows in views and in fit, but on the same runs and tasks. These tasks also have more room to fall (62% against 87% fit in plain), and at epochs 50 and 100 the pattern is not there. A lead for the seed-43 runs, not a finding.
- **Mark 4 (MARKS).** The verdict "neither" is right. The lists of 24 and 19 tasks share only 5 tasks; the difference is -5 tasks [-16, 6] (counted). The number says little about single tasks.

## Tried and not broken

- **Marks 1 to 3 as in section 19.** Same lines, same comparison values. Recounted: exchanges 63.6 [54.3, 72.1], four turns 57.7 [50.8, 64.2], wrong codes 0.1 and 0.3. With every task weighing the same: 57.6 and 49.8. Both still pass.
- **"Never met" holds.** In the run's own code the short practice also leaves out an operation on the grids of tasks that keep it back (read).
- **The failed score mark does not hang on the views.** With my vote on parts of the 80 views the added run stays between 58 and 60; the fail line is 64.5.
- **Pairing.** The differences between runs are paired by task everywhere I looked. The one unpaired comparison (finding 6) compares two different groups of tasks and says so.
- **Evaluation answers** were used to describe only.

## What may be told to the user

As they are:

1. "The run with added practice scored 61.62, against 67.50 without practice. It fails the mark set before the training. One seed."
2. "It passes the marks on shared operations: exchanges 63.6% and the four turns 57.7% in tasks that never met them, and at most 0.3% with another operation's codes."
3. "Tasks written in two shared parts: 19, between pass (24) and fail (7). Counted by what the parts do it is 37, against 41 without practice and 40 with replaced practice."
4. "Keeping all task questions did not prevent the loss in this run."
5. "On new grids of the training tasks the added run shows no clear loss: -0.9 points [-3.0, 1.4]."
6. "The practised operations show up in wrong answers of only a few tasks."
7. "The kinds not practised did not change: 32.7% without practice, 32.3% with it."

Only in these words:

- "In these runs the loss is about 5 points. A second seed is needed before its size means anything."
- "The practised runs learn the evaluation tasks' demonstrations less well (67.5 and 69.8% against 74.0%). The same happens in the base setting without a clear loss of score, so this does not explain the loss by itself. We do not know the cause."
- "The light practice is still training. Its fit was not lower at epochs 50 and 100. That says nothing sure about the end."

Not at all:

- "A third of the loss is luck of the views."
- "Lower fit accounts for most of the loss."
- "The light practice stopped at epoch 110; carry it on."
- "Fifty epochs are enough to judge a trial."
- "Practice hurts only the evaluation tasks."
- "Operations take up room in the codebook."

## What would decide it

1. Wait for `neo_on_arc_rearc_s43` and count plain against practised again.
2. Write down before the end of the light practice what its final fit foretells, then compare with its score. It is the first run that can test the fit explanation in the best setting.

## Failures, and what I did not check

- My first command hung on a stray `cat`; I stopped it by its task id. Three scripts failed at the first start and were repaired: views without a grid, the wrong file for a task's own pairs, and a table asked for before all runs were there.
- My jobs ran on GPU 0 from 22:39 to 23:29, one at a time, at most 2.8 GiB. They slowed `neo_on_arc_rearc_all6_s43` from about 87 to 130 seconds an epoch for some 22 epochs (read in its log).
- `neo_on_arc_base_vectors_s42` did not write down its switches. I used those of its seed 43.
- My vote leaves out the filter by rules read off the demonstrations. It gives 65.7, 66.6, 61.4 and 60.4 for the four runs, not the official 67.5, 67.5, 62.1 and 61.6.
- I did not vote on really new views. The expected loss of about 5 points rests on parts of the stored 80.
- Read, not measured again: the 80 views on new grids, mark 4 beyond its lists, the update measurement, the code counts, the fixed-program table (point 7 above), the leaks in LOST.
- The base runs without a codebook and with practice have one seed each.
- Evaluation answers were used here to describe only. Nothing in the repository or on /data was changed.

Files here: `own1.py` (scores, views, training tasks), `own2.py` (fit against score), `own3.py` (marks, head room), `halves.py` (votes on parts of the views), `loo.py` and `base.py` (base setting), `novel.py` (new grids), `logs_fit.py` (logs); results in `out/`, logs in `logs/`.
