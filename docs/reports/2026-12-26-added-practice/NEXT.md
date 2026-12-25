# What to train next: operations that tasks share, without losing score

First version written 26 December 2026, 00:16 KST, before the epoch-200 look and before any score of the running run. Completed at 00:56 with that look and with the second seeds; what was added then is marked **(00:56)**. The predictions in 2.3 were not changed.
**[m]** measured by me tonight, **[c]** counted by me, **[r]** read in a report, a log or a file of somebody else, **[w]** worked out from such numbers, **[g]** guess. Square brackets: 95% intervals over tasks, and nothing about the luck of a training seed.

Words used here:

- **Running run**: `neo_on_arc_rearc_bank_all6_s42`, best setting, with 8 short practice questions about one operation beside every 16 ordinary sequences, at weight 0.5.
- **Its base**: `neo_on_arc_rearc_all6_s42`, the same without practice, score 67.50 [r].
- **Leave-one-out**: a demonstration of an evaluation task is asked from that task's other demonstrations. The model was trained on these pairs, so this measures how well it has fitted the evaluation tasks. No test answer is used.
- **Never-trained tasks**: 2,721 tasks from BARC, a public collection whose tasks were made by programs that language models wrote. No run here was trained on them.

## 1. Short answer

1. **Leave the running run alone.** It loses no fit so far, so there is nothing to win back by taking the practice away at the end, and that would put the operations it has learned at risk.
2. **I expect its score to be about where its base is: 65 to 71, middle 68 [g].**
3. **Practice does not make the programs of ordinary tasks share codes.** Two demonstrations of one never-trained task have 2.3 to 3.4 of 6 codes in common. Two different tasks with the same concept have only about 0.1 more in common than any two tasks. None of 18 trainings moved this [m].
4. **Order for the next long runs:** second seed of the running run if it holds its score; then more different tasks beside the same questions; then the colour place, which is already waiting for GPU 0.
5. **(00:56)** Two trainings that differ only in the seed can lie 3.3 points apart in the fit. So a small distance in this measure means nothing, and one earlier conclusion is in doubt (2.6).
6. No finding shows a training with a codebook in which sharing itself raises the score. Of the three, the second has outside evidence for a higher score, and the third a small hope.

## 2. The running run

### 2.1 What was measured tonight

Right answers in %, every task the same weight [m; epochs 50 and 100 from the files of `cause`]:

| epoch | set | running run | less its base, seed 42 | less its base, seed 43 | less the run with replaced sequences |
|---|---|---|---|---|---|
| 50 | leave-one-out | 13.2 | +2.2 [0.8, 3.7] | +2.8 [1.6, 4.1] | +4.9 [3.4, 6.4] |
| 100 | leave-one-out | 24.3 | +1.5 [-0.2, 3.4] | +1.1 [-0.7, 2.9] | +5.7 [3.9, 7.6] |
| 150 | leave-one-out | 31.8 | +1.3 [-0.6, 3.2] | +2.1 [0.1, 4.1] | +7.4 [5.6, 9.4] |
| 200 (00:56) | leave-one-out | 36.6 | +0.8 [-1.2, 2.8] | not reached yet | +5.4 [3.6, 7.3] |
| 200 (00:56) | never-trained tasks | 17.3 | +2.6 [1.4, 3.9] | not reached yet | +7.5 [6.1, 8.8] |
| 150 | new grids of tasks with many pairs | 45.8 | +4.2 [1.2, 7.1] | +3.2 [0.2, 6.1] | +10.8 [7.9, 13.7] |
| 150 | never-trained tasks | 15.8 | +2.1 [0.9, 3.4] | +2.6 [1.4, 3.9] | +4.6 [3.3, 5.8] |
| 150 | tasks with few pairs | 29.3 | -1.4 [-3.7, 0.9] | +0.3 [-2.2, 2.8] | +6.5 [4.2, 8.9] |

The two practised runs that lost score (62.12 and 61.62) already had their full distance to the plain run at epoch 150 [r]. This run is level with its base or above it at every look.

### 2.2 Which kind of practice costs fit

An earlier comparison said that practising 22 kinds costs 4.4 points of leave-one-out in the base setting. That run differs from its comparison in two things: the short questions, **and** ordinary sequences that were replaced by changed ones. Taken apart, seed 42 [m, paired by task]:

| base setting, less | epoch 50 | 100 | 150 | 200 | 250 | 330 |
|---|---|---|---|---|---|---|
| short questions beside, everything else equal | +1.3 | +1.1 | +0.8 | +0.6 | +0.9 | -0.1 [-1.2, 1.0] |
| replaced sequences, no short questions | -1.7 | -4.7 | -4.5 | -5.9 | -6.8 | -5.1 [-6.4, -3.9] |

So the replaced sequences cost the fit, and the short questions cost nothing that can be seen. Seeds alone differ by up to 3.3 points here (2.6), so a cost of 2 points could be hidden; the 5 to 7 points of the replaced sequences are more than a seed. The running run has short questions only. One seed for this split. In the base setting lower fit did not mean a lower score, so this says what happens to the fit, not to the score.

### 2.3 Predictions, written before the score

| quantity | prediction | from |
|---|---|---|
| leave-one-out at epoch 200, 250 | within 2 points of its base's 35.8 and 38.5, or above. **(00:56) At 200: 36.6, as predicted [m]** | 2.1 and 2.2 |
| leave-one-out at the end | 74 to 77 (base 74.8) | the same |
| score | middle 68, 65 to 71 [g] | 67.5 + 0.75 x (leave-one-out - 74.4) [r, five runs only], plus the luck of one seed, 1.7 points [r] |
| exchange of two colours (mark 1: 95 passes, under 90 fails) | near the limit [g] | 42.5 at epoch 100 [r]; of the practice questions 63% right at epoch 150 and 72% at 180 [c] |
| quarter turns and diagonal flips (mark 3: 80 passes, under 50 fails) | **does not pass** [g] | of the practice questions 11 and 9% right at epoch 150, 13 and 13% at 180, while most other kinds are at 60 to 90% [c]; the base run ended at 48.3 [r] |
| the 22 kinds (mark 4: 75 passes) | passes [g] | 65.9 at epoch 100 [r] |
| ten named tasks (mark 8: 8 passes, 5 fails) | 5 to 8, open [g] | base run 5 [r] |
| shared codes of ordinary tasks, section 3 | unchanged, 3 to 5% | every run so far |

How to read the score:

The limits below are meant against a base of 67.5. Once the base's second seed is scored, use the mean of its two seeds: 1.5 or less under it, or 4 or more under it.

- **66 or more**: agrees with "only replaced or heavy practice costs score". The second seed follows.
- **63.5 or less with leave-one-out at 74 or more**: practice costs score by a way that fit does not show. That would be the third practised run in the best setting that lost. Then stop practising there.
- **Between**: not decided by one seed.
- **(00:56)** The plain run with seed 43 also ends this morning. Its fit at epoch 200 is 3.3 points under seed 42. If fit governs the score, it will score about 65 to 67 [w, g] and not 67.5. If it scores 64 or less, much of what was called the cost of practice was the luck of seed 42. **Read this score before anything is built on "practice costs 5 points".**

### 2.4 A cheap change, now or afterwards?

**No.** Three were considered.

| change | why not |
|---|---|
| last 30 to 80 epochs without practice, from epoch 250 or 300 | There is no lost fit to win back (2.1). Practised runs gain as much from epoch 250 to 330 as plain ones, 35.9 to 37.1 against 36.3 to 37.6 points [r]. And it is a risk: in a short training on halves of rules without the old practice, the 22 kinds fell from 82.5 to 3.3% and exchanges from 100 to 0%; one old question in three kept them at 82.9% [r]. That is a warning, not a measurement of this change: the trial had no ordinary ARC questions at all [r]. |
| more weight, for the quarter turns | The comparison with its base would be spoiled in the middle of the run. The practice already gives those two kinds the most questions, 313 and 297 of 3,840 an epoch [c]. |
| stopping early | Nothing speaks for it. |

One thing after it ends costs no training: a ranking of the 80 views' answers by likelihood, instead of votes. For models without NEO it gave +0.25 to +3 points [r]. It was never done for NEO and the evaluation code does not support it there [r]. The right answer is among the candidates in 77.0 to 78.6% of the cases, against a score of 67.5 [r]. Its rule has to be fixed before any evaluation answer is looked at.

### 2.5 Following the run at its checkpoints

One checkpoint takes about 2.4 minutes and 2.7 GiB on GPU 0 [m]. The script waits until 14 GiB are free and gives up after 20 minutes. It leaves the evaluation tests out. Checkpoints that do not exist yet, or are measured already, are skipped.

```
cd /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/added_practice/next
./run.sh neo_on_arc_rearc_bank_all6_s42 follow.py 250,300,330
/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B table.py
```

The same for the second seed of the base, once its checkpoints exist: `./run.sh neo_on_arc_rearc_all6_s43 follow.py 200,250,300,330`.

**Limits of this stand-in.** Use it to see a loss of 4 points or more against **both** seeds of the base, not to rank runs that are close. Within the best setting it follows the score closely: a run's score is foretold from the others to 1.2 points on average and 2.5 at worst. But these are five runs, one of them without a codebook. Over 15 base runs its correlation with the score is only 0.52, and 0.32 among those with a codebook [r]. It is a look, not a rule for stopping.

### 2.6 How far two seeds lie apart (00:56)

Leave-one-out, seed 43 less seed 42, everything else equal [m]:

| | epoch 50 | 100 | 150 | 200 | 250 | 330 |
|---|---|---|---|---|---|---|
| best setting, one code an iteration | -0.6 | -1.1 | -2.1 | **-3.3** [-5.2, -1.4] | | |
| best setting, all six read | -0.6 | +0.5 | -0.8 | | | |
| base setting, all six read | +0.2 | -1.9 | -1.3 | **-3.3** [-5.2, -1.3] | -3.2 | -2.0 |
| base setting, 22 kinds | -0.6 | -1.7 | -1.4 | -2.7 | -0.4 | -0.4 |

`CAUSE.md` ruled out the luck of a seed because it saw 1.1 points at most, up to epoch 100. That does not hold later in the training. Against the second plain seed the distances are now:

| best setting, leave-one-out | epoch 100 | 150 | 200 |
|---|---|---|---|
| replaced sequences, less plain seed 42 | -3.6 | -4.1 | -2.8 |
| replaced sequences, less plain seed 43 | -2.5 | -2.0 [-3.8, -0.1] | **+0.5 [-1.4, 2.4]** |
| added heavy practice, less plain seed 42 | -6.5 | -6.3 | -7.4 |
| added heavy practice, less plain seed 43 | -5.4 | -4.2 | -4.1 [-6.1, -2.2] |

So the heavy added practice still costs fit. For the replaced sequences in the best setting it is open again; in the base setting they do cost fit (2.2).

## 3. New: do codes mean the same on different tasks?

The marks so far look at practised operations. I wanted a number for ordinary tasks that no training could have learned by heart. The programs behind the never-trained tasks name their concepts in a comment, for example "rotation, color matching". No model ever sees these words.

> **Example, the best case I found.** Ten never-trained tasks name "boolean logical operations". In most of them two patterns lie side by side, and a cell is painted where both are filled (AND), where at least one is (OR), or where only one is (XOR). In the best run without practice (`all6`):
>
> - task 5008, AND, green patterns, painted pink: codes 226, **511**, 367, 17, **37**, 178
> - task 8843, AND, red patterns, painted blue: codes 226, **511**, 380, 428, **37**, 308
> - task 9717, OR, yellow patterns, painted green: codes 226, **502**, 378, 17, **37**, 178
>
> Code 511 is in three of the four AND tasks and in 17 of all 2,721 programs. Code 502 is in both OR tasks and in 30 of 2,721. Code 37 is in seven of the ten tasks and in 13 of 2,721 [m]. Here a code does mean one part of a rule, shared between tasks and free of the colour, and nobody taught it. But this is the exception, and of the three tasks shown only the OR task is answered rightly. These ten tasks have 1.27 of 6 codes in common on average, the most of 115 words. For all words the average is 0.22, and for any two tasks 0.12.

Codes in common of 6, at epoch 330 unless said [m]:

| run | never-trained tasks right | two demonstrations of one task | two tasks, same word | any two tasks | share |
|---|---|---|---|---|---|
| best setting, one code an iteration | 13.8% | 2.98 | 0.198 | 0.091 | 3.7% |
| best setting, all six read (the base) | 15.9% | 2.69 | 0.220 | 0.122 | 3.8% |
| best setting, replaced practice | 14.2% | 2.88 | 0.173 | 0.076 | 3.5% |
| best setting, added heavy practice | 15.4% | 2.95 | 0.173 | 0.062 | 3.8% |
| **running run, epoch 150** | 15.8% | 2.55 | 0.217 | 0.127 | 3.7% |
| **running run, epoch 200 (00:56)** | 17.3% | 2.44 | 0.224 | 0.126 | 4.2% |
| its base, epoch 150 | 13.7% | 2.43 | 0.203 | 0.114 | 3.8% |
| base setting, all six read, seeds 42 and 43 | 10.1, 8.9% | 2.60, 2.55 | 0.215, 0.215 | 0.120, 0.111 | 3.8, 4.3% |
| base setting, 22 kinds practised, seeds 42 and 43 | 15.1, 15.1% | 2.74, 2.67 | 0.229, 0.230 | 0.121, 0.111 | 4.1, 4.7% |
| base setting, codebook of 128 | 6.0% | 3.41 | 0.312 | 0.184 | 4.0% |
| base setting, codebook of 2,048 | 8.3% | 2.27 | 0.078 | 0.033 | 2.0% |

"Share" is (same word - any two) / (one task - any two). It would be 100% if a concept fixed the codes as well as a task does.

- **It is 2.0 to 4.7% in all 49 readings, 18 runs, from epoch 50 to 330.** Practice does not change it, nor does more training, nor the size of the codebook.
- **Practice does help to read new tasks.** Base setting, 22 kinds: 15.1 against 11.1% for the same run without the short questions, +4.0 [2.9, 5.1]; the second seed +6.2 [4.9, 7.4] against the run without any practice [m]. I had guessed that these are tasks close to a practised operation. They are not: tasks whose words name a turn, a flip, filling, enlarging and the like gain 3.9 [2.4, 5.3], all others 4.2 [2.4, 6.0]; second seed 6.5 and 5.8; running run at epoch 150 2.3 and 1.7 [m, split by a list of words fixed before looking].
- **Tasks that are read rightly share more.** Same word and no source task in common: 0.36 and 0.38 codes when both tasks are answered rightly, 0.12 and 0.15 when neither is (the two best runs without practice). In the two practised runs 0.21 against 0.11, with intervals that overlap [m]. This is a connection, not a cause. Easy tasks may be both alike and solvable.

Limits. The words are loose: two "rotation" tasks may differ in everything else, so 100% cannot be reached, and I do not know what can. I did not measure a reference model that shares by construction. The number compares runs; it is no grade.

**What follows.** Practising gives shared codes to the operations that are practised, and to nothing else. This fits what was found before: 380 of 400 training tasks use no practised operation's code in the added run [r].

## 4. The three candidates, ranked

Times are for a card without other jobs. One best-setting epoch without practice takes 93.6 s [w, from 5.98 h for 230 epochs, r]. Beside other jobs trainings took 1.2 to 2.4 times as long [r]. Evaluation adds about 15 minutes [r].

### First: the second seed of the running run

| | |
|---|---|
| trained | exactly the running run with seed 43 |
| start only if | the first seed scores 66 or more and passes marks 2 and 4 |
| why | It is the only practice that cost no fit in two settings (2.1, 2.2). One run cannot show that a score "does not fall": the luck of a seed is 1.7 points. Its base with seed 43 ends in the morning anyway |
| shows failure | score 63.5 or less; or mark 4 under 50; or leave-one-out 4 or more points under both seeds of its base at epochs 150 and 200 |
| cost | 9 to 10 hours alone, 11 to 15 beside others [w, r] |
| told to the model | which 27 kinds of operation are worth practising. No names, no sign that a question is practice, no hint that two questions share an operation [r] |
| cannot do | raise the score. Lists of practised operations reach 11 of 400 evaluation tasks, all solved already [r]. It will not raise the 4% of section 3 either |

```
cd /home/minjun_dev/toy-NEO
SOURCE=mdlARC_neo_bank_beside PROGRAM_READ=all BANK=8 BANK_WEIGHT=0.5 scripts/arc/external/mdlarc_neo_program_run.sh neo_on_arc_rearc_bank_all6_s43 <GPU> rearc codes 512 32 1 330 0 16 4 43
```

I read this order of arguments in the launcher; I did not run it. It wants 57 GiB free on the card. Keep the weight at 0.5. The written plan asks for weight 1 if exchanges stay under 90 [r]. That would be a different training and no second seed.

### Second: more different tasks beside the same questions

| | |
|---|---|
| trained | the running run, plus 2,000 more questions an epoch, each from another BARC task, one pair a task, with 2 to 4 demonstrations. 8,577 tasks take turns: each comes 77 times in 330 epochs, the same pair at most 16 times. The 2,721 tasks of section 3 stay out, so the number there can still be measured [c] |
| if the running run fails | the same without practice. This is then the way without practice |
| why, for the score | For the model without NEO, 2,721 such tasks gave +8.25 points in the base setting, 59.25 to 67.50 [r]. In the best setting they gave nothing, 79.12 both times [r]. But NEO, at 67.5, is 12 points under that. I guess 0 to +4 |
| why, for sharing | A task that comes back 330 times with few pairs can get a name of its own. For a task that comes rarely, with other pairs, a name helps little. And where new tasks are read rightly, codes are shared more (section 3) |
| against it | Across runs, the never-trained tasks answered rightly range from 6.0 to 17.3% while the share stayed at 2.5 to 4.7%. So better reading alone has not brought sharing. I give the sharing part a 30% chance [g]. And 16% more tokens may cost fit as the added heavy practice did (-6.5 at the end [r]) |
| looks | **Epoch 100** (about 3.3 h): never-trained tasks at 20% or more (running run: 14.8), otherwise stop. **Epoch 150** (about 5 h): stop if leave-one-out is 5 or more points under the running run's 31.8, that is more than two seeds have differed. Limits are guesses |
| passes | share of section 3 at 6% or more at the end, with "same word less any" above the running run's interval; score not 4 or more points lower |
| shows failure | share at 4.7% or less: more tasks are learned as more names |
| cost | 26% more questions and 16% more tokens an epoch [c]; 10.5 to 11.5 hours alone [w], up to 15 or more beside others |
| told to the model | the grids only; no concept, no program text, no mark that a task comes from elsewhere. The tasks were written by language models from seeds of ARC **training** tasks [r]. So this is outside data, and its score must be reported apart from the others |

**Is it buildable?** Yes, on the CPU I ran the data loader of the running run with such tasks in the RE-ARC file and a changed sampler [m; RE-ARC cut to 40 pairs a task to save memory]. All 7,727 ordinary questions of each of the 330 epochs stayed the same, and one mixed batch was put together correctly. The change is the class `More` in `dry_run.py`. Not checked: whether the turns and colourings of the ordinary questions stay the same too, the memory on a card, the evaluation, and the launcher, which needs a switch and a name for it. The switch for a second task pool that the code already has cannot be used: it refuses the colouring that our runs use [r].

### Third: a colour beside every code (already waiting for GPU 0)

| | |
|---|---|
| trained | `neo_on_arc_rearc_colour_carried_centred_from100_s42`, as designed in section 22 of the design document. No practice |
| why | Codes that contain the colour cannot be shared by two tasks that do the same in another colour. Of the tasks in two shared parts, 32 of 41 are "kind of act plus new colour" [r]. On new grids 72% of the codebook's loss lies in tasks that name two or more colours [r]. It is the only one of the three that goes at the content of the codes itself |
| shows failure | the marks already fixed there, above all 3b and 10; its designer expects marks 7 and 8, on sharing between tasks, to stay where they are [r] |
| cost | 6.4 hours alone [r] |
| told to the model | that a place may name one of ten colours, and that recolouring a task recolours its program [r] |
| score | 0 to +2 points [r, g] |

I rank it third only because the first two are closer to both wishes at once. It should keep its place in the queue. **Please add the number of section 3 to its marks**: if codes lose their colour, tasks with the same act in other colours should come closer. The place's colours have to be left out of the count. `codes_unseen.py` was not tried on that model.

### Not proposed

- **Replacing ordinary sequences by practice, or practice with a heavy weight** in the best setting: 62.12 and 61.62.
- **More kinds, longer lists, halves of rules**: 16 more training tasks, no evaluation task that is not solved already [r].
- **Another size of codebook, or three codes an iteration**: no gain, and 51.38 for the latter [r]. The share did not move either [m].
- **Giving up the codebook**: 73.25 in the best setting [r]. The best known way to a higher score, but it gives up the user's first wish.

## 5. What I would do tonight and tomorrow

1. Let everything run. Follow the running run at 250.
2. After its score (epoch 330 at about 04:15 KST, then the evaluation [w]) read it by the table in 2.3.
3. 66 or more: start the second seed on the first free card. Meanwhile build and test the second candidate.
4. 63.5 or less: no second seed. Build the second candidate without practice.
5. The queued `neo_on_arc_rearc_bank_all6_known_arc_s42` (7 to 9 h) asks whether practised codes keep their meaning on new tasks. It competes for the same cards. Its own conditions should decide, not the score.

## 6. Failures and what was not checked

- One seed for the running run and for the split in 2.2. The intervals say nothing about seeds, and 2.6 shows that this matters. The best setting has only five finished runs behind the rule from fit to score.
- The number of section 3 is mine and new. It was not fixed before I saw it, and nobody has checked it. The limit of 6% was chosen after seeing that nothing passes 4.7%.
- One check by a second script: the best-setting run without practice (`all6`, seed 42) at epoch 150 gave 13.67 and 13.71% of the never-trained tasks and a share of 3.8% both times.
- I did not test whether never-trained tasks look like ARC's evaluation tasks. BARC tasks are often simpler and noisier [g].
- The effect of BARC tasks on NEO was never measured, neither on the score nor on sharing.
- Whether this run would forget its operations in last epochs without practice was not measured.
- Marks 1 to 11 of the running run after epoch 100 were not measured by me; the practice numbers at 150 and 180 are counts from its training log.
- No evaluation answer was used for any choice here. Scores of finished runs were read.
- I started jobs on GPU 0 only, one at a time, at most 2.8 GiB. Nothing in the repository or on /data was changed.

Files, all in this folder: `follow.py`, `table.py` (2.1), `base_fit.py` (2.2), `seeds.py` (2.6), `codes_unseen.py`, `concepts.py`, `epochs.py`, `both_right_apart.py`, `pair_unseen.py`, `gain_words.py`, `example.py` (3), `count_barc.py`, `dry_run.py` (4), results in `out/` and the `.txt` and `.log` files.
