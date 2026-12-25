# Practice of single operations in the best setting: `neo_on_arc_rearc_bank_all6_s42`

Written 2026-12-25, 11:05 to 11:30 KST. The marks in section 8 were fixed at 11:05, before the run exists and before its control has ended. The run is built and tested. It is NOT started.
After each number stands how it is known: (measured) a model was run, (counted) data or logs were counted, (read) taken from the project's reports or logs, (worked out) calculated from such numbers, (guess).
Square brackets are 95% intervals over tasks.

## 1. What the run is

The control `neo_on_arc_rearc_all6_s42` learns ARC tasks with about 1,000 generated pairs a task. The new run gets the same sequences, token for token, and beside every batch of 16 of them 8 short questions.
A short question shows one operation on one to three grids of other tasks and asks for it on one more grid. Example: two pairs in which the holes of a figure are filled with red, taken from grids of two tasks, then a grid of a third task, and the answer is that grid with its holes filled with red. Nothing says that this is practice, which operation it is, or that two questions share one.

| | control | this run |
|---|---|---|
| ordinary sequences a batch | 16 | the same 16 |
| short questions beside them | 0 | 8, never in place of an ordinary one |
| kinds of operation in them | none | 27: the 22 kinds of the finished base run, quarter turns, half turn, flips, diagonal flips, exchange of two colours |
| loss | ordinary | ordinary + 0.5 x that of the questions |
| tokens | 1 | about 1.13 times as many (counted) |

Code: `mdlARC_neo_bank_beside/` in this folder, made from `mdlARC_neo_bank`. Two switches, `MDLARC_NEO_BANK=8` and `MDLARC_NEO_BANK_WEIGHT=0.5`.

## 2. How many questions, with which weight, and when

**Decision: 8 questions a batch, weight 0.5, from the first epoch to the last.**

Number. 8 a batch are 3,864 an epoch and 1,275,120 in the run (counted). Shared equally that is 47,200 a kind; the finished base run had 30,700.

Weight. This optimizer makes every update equally long. An added loss therefore does not add to the update, it takes a part of it. I measured how much of the whole update still points along the ordinary gradient (cosine, mean over batches; 1 = nothing is taken):

| network and what stands beside its batches | epoch 50 | epoch 100 | epoch 200 / end |
|---|---|---|---|
| the running `..._added_practice_s42`, its own added sequences (16 short ones of weight 4, and joined ones) | 0.72 | 0.66 | - |
| control, 8 questions, weight 1 | 0.83 | 0.83 | 0.59 |
| control, 8 questions, **weight 0.5** | **0.94** | **0.94** | **0.81** |
| control, 8 questions, weight 0.25 | 0.98 | 0.98 | 0.94 |
| finished base run with practice, 8 questions beside best-setting batches, weight 1 | - | 0.97 | 1.00 |

(measured, one seed.) The control never practised, so the questions stay hard for it and pull hard: its rows are the worst case. A network that has practised is hardly pulled any more (last row).
Why it matters: the run in the first row has clearly lower exactness on ordinary training sequences than the control: 10.13% against 14.43% at epoch 50, 20.55 against 25.40 at 100 (read). The base run, with weight 1, lost no score: +0.4 points [-2.6, 3.4] against two seeds (read).
Weight 0.5 is a judgement between "costs nothing" (0.25) and "learns as fast as in the base run" (1). I have not trained with any of them.

When. From the start and constantly. More at the start is where the pull hurts most, because the network has mastered nothing, and in this setting the ordinary exactness at epoch 100 goes with the final score: 25.34 led to 67.5 points, 18.18 to 62.1 (read, two runs). The practice moves by itself from what is mastered to what is not (section 3), so no schedule is needed.

## 3. An operation is asked more often the harder it is

After the base run 86 of 379 operations, and four of the seven turns, had no program that works on 80% of other tasks' grids (read). It asked every kind equally often. Section 16 of the report needed about 48,000 questions a turn to get those four right (read).

**Decision: the share of a kind = 0.1 + the part of its own questions answered wrong, divided by the sum over the 27 kinds.** The training counts right and asked of every kind, an older epoch counting half as much each time. Example: "fill holes" with 90% right has 0.1 + 0.1 = 0.2, "diagonal flip" with 10% right has 0.1 + 0.9 = 1.0, so the flip is asked five times as often.

- One kind that is never right while all others are always right gets 30% of the questions, each of seven such kinds 11%; a mastered kind keeps 1 to 3%, 40 to 100 questions an epoch (worked out). Example: 11% are about 440 an epoch and 44,000 in 100 epochs.
- The share is by kind, not by single operation. Every sequence is seen turned and with its colours exchanged, so that "fill holes with red" and "fill holes with blue" become each other. Inside a kind there is nothing left to balance.
- The model is told nothing. The number of the kind goes to the counter in `train.py` only and never to the network (tested).
- The counts stand in the log (`bank epoch=... right_by_kind=...`) and in the checkpoint, and a resumed run goes on with them.

## 4. Which grids: a flaw of the first practice, and what I changed

**The base run knows the grids it practised on.** I asked the finished base run questions like those of its practice, one to three pairs shown and one grid asked, on grids of four sorts (measured, 1,217 to 1,320 questions a sort on about 300 tasks each):

| asked on | right |
|---|---|
| grids it practised this kind on | 98.5 [97.8, 99.1] |
| grids of the bank, tasks that never met the kind | 95.5 [93.8, 96.9] |
| new grids of tasks that met it | 90.5 [88.8, 92.0] |
| new grids of tasks that never met it | 90.6 [88.5, 92.5] |

The loss is in the kinds with few grids. "Fill holes": 100 on practised grids, 73 to 75 on new ones, with 190 grids to practise on. "Paint what has a hole": 100 and 64 to 67, with 103 grids. Whether the task had met the kind makes no difference; whether the grid is new does. A share that follows exactness (section 3) would see 100% there and stop asking.

**Decision: a larger pool of grids.** Beside the 1,738 grids of the bank, 12,306 small ones from the generated pairs of the same 400 training tasks, 14,044 in all (counted): 25 a task, more for kinds with few grids. It takes 72 MB on disk and about 395 MB of memory shared by the loader's processes. It is built by `src/bank_pool.py` from training tasks only and stands ready in `src/bank_pool.npz`.

**Some questions of the first practice could not be answered.** Example: a line is to be drawn between two things of different colours in "their own" colour; which of the two wins depended on the reading order, and a turned view hides that. About half of the "between, own colour" questions and one in six of "keep the fullest panel" were such (counted on samples of about 145 a kind). Now a grid is used for an operation only if the operation does the same in eight random views: 0 of 3,864 questions of an epoch could not be told from what is shown (counted).
The old measurement still holds 15 such questions among its 860 (30 of 40 "between, own colour" and 35 of 40 "fullest" can be told). I left the measurement as it is, so that old and new values stay comparable.

## 5. What is held out

1. **Tasks.** One task in four never meets a given kind, neither shown nor asked (the split of section 15, unchanged). For a turn it is the kind of turn kept back from the task until now, for the exchange the one task in five without exchanges. These tasks are where measuring happens.
2. **Kinds.** The same five as in section 15 are never practised: put the mirrored copy beside it, cut out the largest thing, paint the inner cells, join four mirrored copies, lay panels on top of each other.
3. **Combinations.** The new combinations of practised parts are the same as in section 15 and are not practised.
4. **New: colours of four kinds.** Eight colours of a kind are practised, two are not. Those two colours are practised only by other kinds. That asks for "act + attribute": can the model fill holes with black if it filled them only with other colours, but painted black elsewhere?

| kind | never practised in |
|---|---|
| fill holes | 0 and 9 |
| paint around the cells of a colour | 2 and 6 |
| paint between two things | 3 and 4 |
| paint what is not part of a solid 2x2 block | 5 and 7 |

The colours are those the network sees, after the exchange of colours of the view. 353 of the 379 operations are practised.
What this can show: these colours are "not practised alone". Ordinary ARC tasks still show some of them. Two tasks fill holes, three paint between things, three are the 2x2 kind; no task paints around a colour (counted). Only that second kind is clean with respect to all training data.

A question is dropped if it would give away something held out: if another operation, held out from the task of a grid, makes the same answer there.

The control has no practice at all, so all differences to it come from the practice as a whole. The run cannot say what each of my changes (larger pool, shares, weight) does.

## 6. Tests

All on my copy of the code; GPU 1, at most 7 GiB.

| question | result |
|---|---|
| Practice off: is the loader the control's? | Yes. Epochs 0, 101, 264 and 329, 1,932 batches: the same digest for every batch (counted) |
| Practice on: are the 30,908 ordinary sequences of those epochs the same? | Yes, token for token (counted) |
| Is anything held out ever shown? | No held-out colour and no kind a task never meets in all questions of these epochs; 1,200 looked at closely: 0 leaks (counted) |
| Do the shares of the questions follow the counts? | Yes, in the loader's own processes (counted) |
| Ordinary loss unchanged? | Within 7e-8 on the real network with the control's weights of epoch 50 (measured) |
| Ordinary gradient unchanged? | Differs by 0.42% from the control's; the control run twice differs by 0.33% from itself, in another order by 0.37% (measured). So within rounding |
| Added part counted once, with its weight? | Whole gradient = ordinary + added within 0.54%; loss at weight 1 is twice that at 0.5 within 7e-9 (measured) |
| The repository's training check, extended for these questions | Passed in the best setting with 2 questions and weight 0.5, in the base setting with 3 and weight 2, and with practice off (measured) |
| Resuming | In that check: the resumed run asks the same questions, its first batches are the same to the last digit, it ends within 4.1e-3; another number, weight or none is refused (measured) |
| Evaluation and decoder untouched? | `check.py` on the control's weights of epoch 200 (480 questions of training tasks: read, write, check, three programs in a row) gives the same numbers with my code as with the control's own (measured) |
| Real network, best setting, going on from the finished base run, so that questions are answered right and the shares move | Four epochs on 30 small tasks, batch 2, 2 questions, 240 questions an epoch, all 27 kinds. The counts in all four checkpoints follow from the log. The questions of epochs 2 to 4 fit their shares: chi squared 25, 29 and 28, below 38.9, the 5% point. A run resumed after epoch 2 asks the same number of every kind in epoch 3; 164 and 165 of 240 were right, and from that one difference epoch 4 asks slightly other questions (measured) |
| The extended check on the older source trees | `mdlARC_neo_added` and `mdlARC_neo_bank` pass it as before (measured) |

The small network of the repository's check never answered a question right. Counting right answers is therefore tested only in the last but one row.
That row also shows a price of section 3: what is asked depends on what was answered right, and rounding on a GPU can change one answer. Two runs with the same seed will not ask exactly the same questions. The ordinary sequences are not touched by this.

## 7. Today's measurements on this run

I tried them on a stand-in: my code with the control's weights of epoch 200.

| tool in `scripts/arc/lists/` | runs unchanged? |
|---|---|
| `check.py` | yes |
| `measure_operations.py` | yes; gives the control's values within rounding (exchange 8.3, 22 kinds 22.4 against 22.2) |
| `library_bank.py` | yes, with 3 checks a pair in 107 s. It asks 405 operations: 353 of the 22 kinds, 45 exchanges, 7 turns. In the base run it was 430; the held-out colours are missing |
| `one_new_step.py` | yes, 499 s with 4 pairs and 60 questions |
| `write_lists.py` | yes, `hand 6` in about 3 minutes. It accepted no list of two or more operations, as expected of a model without practice |
| `held_colours.py`, new, in `tools/` | yes; held-out colours in three ways: program read from a pair, colour put into the program of another colour, program of another colour as it is |
| `pool.py`, new, in `tools/` | yes, tried with 6 questions a kind; in full on the finished base run (table of section 4) |

The stand-in has a library of 19 programs. A run that has practised has far more, so `one_new_step.py` and `write_lists.py` will take longer there.

Seen and unseen grids. The training file holds about 1,000 generated pairs a task, so I checked the tools' own new grids: 6,400 pairs of 400 tasks. None stands in the training file, none with the input alone; 191 do in another orientation or other colours (counted). The practice pool is taken from the training file, so they are new for the practice too. I did not check `lists-new.json`; I do not use it.
The tools take the operations, and the pairs a program is read from, from the old bank of 1,738 grids; what is asked are the new grids above. So their values compare with earlier runs of the best setting.
To use the two new tools, copy `tools/held_colours.py` and `tools/pool.py` into `scripts/arc/lists/`. `held_colours.py` takes the operations from `mdlARC_neo_bank_beside`, so that tree has to be installed (section 10); then it also works on older runs. The other tools are the repository's own. Only `run.sh` (GPU rule) and one line of `trained.py` (other folders for the stand-in) differ in my copy; keep the repository's.

## 8. Marks, fixed now

Today's values, all in the same measurement, one fixed program an operation on new grids of tasks that never met it (measured; the control at epoch 200 of 330):

| | control, 50 / 100 / 200 | base run with practice, 50 / 100 / 150 / end |
|---|---|---|
| exchange of two colours | 6.7 / 5.0 / 8.3 | 14.2 / 89.2 / 99.2 / 100 |
| half turn and two flips | 18.1 / 27.5 / 34.7 | 4.4 / 40.3 / 75.0 / 99.2 |
| quarter turns and diagonal flips | 0.4 / 0.6 / 0.6 | 0.8 / 1.9 / 5.2 / 48.3 |
| 22 practised kinds | 15.7 / 20.5 / 22.2 [19.3, 25.4] | 40.4 / 56.7 / 65.4 / 82.5 [79.4, 85.5] |
| new combinations | 3.3 / 4.2 / 4.8 | 2.2 / 3.7 / 1.5 / 2.8 |
| kinds never practised | 8.5 / 11.0 / 28.5 [22.7, 34.7] | 4.5 / 11.0 / 10.0 / 18.0 |

The control must be measured again when it has ended. Where a mark names the control, its end value counts.

### Score

One score is good to about 3.5 points either way (read: 62.12 against 67.50 has the interval [-9.0, -1.88]).

- Lost: 4 points or more below the control and the paired interval below 0.
- Risen: 4 points or more above and the interval above 0. That is a sign, not a claim. A claim needs a second seed of both runs and the lower end above 0.
- Not lost: only with two seeds, lower end above -2.
- Anything else with one seed is "not decided".
- My guess: between 0 and -2. A list of operations does not raise the score by itself; it is found with examples that evaluation tasks do not have.

### The questions of section 15 in this setting

| question | passed | failed | base run |
|---|---|---|---|
| 1. exchange of two colours | 95 or more | under 90 | 100 |
| 2. half turn, two flips | 90 or more | under 80 | 99.2 |
| 2b. quarter turns, diagonal flips | 80 or more | under 50 | 48.3 |
| 3. 22 practised kinds | 75 or more; 88 or more is better than the base run | under 50 | 82.5 |
| 4. new combinations of practised parts | 30 or more | under 10 | 2.8 |
| 5. kinds never practised | 10 points above the control, intervals apart | 10 points below the control | 18.0 |
| 6. operations with exactly one program | 80% or more | under 50% | 328 of 430 = 76% |
| 7. tasks written as two or more operations, right on new grids, an operation shared with another task | 12 or more | 6 or fewer | 6 |
| 8. accepted lists that are right on new grids | half or more | under a third | 6 of 9 |
| 9. a rule followed by an operation it never met, on grids where the rule alone is right | 60 or more | under 30 | 77.7 [65.7, 87.1] |
| 10. score | see above | see above | |
| 11. new: held-out colours | the program read from a pair is right at least 0.8 times as often as in practised colours, and the program put together of act and colour on 50% or more | put together under 10% | read 86.5, put together 68.2, but it had practised these colours |

Between passed and failed is "not decided". For question 11 the program of the same act in another colour, unchanged, has to stay at 5% or less, else the answer does not depend on the colour. Values today (measured, 192 questions on held-out and 256 on practised colours, 130 to 138 tasks):

| | control, epoch 200 | finished base run, which practised all ten colours |
|---|---|---|
| held-out colours, program read from a pair | 10.4 [6.6, 14.9] | 86.5 [80.7, 91.3] |
| held-out colours, program put together | 12.0 [7.6, 16.8] | 68.2 [60.7, 75.1] |
| held-out colours, the act's program in another colour | 0 | 0 |
| practised colours, read | 9.4 | 80.5 [75.7, 85.3] |
| practised colours, put together | 5.1 | 73.0 [67.5, 78.5] |

"Put together" means: take the program for "fill holes with red"; compare the programs "paint around with red" and "paint around with black"; put the codes in which those two differ into the first. If the colour has codes of its own, the result fills holes with black. In the base run this works on 68%, so its codes for colour can be moved from one act to another. But it had practised every one of these colours in every one of these acts. Whether it works for a pair of act and colour that was never practised is what question 11 asks, and 68 is roughly the best to expect.
The put-together program is chosen among several dozen candidates by trying them on up to 8 pairs from other tasks. So examples are needed to find it; it is not written blind.
I fixed the marks of question 11 before I measured the base run.
Question 7 is what the user wants most; 1 to 6 only say why if it fails. Expect 4 to fail: nothing here aims at it.

### Looks during the training

| epoch | go on if | control then |
|---|---|---|
| 10 | losses are numbers, at least 100 codes evenly used, the questions' loss falls, some questions right | 414 codes |
| 50 | ordinary exactness 12.3 or more, at least 300 codes evenly used, 22 kinds 30 or more | 14.43; 479; 15.7 |
| 100 | ordinary exactness 21.6 or more, 22 kinds 45 or more, exchange 60 or more, half turn and flips 35 or more | 25.40; 20.5; 5.0; 27.5 |

- 12.3 and 21.6 are 85% of the control's values. Two seeds of the same setting differ by 2.4 to 3% of the value (read), so 15% is no accident.
- Ordinary exactness too low, kinds good: stop, start again with weight 0.25 (`neo_on_arc_rearc_bank_weight025_all6_s42`; the launcher takes this name).
- Ordinary exactness good, kinds too low: stop, start again with weight 1.
- Both too low: stop and look for a fault; do not turn the weight.
- Four quarter turns are no reason to stop: in the base run they came only after epoch 150.

The looks use training tasks only. No answer of an evaluation task was opened for this document.

## 9. Time and memory

- Memory (worked out): the largest batch grows from 65,594 to 69,727 tokens (counted on 112 of 330 epochs). The control's peak is 39.2 GiB allocated and 39.8 reserved; `added_practice` with 78,000 tokens reached 47.7 (read). Between them this run comes to **41 to 43 GiB, about 44 reserved**. The launcher asks for 57 free, because of the evaluation afterwards.
- Time (worked out): `neo_on_arc_rearc_s42` took 92.6 s an epoch alone, `added_practice` 105 s with more tokens than here (read, medians). So **101 to 104 s an epoch, about 9.4 hours alone, and about 15 minutes of evaluation**. Beside another training it takes far longer: the control's median beside others is 259 s.
- **The profile run on GPU 3 was not done**: it had 12 to 14 GiB free this morning and the rule asked for 60. So these are not measurements. Look at `peak_reserved_gib` after the first epochs.
- Disk: 74 MB a run for the pool, checkpoints as the control. `/data` had 62 GB free at 11:05.

## 10. Install and start

Nothing here has been done.

```bash
T=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/lists_best/tree
E=/data/minjun_dev/toy-NEO/arc/external
rsync -a --exclude runs --exclude assets --exclude __pycache__ $E/mdlARC_neo_bank/ $E/mdlARC_neo_bank_beside/
patch -d $E/mdlARC_neo_bank_beside -p1 < $T/patch/tree.patch
cp $T/mdlARC_neo_bank_beside/src/bank_pool.py $T/mdlARC_neo_bank_beside/src/bank_pool.npz $E/mdlARC_neo_bank_beside/src/
cd /home/minjun_dev/toy-NEO
patch -p1 < $T/patch/launcher.patch
patch -p1 < $T/patch/train_check.patch
SOURCE=mdlARC_neo_bank_beside PROGRAM_READ=all BANK=8 BANK_WEIGHT=0.5 scripts/arc/external/mdlarc_neo_program_run.sh neo_on_arc_rearc_bank_all6_s42 <GPU> rearc codes
```

The launcher patch adds `BANK_WEIGHT`, asks for it when `BANK` is used in the best setting, refuses it together with `SPLICED`, and holds the name to the switches: `all6` in the name if and only if all six codes are read. Thirteen names were tried with a dry version, all as intended (`log/launcher-names.txt`).
The first form of this patch was wrong: the launcher had changed in the repository at 10:50 (switches `PARTS`, `PARTS_SHARE`, `TWO_GRIDS`) after I had copied it, and my patch would have removed them. I found this shortly after 11:03 and rebuilt it on the present file with `patch/make.py`. If the launcher changes again, run `patch/make.py` again; it stops if a line it needs is gone.

## 11. What I did not check, and what failed

- The whole chain of `launch_run.py`, training and then evaluation, was not run with this code. A test with one epoch and `VIEWS=2` before the real start would close that.
- No training of real length. Whether practice helps in this setting, and whether weight 0.5 is right, only the run can say.
- No profile run (section 9).
- The ordinary sequences are the same, but dropout draws other random numbers than in the control, because the batches are longer.
- The pull of the questions was measured on one seed. The case "base run at the end on its own batches" ran out of memory and was not repeated.
- The largest batch was looked for in 112 of 330 epochs.
- The kinds, the five held-out kinds and the operations are ours. If this run passes, it shows that practised operations are shared between tasks, not that the model found them.
- The intervals are over tasks, not over seeds. Everything here rests on one seed a setting.
