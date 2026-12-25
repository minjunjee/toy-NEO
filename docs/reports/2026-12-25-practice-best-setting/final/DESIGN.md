# Practising single operations in the best setting

Run: `neo_on_arc_rearc_bank_all6_s42`. Control: `neo_on_arc_rearc_all6_s42` (finished, 67.50% on ARC-AGI-1).
Marks fixed 2026-12-25 16:38 KST, before the run exists. (measured) = a model was run, (counted) = data or logs were counted, (read) = from the reports or logs, (worked out), (guess). Square brackets: 95% intervals over tasks. One seed a run unless said.

## In plain words

NEO reads one example pair of a task and writes down six code numbers. A second network reads only these six numbers and a new grid, and draws the answer. We want the numbers to mean operations such as "fill the holes with red", and we want two tasks that need the same operation to use the same numbers.

In the base setting a model got there by practising single operations beside the ARC tasks. In the best setting, where the score is 67.50 instead of 56.12, no model has practised them. Without practice only about 6 of 100 tasks have a program that also works on other tasks' grids, nearly all of them one-step rules such as "mirror" (measured).

The new run learns the same ARC tasks in the same order as the control. Beside every 16 ordinary sequences it gets 8 short questions about one operation.

> **Example.** Two pairs are shown, taken from grids of two different tasks. In both, the holes of a figure are filled with red. Then comes a grid of a third task, and the answer is that grid with its holes filled with red. Nobody tells the model that this is practice, or what the operation is called.

If it works, "fill the holes with red" has one program of six codes that works on the grids of any task, also of tasks where it was never practised, and the lists that are written for real tasks use it. The score should stay where it is. **I do not expect the score to rise**: in the base setting lists as second answers gained no task and lost none (measured).

## What is trained

| | control | this run |
|---|---|---|
| ordinary sequences a batch | 16 | the same 16, token for token (counted, 46,362 of 46,362) |
| short questions beside them | none | 8, about 1.27 million in the run |
| kinds of operation | none | 27: the 22 of the base run, quarter turn, half turn, flip, diagonal flip, exchange of two colours |
| loss | ordinary | ordinary + 0.5 x that of the questions |

- **Which kind is asked.** The share of a kind is 0.1 + the part of its own questions that were answered wrong, divided by the sum over all kinds. A kind that is always right keeps 1 to 3% of the questions.
- **Weight 0.5.** It hardly bends the update away from the ordinary gradient: cosine 0.94, against 0.83 with weight 1 (measured by the builder on the control at epochs 50 and 100; 1 = not at all).
- **Held out.** One task in four never meets a given kind; all measuring is done there. Five kinds are never practised. Four kinds are never practised in two of the ten colours, for example filling holes with black.
- **Kinds.** I left none out and added none. 93 training tasks have a hand-made list of operations. Of the 47 lists with two or three steps that hold on new grids, 9 need practised kinds only, and 18 lack exactly one kind. But these are 17 different kinds, and only one of them serves two tasks (counted): exchange the commonest colour with the rarest. On a single grid that is the same as an exchange of two numbered colours, which is practised. Practising a step that one task alone needs would make a private step, not a shared one.

## What I changed after the review

| fault | repair |
|---|---|
| A shown or asked pair could also be what a never-practised kind makes: 43 of 23,184 questions by the reviewer's own code | Such pairs are refused: now 1 of 23,184 by that code, 0 of 11,316 pairs by the code of the run |
| The log line on code use counted the questions too, so "300 codes in use" could not be compared with the control | It now counts ordinary pairs only; the bank line gives the number with the questions |
| The tool for practised against new grids silently left out one of its four columns | Repaired, the column is there |
| With the training log switched off, training crashed | Repaired; it runs through (measured) |
| The tests missed 7 planted faults in the training and several in the loader | Extended: all 14 planted in the training and all 8 in the loader are noticed, and the clean tree passes |
| The launcher changed in the repository at 15:46 KST; the earlier patch no longer applies | Rebuilt on today's file. If it changes again, run `patch/make.py` again |

## Tests on the final tree

| question | result |
|---|---|
| Practice off: the control's batches? | yes, 1,932 of 1,932 (counted) |
| Practice on: ordinary sequences unchanged? | yes, 46,362 of 46,362 (counted) |
| Does each question show the operation it asks for? | 23,167 of 23,184 by independent code; 29 allow another answer by that code, none by the code of the run (counted) |
| Ordinary loss and gradient unchanged? | loss within 7e-8; gradient differs by 0.41%, the control twice by 0.34% (measured) |
| Questions counted once, at their weight? | the update is 0.995 x ordinary + 1.002 x questions, worked out with the control's own code (measured) |
| Resuming | same ordinary sequences, 104 of 104 questions the same (measured) |
| `launch_run.py`, training to scored answers | ran through on a small copy with three training tasks (measured) |
| Training check of the repository, extended | passes in both settings, without practice, and on the two older source trees (measured) |
| Six measuring tools on a stand-in | all run; values as before (measured) |
| Full size on GPU 3 | peak 40.8 GiB in the largest batch; about 105 s an epoch alone, 125 to 158 s beside other jobs (measured, two epochs) |

So the training takes about 10 hours alone and 11 to 15 beside others (worked out), then the evaluation.

## Marks

One fixed program an operation, on new grids of tasks that never met it. "Between" always means: not decided.

| question | control | base run with practice | passed | failed |
|---|---|---|---|---|
| 1. exchange of two colours | 5.8 [1.7, 10.3] | 100 | 95 or more | under 90 |
| 2. half turn, two flips | 65.0 [58.0, 71.3] | 99.2 | 90 or more | under 80 |
| 3. quarter turns, diagonal flips | 1.5 [0.6, 2.7] | 48.3 [43.7, 52.9] | 80 or more | under 50 |
| 4. the 22 kinds | 36.0 [32.8, 39.4] | 82.5 [79.4, 85.5] | 75 or more | under 50 |
| 5. new combinations of practised parts | 6.3 [4.2, 8.5] | 2.8 | 30 or more | under 10 |
| 6. three kinds never practised: cut out the largest, paint the inner cells, lay panels on top | 9.2 | 10.0 | 25 or more | under 15 |
| 7. operations with exactly one program | 10 of 430 | 328 of 430 | 80% or more | under 50% |
| **8. ten named training tasks: a list of operations is right on new grids and shares an operation with another task** | **0** | **5** | **8 or more** | **5 or fewer** |
| 9. accepted lists that are right on new grids | not measured | 6 of 9 | half or more | under a third |
| 10. a rule followed by an operation it never met, where the rule alone is right | not measured | 77.7 [65.7, 87.1] | 60 or more | under 30 |
| 11. held-out colours, program put together from act and colour | 9.9 [5.8, 14.4] | 68.2 [60.7, 75.1], had practised them | 50 or more | under 10 |
| 12. score | 67.50 | 56.12 | risen: 4 points above, paired interval above 0 | lost: 4 below, interval below 0 |

- **Question 8 is what you asked for.** The tasks are 2013d3e2, 28bf18c6, 6773b310, 7468f01a, 90c28cc7, 913fb3ed, 9f236235, a79310a0, ce22a75a, f25fbde4. They were chosen from hand-made lists of training tasks because practised kinds are enough for them. If the true rate is 90% it passes 93% of the time, at 50% only 5% (worked out).
- Beside question 8 always say how many of the ten one single program solves already. In the control these are about five, so there a list explains the answer but is not needed for it.
- Question 6: the other two never-practised kinds, both mirrored copies, are at 95 and 97.5 in the control already. They only count as kept (80 or more) or lost.
- Question 5 will probably fail: nothing here aims at it (guess).
- "Score risen" needs a second seed of both runs before it is a claim. "Not lost" needs two seeds and a lower end above -2.

### Looks during the training (training tasks only)

| epoch | go on if | control then |
|---|---|---|
| 10 | losses are numbers, 100 codes or more evenly used, some questions right | 414 codes |
| 50 | ordinary exactness 12.3% or more, 300 codes, the 22 kinds at 30 or more | 14.43%, 479, 15.7 |
| 100 | ordinary exactness 21.6% or more, the 22 kinds 45, exchange 60, half turn and flips 35 or more | 25.40%, 20.5, 5.0, 27.5 |

Ordinary exactness too low but kinds good: stop, start again with weight 0.25. The reverse: weight 1. Both too low: look for a fault. The quarter turns are no reason to stop, in the base run they came after epoch 150.

## What each outcome means, and what comes next

| outcome | meaning | next |
|---|---|---|
| 1 to 4 and 8 pass, score not lost | operations that we chose can be shared between tasks in the model with the better rules | seed 43 of both runs; then the version without our list of kinds |
| 1 to 4 pass, 8 fails | the operations are there, but real tasks are not written with them | work on how lists are written and chosen, not on more practice |
| 4 or 8 passes, score lost | sharing costs score at this weight | weight 0.25 |
| 1 to 4 fail | this setting leaves no room for practice at this weight | weight 1, or practice first as in the base setting |
| 11 passes | colour is a part that moves between operations | compare with the run that gives each code a colour of its own |
| 11 fails, 4 passes | every act with every colour is learned separately | such parts have to be practised in exchanged pairs |
| score risen | a sign only | second seeds before anything is said |

## What the model is told, to be declared with every result

1. The 27 kinds are ours. The 22 come from lists that were found by hand for the same 400 training tasks.
2. The pairs of one question share one operation. No number or name of it reaches the network.
3. The practice grids come from the 400 training tasks, 14,044 of them. No grid of an evaluation task is among them (counted).
4. How often a kind is asked follows from right and wrong answers in training.
5. 19 of 3,864 questions are, as a whole, also one of the "new combinations" of question 5 (counted). Barring them would remove one-coloured figures from "cut out the figure".

So a pass shows that operations **we** chose are shared, not that the model found them. The later version has to replace points 1 and 2 by steps found from ARC tasks alone.

## Install and start (nothing of this has been done; rehearsed in my folder)

```bash
T=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/lists_best/final
E=/data/minjun_dev/toy-NEO/arc/external
rsync -a --exclude runs --exclude assets --exclude __pycache__ $E/mdlARC_neo_bank/ $E/mdlARC_neo_bank_beside/
patch -d $E/mdlARC_neo_bank_beside -p1 < $T/patch/tree.patch
cp $T/tree/mdlARC_neo_bank_beside/src/bank_pool.{py,npz} $E/mdlARC_neo_bank_beside/src/
cd /home/minjun_dev/toy-NEO
patch -p1 < $T/patch/launcher.patch
patch -p1 < $T/patch/train_check.patch
cp $T/tools/held_colours.py $T/tools/pool.py scripts/arc/lists/
SOURCE=mdlARC_neo_bank_beside PROGRAM_READ=all BANK=8 BANK_WEIGHT=0.5 scripts/arc/external/mdlarc_neo_program_run.sh neo_on_arc_rearc_bank_all6_s42 <GPU 0-3> rearc codes
```

The launcher wants 57 GiB free and refuses a GPU that another run of ours holds. At 16:21 KST GPUs 1, 2 and 3 each held one. The run on GPU 1 had finished training at 16:36 and was being evaluated; that GPU is the first to become free.
At the looks: `CKPT=tiny.epoch050.pt scripts/arc/lists/run.sh neo_on_arc_rearc_bank_all6_s42 <GPU> measure_operations.py`, 2 to 3 minutes.

## Not checked, and limits

- No training of real length. Weight 0.5 rests on gradients, not on a trained run.
- The run changes four things against the base run's practice (more grids, shares by difficulty, more kinds, a weight). It cannot say which one matters.
- Two runs with the same seed will not ask exactly the same questions, because one rounding can change one right answer.
- The control's lists were measured on 27 tasks, not on all 400. Measure both runs with the same tool at the end, questions 9 and 10 included.
- `write_lists.py` and `one_new_step.py` ran on the builder's tree, not again on mine. What they use has not changed.
- The full-size run used the builder's tree; my repairs do not touch the network's work. In four epochs of my tree the largest batch had 71,436 tokens, there 69,727, so expect about 42 GiB (worked out).

## Ready to start?

**Ready**, as soon as GPU 1 is free. Known faults are repaired, all tests pass, the patches apply to today's files, and it fits in memory.
Be clear about its purpose: it asks whether shared operations also appear in the model with the better rules. It is not a run for a higher score.

## What to tell the user now

1. Lists as second answers did not raise the score: 56.12 before and after, no task gained, none lost. Even perfect hand-written operations would add about 1.25 points in the base setting, and in the best setting 0.25 to 0.5.
2. Without practice, the best model has a reusable program for only about 6 in 100 tasks, nearly all with a one-step rule such as "mirror". Two such programs in a row do solve real tasks: f25fbde4 is "cut out the figure", then "enlarge twofold", both borrowed from other tasks, right on 16 of 16 new grids. But one program alone already solves nearly all of these tasks.
3. So practice is needed for shared operations, and the next run tests it in the best setting. The operations in it are chosen by us.
