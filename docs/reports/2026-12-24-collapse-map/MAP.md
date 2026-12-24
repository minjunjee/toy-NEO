# Collapse map (24 December, 17:06 KST)

Which method breaks at which stage, what the data is short of, and what to run next. Built from `cases/`, `parts/` and `data/` as corrected by `check/`, and from the project's primitive tests (`docs/reports/neo-on-arc/*-primitives.json` in toy-NEO).
Here the four notes are `notes-cases.md`, `notes-parts.md`, `notes-data.md` and `notes-check.md`; the scripts and raw answers stayed in the scratch folder of the session and are not kept.
Everything is measured unless marked *read* (taken from a report, not repeated) or *guess*. A *turn* is a rotation or a flip. An *exchange* swaps two colours.

## Answer

1. **With about 4 pairs a task, every model stores pairs instead of rules.** This comes first. NEO falls from 90 to 13% on new grids of its own training tasks (20% when the grids have the same size), the model without NEO from 100 to 25% (34%). So the codes are not the cause.
2. **With about 1,000 pairs a task, NEO learns the rules, but as whole tasks.** New grids are as good as trained pairs (69 and 65%). Another task's program still gives 0.7%, and the codes of an operation carry almost nothing into another task (turns 0%, exchanges 5%). Rules that name two or more colours are lost on top: 34% for NEO, 77% without NEO, from the same data.
3. **An operation practised apart can become a shared part.** In the run that finished today, the codes of an exchange, put beside the program of a task that never met it, give 61.5% [50, 72]. Another exchange's codes give 0%. Turns reach 15%. One seed.
4. **ARC's own rules use that part only when the exchange is the whole rule.** Changing the sixth code changes the answer as it should in 73 of 85 questions in three one-step tasks, and in 3 of 36 in five tasks where the colour change is the last of 5 to 58 steps.
5. **The data is short of pairs a task first, then of different rules.** By count it is not short of deep tasks or of kinds of operations. The colour failure is not a shortage of data.
6. **Largest open question:** when a rule has several steps, can its program be made of practised parts? No run so far has both learned rules (many pairs) and operations practised apart. One run of about 4 GPU hours has both.

## The map

Percent of answers fully right, one upright view, no vote. **Bold** marks where a method breaks first. "-" = not measured.

| method | 1. stores pairs instead of rules: trained pairs -> new grids (same size) | 2. programmer names the task: own program -> another task's program; share of the vectors that is the task | 3. code does not carry one operation: shown and asked alone, turn / exchange | 4a. executor cannot carry it out: failures that no better program mends | 4b. rules naming 2+ colours / other rules, trained pairs | 5. known operation in a task that never met it, turn / exchange | 6. deep programs: up to 11 steps -> 28 and more, new grids | score, two answers |
|---|---|---|---|---|---|---|---|---|
| *About 4 pairs a task* | | | | | | | | |
| NEO, six codes | **90.0 -> 12.9 (20.0)** | 35.1 -> 1.0; 80 | 3.6 / 2.9 | 91 [85, 96] | 52.6 / 97.1 | 0.0 / 8.4 | 15.2 -> 11.0 | 50.5 |
| codes written one at a time | **92.5 -> 12.5 (18.6)** | 36.5 -> 1.4; 58 | 2.7 / 2.4 | 91 [87, 96] | 69.7 / 96.8 | 0.0 / 8.6 | 14.5 -> 10.4 | 52.1 |
| six codes, no order | **92.0 -> 16.6 (24.1)** | 38.2 -> 1.0; 82 | 5.4 / 3.6 | - | 64.7 / 97.1 | 0.0 / 4.4 | 18.9 -> 14.2 | 55.7 |
| six free vectors | **94.3 -> 18.9 (27.1)** | 38.4 -> 0.3; 84 | 1.3 / 6.7 | - | 76.4 / 97.6 | 0.0 / 7.1 | 22.5 -> 14.0 | 56.6 |
| without NEO | **99.7 -> 25.1 (34.4)** | no program | - | - | 99.3 / 99.8 | - | 29.5 -> 18.4 | 66.2 |
| NEO, operations mixed in | **- -> 13.9** | 32.5 -> 2.3; 80 | 24.1 / 25.7 | - | - | 2.1 / 16.1 | - | 48.5 |
| one at a time, mixed in | **- -> 13.8** | 34.6 -> 1.9; - | 23.2 / 42.1 | - | - | 0.4 / 13.6 | - | 50.0 |
| six free vectors, mixed in | **- -> 21.4** | 37.5 -> 0.3; 83 | 29.9 / 77.6 | - | - | 1.7 / 6.1 | - | 57.8 |
| NEO, operations shown apart, programs spliced | **- -> 16.4** | - | 54.5 / 99.3 | - | - | 11.4 / 8.2 | - | 53.5 |
| NEO, operations shown apart, programs beside | **- -> 15.8** | - | 53.6 / 99.9 | - | - | 15.1 / **61.5** (pass) | - | 52.5 |
| *About 1,000 pairs a task, and grid scaling* | | | | | | | | |
| NEO, six codes | 65.3 -> 68.6 (71.2) | **41.1 -> 0.7; 85** | **17.4 / 6.4** | 93 [78, 110] | **23.5 / 73.1** | 0.0 / 4.8 | 69.8 -> 65.8 | 67.5 |
| one free vector | 78.6 -> 77.0 (80.3) | - | - | - | 64.5 / 81.3 | - | 77.5 -> 71.9 | 73.3 |
| without NEO | 84.0 -> 80.5 (82.5) | no program | - | - | 78.9 / 85.0 | - | 83.3 -> 74.0 | 80.5 |

How to read the columns:

- **1.** New grids come from the RE-ARC generators, which also made the 1,000 pairs. They are larger than ARC's own, so the value in brackets is the fair one. On ARC's own test grids the gain from the best setting is much smaller, 7 to 9 points a view. In the rows with "- ->" the new grids are 6,080 other questions, on which plain NEO has 13.6.
- **2.** Asked on evaluation tasks. The share is the part of the variance of the program vectors that the name of the task explains.
- **3.** Small grids of up to 100 cells.
- **4a.** It says "not mended through the program after training". It does not say that the executor must be rebuilt.
- **5.** Best of four ways to put the codes in, picked after seeing. The marks were 40 for turns and 47 for exchanges. All 45 exchanges occur in training; what is new is the pair of task and exchange. The row of the best-setting NEO is my own run (200 tasks, 8 grids each, one seed) and nobody has checked it.
- **6.** Depth costs less than stage 1. On unseen tasks a doubling of depth costs 9.7 points [6, 13] and a doubling of grid size 5.3 [1, 9]; this is known for the model without NEO only.
- **Score.** 400 evaluation tasks. Two seeds in the first five rows, six in the last, one in all others.

### Where ARC's own rules take up a practised part

The last step of an ARC rule is changed by putting another operation's code at place six.

| run | exchange is the whole rule (3 tasks) | exchange ends a longer rule | turns, all | a wrong code instead, all |
|---|---|---|---|---|
| NEO, about 4 pairs | 0 of 25 | 0 of 22 | 0 of 22 | 0 of 56 |
| NEO, operations shown apart, programs spliced | 26 of 85 | 1 of 47 | 0 of 35 | 4 of 149 |
| NEO, operations shown apart, programs beside | **73 of 85** | 3 of 36 | 1 of 33 | 0 of 137 |
| NEO, best setting, no operations | 0 of 12 | 0 of 27 | 0 of 18 | 0 of 48 |

This corrects the project's own printout, which says 0.0% on new grids for the third row. It takes the place that is best on the other half of the tasks, and all three tasks where the edit works fall in the same half. I picked place six after seeing the result, so the second seed has to confirm it. Counts: `edit_by_task.txt`.

![pairs or rules](figures/1_pairs_or_rules.png)
![known operation in a new task](figures/2_known_operation_new_task.png)
![colours named](figures/3_colours_named.png)

## What the data is short of, in order

1. **Pairs a task.** The base setting has 4 (median). An older run of this project gives 2, 24, 60 and 76% on new inputs with 4, 16, 64 and all pairs (*read*). Inside the best NEO, tasks with about 1,000 pairs keep their level on new grids (69 to 69), evaluation tasks with about 3 pairs do not (75 to 42). Limit: the jump from 13 to 69 changed two things at once, pairs and grid scaling, and training shares the generator with the test.
2. **Different whole rules.** 113, 227, 454 and 907 known tasks give 1, 3, 10 and 22% on unseen tasks (*read*). A twin rule among the known tasks is worth 33 points [5, 58]. Adding 2,721 BARC tasks gave 22 to 33%, 10,000 no more than that (*read*).
3. **Combinations of known operations.** 46% of the 1,793 links between two steps occur in one task only, and 24% of the links that held-out tasks need are in no known program. These are counts. Nobody has shown that more combinations help.
4. **One domain: tasks that build a new, smaller grid.** 12% against 45% on unseen tasks. They are 43 of 400 ARC tasks and 4.3% of BARC. With about 1,000 pairs they are above average (NEO 78%), so the model can do them.
5. **Single operations practised alone.** Only 13 of 400 ARC programs have one step. Practice apart is what made the exchange carry. No gain on the ARC score is shown yet: +2.0 points [-1.1, 5.3].

Not short, by count: deep tasks (159 of 400 programs have more than 30 steps, though nobody has varied depth) and kinds of operations (0 of 93 occur in one task only). Not a data problem: rules that name several colours, because the model without NEO learns them from the same pairs. They carry at least a fifth of NEO's gap to the model without it.

## What to run

**1. Many pairs and operations practised apart, in one run. About 4 GPU hours, seed 42.**
The run of the tenth row (operations shown apart, programs beside) plus RE-ARC pairs no larger than the task's own largest pair, without grid scaling, 4 drawn a task and epoch so that the number of questions stays about equal. The official test pair of the 345 training tasks with at least 4 pairs is kept out of training.
Its partner with 4 pairs a task exists already. Three readings, marks fixed now (my suggestion):

| reading | today | if it rises | if it stays |
|---|---|---|---|
| last step of ARC's own longer rules changed, place six | 3 of 36 | 20% or more, wrong code at most 5%: parts were missing because rules were never learned. Pairs first, then more practised operations | the shortage is not data. Change how a step gets its operation and its colours |
| held-back ARC pairs | not measured | 10 points or more over the partner: pairs are the shortage on real grids | under 5: the gain came from the generator |
| exchange in a task that never met it | 61.5 | - | below 47: learning the rules pushes the part out |

- The second reading needs one more run of about 4 hours, the same without the added pairs. Start it only if the first reading leaves the question open.
- At most 25 ARC rules end in a turn or colour change after other steps, so only a large effect can be seen.
- The training code has a path for operations shown apart beside RE-ARC pairs. I read it, nobody has run it. The size filter, the held-back pairs and a base setting with RE-ARC pairs are small changes still to be made.
- Without new code, the best setting with the same switch asks the first and third question for about 9 GPU hours. The launcher does not refuse it (*read*, not tried).

**2. Ask a run that is already training. No new training, about 20 minutes.**
`neo_on_arc_rearc_all6_s42` reads all six codes in every iteration, at the best setting. When it ends (about 7 to 22 hours from now, its GPU is shared), ask the 63 rules that name two or more colours. NEO has 33.9, one free vector 62.8. At 48.9 or more, reading one code an iteration loses the colours. Below that, the codebook is the suspect. The mark is from section 12 of the design.

Already running and worth waiting for: the second seed of the tenth row, and the same data with six codes and no order (criteria in section 13). Not now: more depth, more BARC tasks, more codes. Nothing measured points there first.

## Not known

- Whether rules of several steps can be built from shared parts at all.
- Whether more pairs help on ARC's own grids. Every large gain was measured on generated ones.
- Whether 61.5% and 73 of 85 hold in a second seed. The best-setting NEO and all runs with operations also have one seed.
- Why turns fail. Alone they reach only 54%, and four of the seven share the same six codes.
- What loses the colours, the codebook or reading one code an iteration.
- Most of the gap on evaluation tasks. The colour rules explain at least a fifth.
- Whether depth of the training data matters. It is not short by count, and nobody has varied it.
- How NEO does on unseen tasks by depth, and the rules of the 347 ARC-2 tasks.
- Whether parts for colours never practised could be formed. One code stands for a pair of colours, and all 45 pairs were practised.

## Files

`map/cells.py` (columns 4b and 6), `map/primitives_best.sh`, `.log` and `.json` (my run on the best-setting NEO), `map/edit_by_task.py` and `.txt` (last step by task), `map/charts.py` (the three charts).
