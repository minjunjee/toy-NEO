# Which evaluation tasks does practice lose in the best setting, and is the loss real?

25 December 2026, 17:58 to 18:15 KST. CPU only, no GPU used, nothing trained or evaluated anew. Everything comes from the stored 80 answers a question (400 tasks, 419 questions) and the training logs.
Evaluation answers are used here to describe. Nothing in this file should pick a method or a threshold.

Names: *plain* = `neo_on_arc_rearc_s42`, *all six* = `..._all6_s42`, *replaced* = `..._spliced_off_s42`, *added* = `..._spliced_off_added_practice_s42`, *free vector* = `neo_once_rearc`. "Both plain" = plain and all six; "both practised" = replaced and added.
One view = one of the 80 answers. Intervals are 95% over tasks (10,000 draws).

## In short

1. **The loss is probably real, its size is not settled.** Two practised runs less two plain runs: -5.6 points [-8.1, -3.3] (measured). Against seed noise that is 3.3 standard deviations, about 1 in 100 by my model of the noise. But both plain runs have seed 42, and no practised run in the best setting has a finished second seed. My guess for the true size is 3 to 6 points.
2. **There is no list of tasks that practice breaks.** Lost by both practised and won by both plain: 10 tasks. Chance gives 12.0 [8, 16] for runs of these scores. Each practised run loses its own tasks.
3. **What is lost is what the plain runs only half knew.** Of the tasks both plain runs solve with 90% or more right views, 0 of 88 are lost. Of those with under 20% right views, 19 of 26 are.
4. **The practised operations do leak into answers, in a handful of tasks.** That is too few to explain the loss. Clearest case: 90347967, below.
5. **In the base setting it is different.** There practice changes the same tasks in every run, and they are not the tasks lost in the best setting.

## 1. Is the loss real?

| first less second (measured) | two answers | tasks better / worse | one view |
|---|---|---|---|
| plain - all six | 0.0 [-3.1, 3.0] | 21 / 22 | -3.0 [-4.6, -1.4] |
| plain - replaced | 5.4 [1.9, 9.0] | 39 / 17 | 0.9 [-0.6, 2.3] |
| plain - added | 5.9 [2.6, 9.3] | 37 / 13 | 1.0 [-0.6, 2.6] |
| all six - replaced | 5.4 [2.3, 8.6] | 35 / 12 | 3.9 [2.3, 5.4] |
| all six - added | 5.9 [2.6, 9.3] | 38 / 13 | 4.0 [2.3, 5.8] |
| replaced - added | 0.5 [-2.9, 3.9] | 27 / 25 | 0.1 [-1.5, 1.8] |
| free vector - plain | 5.8 [2.5, 9.1] | 37 / 13 | 12.7 [10.4, 15.1] |
| free vector - all six | 5.8 [2.3, 9.4] | 40 / 17 | 9.7 [7.6, 11.8] |
| free vector - replaced | 11.1 [7.6, 14.8] | 53 / 7 | 13.6 [11.2, 16.0] |
| free vector - added | 11.6 [8.1, 15.3] | 56 / 8 | 13.7 [11.4, 16.2] |

**Seed noise (measured on finished pairs).**
- Ten pairs of seeds in the base setting (NEO, all six, six vectors, code after code, replaced practice, practice first, 22 kinds, one vector twice, no NEO): one run's score has a standard deviation of 1.7 points between seeds. Six seeds of the model without NEO in the best setting: 1.1.
- Two seeds of one model change 47 of 400 tasks on average (base). A plain against a practised run changes 47 to 56, hardly more. What differs is the direction: about 37 lost against 14 won.
- Two against two, -5.6 is 3.3 standard deviations (p about 0.008). One pair alone, 2.2 to 2.4 (p about 0.05).

**Three reasons to trust the size less than the sign.**
- In the base setting seed 42 beats seed 43 in all seven kinds of model without practice, by 2.7 points on average [1.4, 4.1], and not in the three with practice (-0.6). If seed 42 is also a lucky seed for plain runs here, up to about 2.7 of the 5.6 points could be luck. Against this: among the six seeds without NEO in the best setting, seed 42 is the lowest.
- If the 80 views are drawn again from each question's own 80, the gap shrinks to -4.2 [-6.3, -2.3]. Plain NEO alone against practised: -3.8 [-6.2, -1.4].
- In one view the practised runs are only 1 point below plain NEO, but 4 below all six.

**The slower learning is real (read from the logs, mean of five epochs).** Exact training answers up to epoch 100: plain 25.2, replaced 17.7 and with seed 43 16.8, added 20.7 on the ordinary questions alone. Two seeds differ by about 0.6, practice costs 4 to 6. At the end: 69.9, 61.4, 67.1. The figures for replaced include its practice questions.

**Lost by both, won by both.** The chance number keeps every task's count of right runs and every run's score, and shuffles the rest.

| | seen (counted) | chance |
|---|---|---|
| won by both plain, lost by both practised | 10 | 12.0 [8, 16] |
| won by both practised, lost by both plain | 3 | 1.7 [0, 4] |

A sharper test: the correlation over tasks of two changes that share no run. (replaced - plain) with (added - all six): -0.06 [-0.24, 0.13]. (replaced - all six) with (added - plain): 0.01 [-0.15, 0.17]. Zero means that each run loses its own tasks.

The ten: 2072aba6, 4364c1c4, 4e45f183, 8e2edd66, 90347967, bf32578f, d017b73f, d931c21c, ecaa0ec1, f9a67cb5. The free vector solves seven of them. The three won: 4b6b68e5, e1d2900e, f0afb749. Drawings with the wrong answers: `lost1.png`, `lost2.png`, `won.png`.

## 2. What do the lost tasks have in common?

Both plain runs solve 246 tasks; the practised ones keep 210 and lose 36 (one or both). 22 features from the demonstrations, three tests each = **66 comparisons**. 3.3 would fall below 0.05 by chance, 11 did; several are the same thing (size). The bar for 66 comparisons is 0.0008.

| feature | lost (36) | kept (210) | p |
|---|---|---|---|
| tokens of demonstrations and question, median | 1,201 | 1,195 | 0.59 |
| cells of the largest grid, median | 179 | 224 | 0.38 |
| input and output sizes agree | 69% | 63% | 0.58 |
| a new colour in the output | 31% | 27% | 0.68 |
| demonstrations, median | 3 | 3 | 0.94 |
| colours in a pair, median | 3.9 | 4.0 | 0.002 |
| one of 7,004 hand-written operations explains it | 1 task | 31 tasks | 0.06 |
| such an operation, then a practised turn or exchange | 0 tasks | 17 tasks | 0.14 |
| any sign of a turn, flip, mirror or exchange of the whole grid | 11% | 20% | 0.25 |

- No feature separates lost from kept beyond the bar. No evaluation task is a bare turn, flip or exchange, so "the rule is a practised operation" cannot be tested.
- **What does separate them is how sure the plain runs were**: 25% right views on the lost tasks, 72% on the kept ones. Any second run would lose unsure tasks first, so this says where the loss falls, not why.
- **One feature passes the bar, in one view only: small inputs** (p = 0.0001). Change in one view by size of the input: smallest third -5.4 points, middle -1.3, largest -0.3. Four seeds of one model never gave a relation this strong (45 ways, largest 0.15 against 0.20). In two answers it is weaker (-7.3, -6.9, -2.6; p = 0.06), and the base setting does not show it. The practice uses small grids, so small tasks may be the ones disturbed. That is a guess.
- **Added after looking at the ten: tasks where one thing in the picture turns, not the whole picture.** Ten tasks show it in every demonstration; change -35 points [-60, -10]. Two of them gave me the idea; the other eight lose 18.8 [-37.5, -6.3]. Few tasks and a late question, so a hint only.

## 3. What do the wrong answers look like?

**Do the practised operations leak in? Slightly.** Share of all 80 views, % (measured):

| the wrong answer is | plain | all six | replaced | added | practised less plain |
|---|---|---|---|---|---|
| the right answer turned or flipped | 1.49 | 1.50 | 1.54 | 1.39 | -0.03 [-0.25, 0.20] |
| the right answer with two colours exchanged | 2.66 | 2.69 | 2.55 | 2.44 | -0.18 [-0.58, 0.19] |
| the question's input turned or flipped | 0.03 | 0.00 | 0.16 | 0.16 | 0.14 [0.00, 0.41] |
| the input with two colours exchanged | 0.05 | 0.13 | 0.22 | 0.13 | 0.09 [0.01, 0.19] |
| a demonstration's output turned or flipped | 0.63 | 0.53 | 0.61 | 0.73 | 0.09 [0.02, 0.19] |
| control: the right answer pushed by one cell | 0.31 | 0.28 | 0.29 | 0.31 | 0.01 [-0.04, 0.05] |
| all wrong answers | 59.2 | 56.3 | 60.1 | 60.2 | 2.4 |

- **Example 90347967.** Right: turn the coloured figure half round about the grey cell, which stays put. The practised models turn the whole picture instead: 47 and 36 of 80 views, against 4 and 1 in the plain runs. Right views fall from 10 and 17 to 1 and 0. This task is lost in the base setting too.
- **Example 4364c1c4.** Right: slide the upper half of each figure left, the lower half right. *Replaced* flips things upside down in 34 of 80 views, *added* in 8, the plain runs never.
- Among the questions lost against both plain runs, an answer of such a kind was handed in for 7 of 23 (*replaced*) and 5 of 24 (*added*). Taking all such answers out of every run closes 0.3 points of the gap [-0.2, 0.9]. Counting them all as right closes 2.0 [0.4, 3.8]. So leaks explain at most about a third, more likely almost nothing.
- Otherwise the two answers handed in look like ordinary near misses: 85 of 92 have the right size, 24 have at most 5% of the cells wrong.

**Outvoted or not produced? Both, about half and half.** The right answer appears somewhere in the 80 in 77.0 and 78.6% (plain) against 74.4 and 75.4% (practised), -2.9 [-5.1, -0.9].

| questions both plain runs win | *replaced* loses 23 | *added* loses 24 |
|---|---|---|
| right answer never produced | 7 | 7 |
| in place 3 to 5 | 7 | 9 |
| later | 9 | 8 |
| right views, there / in the plain runs (mean) | 3.3 / 18.5 | 3.4 / 18.2 |

- It is not that the wrong answers got stronger. If the plain run keeps its right votes and gets the practised runs' wrong ones, it scores 66.6 and 67.0 instead of 66.7. The other way round the practised runs stay at 62.6 and 62.2.
- Simplest description: questions with fewer than 4 right views of 80 are 122 and 121 in the plain runs, 140 and 138 in the practised ones. About 18 questions go from "sometimes right" to "practically never". A better vote cannot recover them.
- **More scattered? A little**: 22.4 different answers of 80 against 21.4 (difference 1.0 [0.3, 1.7]); on the 36 lost tasks 27.5 against 24.8 (2.8 [0.1, 5.3]). The free vector has 15.9.

## 4. The base setting, where practice helps a little

| practised less plain (measured) | two answers | one view |
|---|---|---|
| NEO, replaced (2 against 2 seeds) | 2.6 [0.0, 5.3] | 0.8 [-0.5, 2.1] |
| all six, replaced (1 against 2) | -1.2 [-4.2, 1.8] | -0.3 [-1.6, 1.1] |
| all six, 22 kinds (2 against 2) | 0.8 [-1.8, 3.4] | 1.7 [0.3, 3.1] |
| six vectors, replaced (1 against 2) | 4.6 [1.6, 7.6] | 0.6 [-0.7, 2.0] |
| mean of these four | 1.7 [0.0, 3.5] | 0.7 [-0.2, 1.6] |
| NEO, practice first (2 against 2) | -0.2 [-2.6, 2.2] | -1.4 [-2.5, -0.2] |

- The gain with a codebook is small and uncertain. With seed 42 alone it is 0.9 (NEO) and -0.4 (22 kinds); with seed 43 alone 4.4 and 2.0.
- **Here practice does move the same tasks in every run.** Changes that share no run correlate at 0.15 to 0.39 (NEO seed 42 with seed 43: 0.25 [0.08, 0.39]). In the best setting the same measure is about 0.
- Gained: 0b17323b (continue a diagonal of dots), 358ba94e (cut out the odd figure), 6f473927 (add a mirror image in another colour), 18419cfa (complete a figure by its mirror image). Lost: a57f2f04, d492a647, 759f3fd3 (continue a pattern). Pictures: `base_up.png`, `base_down.png`. That mirrors gain and patterns lose is my impression from 18 pictures, not a count; none of 44 comparisons with the features fell below 0.05.
- Wrong answers in base: turned right answers rise from 1.08 to 1.32% of the views (0.25 [0.07, 0.46]), wrongly turned things from 0.72 to 1.05% (0.33 [0.12, 0.58]). The leak is real there, and small. The gain is fewer near misses (up to 5% of the cells wrong: -1.0 [-1.7, -0.3]).
- **Are the tasks gained in base those lost in best? No clear link.** Correlation over 400 tasks -0.03 (two answers, p = 0.52) and 0.07 (one view, p = 0.16). Of 22 tasks gained in base, 6 are among the 50 lost in best, chance 2.8. Of 13 lost in base, 4 are, chance 1.6. Undecided tasks move everywhere.

## What I take from it (interpretation, not measured)

The practised runs learn the tasks' own rules less firmly, and what drops out is what was barely held, a different set in each run. This fits the lower training fit better than it fits "the practised operation takes over". Adding practice beside the unchanged questions did not cure it, so losing questions cannot be the whole reason.

## Failures and what was not checked

- No practised run of the best setting has a finished second seed. `neo_on_arc_rearc_spliced_off_s43` was stopped at epoch 131 and plain seed 43 was at about epoch 50 at 18:10. When plain seed 43 ends, redo section 1 first: `part1.py` with the run added.
- I did not evaluate earlier checkpoints, so I cannot say at which epoch the loss appears.
- The seed noise mostly comes from the base setting and from models without NEO; I assume it carries over. The t test behind "1 in 100" treats runs as independent draws, and the shared seed 42 breaks that.
- The stored files do not say which view gave which answer. I cannot tell whether turned answers come from turned views.
- "Contains a turn or mirror" is found by program on whole grids and touching things. It misses loose descriptions such as bf32578f, which completes a half outline.
- The best setting filters its votes by rules read off the demonstrations, the base setting does not. My own count of the votes gives 66.7, 67.4, 62.3, 61.6 and 73.0 against the official 67.5, 67.5, 62.1, 61.6 and 73.25; ties are the likely reason. Tables of scores use the official answers.
- Sections marked "added after looking", the redrawn views, the leak counts and the correlations of changes were thought of after the first tables.
- The stored answers are not under `runs_mdlarc` but in `/data/minjun_dev/toy-NEO/arc/external/mdl_work/<run>/runs/*/evals/final/candidates.json.gz`.

Scripts and full tables in this folder: `part1`, `part1b` (seeds), `votes`, `part2` (features), `part3` (wrong answers), `part4` (base), `part5` to `part8` (later checks), `things` (turned things), `rules` (hand-written operations), each `.py` with a `.txt` (`rules.json` for the last).
