# What the training data holds, and what success on new tasks goes with

24 December. CPU only, nothing trained, nothing written outside this folder. [M] measured here, [R] read from the project's files, [G] guess.
Per-task rows: `rows.json` (907 known tasks, 11,298 BARC tasks, 594 held-out rows).

## Answer

1. **Success falls with depth and with grid size, each on its own.** Program twice as long: -9.7 points [-12.8, -6.4]. Grids twice as large: -5.4 [-9.4, -1.3]. Shortest and smallest third 66% reached, longest and largest third 16%. [M]
2. **Shared operations and partners also go with success, but they are one and the same number here** (rank correlation 0.89). Either one alone is worth about +0.3 log-odds a standard deviation; together neither can be told from zero. [M]
3. **The clearest effect of the known tasks is the whole rule, not its parts.** When exactly one other ARC program solves the held-out task, having had that task in training gives +33 points [+11, +56]. Which one was in training was drawn at random, so this is close to a real experiment (55 rows, 36 tasks; chance level 0.5%). For tasks without such a twin, no measure of shared parts beats chance (best of seven: 14.5%). [M]
4. **What is short**, most certain first:
   - Pairs a task, in the base setting: median 4. [M] The effect was shown by earlier controlled runs, not here. [R]
   - Combinations: 1,793 of 8,649 possible links between two operations occur, and 46% of these in one task only. [M] That more of them would help is likely, not shown. [G]
   - Short, clean practice: 13 of 400 programs are one step. 35 of 93 operations have no program under 6 steps. [M] No sign in these runs that this costs success. [M]
   - NOT short by count: deep tasks (159 of 400 over 30 calls) and names of operations (none of the 93 occurs in one task only). [M]
   - Domain: tasks whose output is a NEW SMALLER GRID put together from the input. 12% reached against 45% for the rest; -28 points [-38, -17] after depth, grid size and demonstrations. 43 of 400 ARC tasks are of this kind, 4.3% of BARC. [M] Few tasks is not the proven reason: about 53 known tasks were of this kind. [M]

The model is Looped mdlARC WITHOUT the parts of NEO, 454 known tasks, no RE-ARC pairs. Nothing here was measured on codes.

## 1. The 400 hand-written programs [M]

`prog.py` reads them as text. "Calls" is the depth of `scripts/arc/mdl_depth.py`. "Steps on data" carries out the function building (compose, fork, lbind and so on) and counts what touches data. A "link" from A to B: the result of A reaches B with no other grid, cell or object operation between.

| depth | 10 / 25 / 50 / 75 / 90% | mean | max | at most 5 | 6 to 15 | 16 to 30 | 31 to 60 | over 60 |
|---|---|---|---|---|---|---|---|---|
| calls | 5 / 12 / 24 / 44 / 63 | 30.0 | 170 | 42 | 99 | 100 | 117 | 42 |
| steps on data | 4 / 9 / 16 / 30 / 43 | 20.9 | 148 | 57 | 138 | 114 | 80 | 11 |
| longest chain of calls | 4 / 6 / 10 / 16 / 22 | 11.6 | 35 | 78 | 216 | 101 | 5 | 0 |

| what is counted | kinds | tasks a kind, 10 / 50 / 90% | in ONE task only | tasks with one of their own | next use is a kind never met |
|---|---|---|---|---|---|
| functions of the language | 159 | 5 / 28 / 119 | 0 | 0% | 0% |
| of these on grids, cells, objects | 93 | 5 / 21 / 105 | 0 | 0% | 0% |
| operation with the kinds of its arguments | 826 | 1 / 3 / 22 | 299 (36%) | 34% | 4.1% |
| operation with its constants (colour, direction) | 1,222 | 1 / 2 / 16 | 557 (46%) | 52% | 7.3% |
| links between two of the 93 | 1,793 | 1 / 2 / 7 | 833 (46%) | 52% | 13.7% |
| sets of the 93 (one a task) | 377 | 1 / 1 / 1 | 359 (95%) | 90% | 90% |

Partners of the 93: median 29, 10% to 90% 9 to 57; 82 have 10 or more. Partners follow the number of tasks (0.90). 75 operations have at least 10 tasks and 5 partners.
In under 10 tasks: bordering 9, hperiod 8, compress 8, adjacent 8, hmatching 7, portrait 7, hupscale 7, ineighbors 5, downscale 5, vupscale 5, switch 5, vmatching 5, square 4, vperiod 3, move 3, position 3, centerofmass 2, underpaint 2.
Clean practice: one step 13 programs, two 9, three 9. Only 7 of the 93 have three programs of at most three steps. Without a program under 6 steps: mostly the places of objects (leftmost, lowermost, corners, normalize, hline, manhattan).

| domain | functions | tasks that use it % | in under 10 tasks | kinds with arguments / in one task only | next use never met % | median partners | needed by held-out tasks and in no known program % | its links, the same % |
|---|---|---|---|---|---|---|---|---|
| turn, mirror | 7 | 30.5 | 0 | 30 / 3 | 1.3 | 35 | 4.1 | 32 |
| cut, join, scale grids | 17 | 49.8 | 4 | 56 / 20 | 6.0 | 15 | 11.3 | 29 |
| colour | 12 | 75.5 | 1 | 50 / 6 | 0.8 | 34 | 2.4 | 17 |
| find objects | 8 | 74.8 | 0 | 32 / 9 | 1.7 | 42.5 | 3.0 | 18 |
| measure objects | 24 | 68.2 | 8 | 61 / 18 | 2.7 | 18 | 3.2 | 35 |
| paint | 5 | 75.5 | 1 | 22 / 7 | 1.7 | 22 | 2.2 | 13 |
| build shapes, lines | 13 | 48.8 | 1 | 38 / 8 | 2.7 | 21 | 7.9 | 36 |
| move | 4 | 34.8 | 1 | 17 / 6 | 3.1 | 26.5 | 2.2 | 12 |
| periods, patterns | 3 | 7.8 | 2 | 9 / 3 | 11.1 | 9 | 25.6 (39 uses) | 24 |
| numbers, logic | 25 | 74.2 | 4 | 120 / 43 | 3.8 | 28 | 5.7 | |
| choose by a property | 15 | 79.0 | 1 | 120 / 40 | 3.3 | 53 | 5.2 | |

Partners in this table count numbers and choices too. All held-out tasks: 6.4% of the operations with arguments and 24% of the links they use are in no known program.

## 2. The other known tasks, and BARC [M]

Base setting: 1,307 tasks = 400 ARC-1 training + 347 ARC-2 (233 training, 114 public evaluation of ARC-2) + 160 ConceptARC + 400 evaluation (demonstrations only, 1,363 pairs; counted, not looked at).

What can be read about the rules:
- ARC-2 (347): nothing but the grids. No program, no name. 2 are solved on all pairs by an ARC-1 program, none is one of the 266 single operations.
- ConceptARC (160): the concept group, 16 groups of 10 (AboveBelow, Center, CleanUp, ...). 7 are solved by an ARC-1 program.
- BARC (11,298 usable): Python code and concept words by language models. Its length (median 11 statements, 3 loops or branches) CANNOT be compared with calls of RE-ARC.

One ruler for all, from the grids alone:

| | ARC-1 training | ARC-2 | ConceptARC | BARC |
|---|---|---|---|---|
| tasks | 400 | 347 | 160 | 11,298 |
| solved pairs a task, 10 / 50 / 90% | 3 / 4 / 5 | 3 / 4 / 5 | 5 / 6 / 7 | 15 / 30 / 46 (5 were used) |
| tokens a pair, 10 / 50 / 90% | 48 / 220 / 598 | 144 / 441 / 1,110 | 97 / 220 / 387 | 86 / 220 / 575 |
| rule is one of the 266 operations % | 9.2 | 0 | 0.6 | 12.1 |
| same size, only background cells are written % | 31.2 | 17.0 | 21.2 | 16.9 |
| same size, things and background both change % | 19.5 | 37.5 | 21.9 | 40.9 |
| same size, only things change colour % | 6.8 | 6.3 | 5.0 | 15.8 |
| same size, the same cells in other places % | 6.2 | 10.4 | 13.1 | 6.2 |
| same size, cells only cleared % | 1.8 | 1.2 | 13.1 | 3.3 |
| **smaller, not a piece of the input %** | 10.8 | 15.9 | 8.1 | **4.3** |
| **answer of at most 9 cells %** | 10.8 | 2.0 | 11.2 | **1.8** |
| a piece of the input % | 3.8 | 0.6 | 4.4 | 1.2 |
| larger % | 9.0 | 4.0 | 1.9 | 7.1 |

BARC is many colour and drawing tasks of the same grid size. It is thin where ARC asks for a small new grid. By words and calls BARC tasks choose by a property 17% (RE-ARC 79%), measure objects 38% (68%), move 13% (35%); two languages, so only the order can be trusted.

## 3. How often things are seen in a run [M, from the schedule of the running code]

| | base setting, 330 epochs | best setting, RE-ARC tasks |
|---|---|---|
| different pairs a task | 4 (10 to 90%: 3 to 5) | about 1,004 |
| questions a task | 1,320 (990 to 1,650) | 3,300 |
| a pair is the question | 330 times | 3.3 times |
| a pair is a demonstration | 825 times (4 pairs a task) | about 10 times |

A link that one task holds is seen in about 1,320 questions, all from 4 pairs. 52% of the questions of ARC-1 training tasks belong to a task with a link of its own.

## 4. Success on held-out ARC training tasks

594 rows, 352 tasks, 3 seeds. The held-out lists follow from the seed and equal the saved ones. The right answer was reached (is among the candidates) in 41.6%, given in two in 30.3%. Support is counted over the known tasks with a program: 195, 202, 209 of the 454. Log-odds for one standard deviation; intervals draw tasks again. [M]

| | alone, reached | alone, given in two | together, reached | together, given in two |
|---|---|---|---|---|
| depth (log2 calls) | -0.69 [-0.96, -0.48] | -0.60 [-0.84, -0.39] | -0.67 [-0.95, -0.43] | -0.53 [-0.81, -0.31] |
| grid size (log2 tokens a pair) | -0.49 [-0.74, -0.28] | -0.55 [-0.81, -0.32] | -0.35 [-0.66, -0.07] | -0.45 [-0.76, -0.15] |
| known tasks that share its operations | +0.05 [-0.16, +0.29] | +0.04 [-0.17, +0.31] | +0.32 [-0.21, +0.86] | +0.27 [-0.23, +0.81] |
| partners of its operations | +0.01 [-0.19, +0.25] | +0.00 [-0.21, +0.27] | +0.01 [-0.52, +0.60] | +0.04 [-0.51, +0.63] |
| demonstrations shown | +0.07 [-0.14, +0.28] | +0.08 [-0.16, +0.29] | -0.03 [-0.30, +0.19] | -0.06 [-0.35, +0.17] |
| more than one test output | -0.05 [-0.40, +0.19] | -0.01 [-1.60, +0.22] | -0.15 [-0.44, +0.08] | -0.10 [-1.60, +0.11] |

Only one of the two support numbers in the fit: shared tasks +0.33 [+0.11, +0.59], or partners +0.30 [+0.07, +0.57]. In their place: links met +0.41 [+0.18, +0.69], likeness of the nearest known program +0.37 [+0.17, +0.63], operations never met +0.01 [-0.38, +0.28].

| reached % (rows) | small grids | middle | large |
|---|---|---|---|
| short programs | 66 (102) | 55 (74) | 52 (33) |
| middle | 46 (56) | 34 (58) | 34 (77) |
| long programs | 39 (41) | 31 (65) | 16 (88) |

By calls: 1 to 3 72%, 4 to 7 54%, 8 to 15 58%, 16 to 30 39%, 31 to 45 36%, 46 to 60 27%, over 60 13%.

**The part that is luck.** The known tasks were drawn at random, so support minus its mean over 1,000 other draws has nothing to do with how hard the task is. Points for one between-task standard deviation, the known tasks drawn again 1,000 times for the chance level:

| | reached | as good by chance | without tasks that have a twin | as good by chance |
|---|---|---|---|---|
| links met | +9.8 | 0.4% | +8.2 | 3.2% |
| three nearest programs, likeness | +7.2 | 1.4% | +3.4 | 16% |
| nearest program, likeness | +5.3 | 2.3% | +3.8 | 11% |
| tasks that share its operations | +12.1 | 16% | +17.1 | 11% |
| tasks that share its rarest operation | +6.8 | 13% | +7.8 | 8% |
| operations never met | -4.1 | 20% | -3.8 | 22% |
| operations met % | +1.2 | 28% | +0.5 | 37% |
| best of the seven | | 3.1% | | 14.5% |

With the share of the 80 views that are right as the measure, nothing passes (best of seven 35% and 54%). The test is weak for the number of shared tasks: chance alone moves it by 11 points.

**The whole rule.** Tasks solved on all pairs by the program of another ARC-1 task (55 of 400):

| | rows | reached % | given in two % |
|---|---|---|---|
| no other program solves it | 520 | 39 | 28 |
| another does, none of these tasks known | 29 | 41 | 31 |
| another does and was known | 45 | 71 | 62 |

**Domain**, difference in points between tasks with and without it:

| | rows | reached % | plain | after depth, grid size, demonstrations, tests |
|---|---|---|---|---|
| smaller, not a piece of the input | 57 | 12 | -32 [-42, -21] | -28 [-38, -17] |
| larger | 46 | 43 | +2 [-16, +19] | -18 [-35, -1] |
| same size, things and background both change | 114 | 49 | +9 [-5, +22] | +13 [+1, +26] |
| program measures objects | 405 | 33 | -27 [-37, -18] | -14 [-26, -0] |
| program turns or mirrors | 189 | 30 | -18 [-27, -7] | -13 [-22, -2] |
| program cuts, joins or scales | 288 | 38 | -7 [-17, +3] | -9 [-19, +0] |
| periods, patterns | 48 | 42 | +0 [-16, +17] | +18 [+4, +33] |

About 20 such differences and 39 single operations were looked at. Only the first row is far from chance. The rest are in `domains.txt`.

## 5. What is short: how sure

| candidate | evidence that it is short | evidence that more helps |
|---|---|---|
| pairs a task | 4 in the base setting [M]; base NEO has 88.0% of its training sequences right and 13.6% of new grids of the same tasks [R] | Controlled, older model, 100 tasks: 4 / 16 / 64 / all pairs give 2.0 / 23.8 / 60.4 / 75.8% on new inputs of the same tasks [R]. Unseen evaluation tasks, demonstrations only read: 26.12 to 42.38% with RE-ARC pairs AND grid scaling, two things changed [R] |
| tasks (rules) | twin known: +33 points [M] | Controlled: 113 / 227 / 454 / 907 tasks give 1.2 / 3.2 / 10.3 / 22.3% [R]. 2,721 BARC tasks: 22.25 to 33.0%, 10,000: 32.25% at equal updates, where neither had fitted its data [R] |
| combinations | 46% of links in one task, 24% of those needed are not known [M] | suggestive only (3.2% by chance without twins, one of seven looks) [M] |
| depth | no: 40% of programs are over 30 calls [M] | not tested. Deep tasks fail more, but the known set holds just as many of them |
| kinds of operations | no by name; 36% with argument kinds, yet only 6.4% of what held-out tasks need [M] | no sign [M] |
| single operations alone | 13 programs of one step [M] | no sign here [M]; in COGITAO, 0.0% on new pairs without them, 81.5% with [R] |

My reading [G]: this model gains from having seen the RULE, and gains little that can be shown from having seen its parts. That agrees with codes that are names of tasks. It speaks for many different rules made of few shared operations, with many pairs each, before deeper tasks.

## 6. What a controlled experiment would need

These are correlations, except the parts that rest on the random draw. In ARC, depth, grid size, rare operations and unmet links come together, and "shared by many" and "many partners" cannot be separated at all.

1. **Made tasks**, so that each factor is set apart. The library is there: 266 operations, `../../primitive/data/varied_rules.py`. Vary pairs a task (4, 64), steps (1 to 2, 3 to 4), partners an operation (2, 10 or more). Hold fixed: number of tasks, updates, tokens a sequence, how often each operation is used. The last one is what separates partners from frequency.
2. **The same test tasks for every arm**: known rule on new grids; known operations in a new combination of known length; longer; an operation never seen. Match grid size between lengths. Compare task by task.
3. **On ARC itself, choose the known tasks, do not draw them.** Three arms for the same held-out tasks: a twin known; its links known but no twin; neither. Same number of tasks. Random draws move shared support by only 0.14 log2 steps (chance 11 points for three runs); halving and doubling it by design would bring chance to about 2 points for the same three runs [G, from the spread].
4. **Domain**: add N new tasks that put together a smaller grid, against N other new tasks, at equal updates. Without the second arm more tasks and the right tasks are mixed up.
5. At least three seeds an arm. A 454-task run took about 2.1 hours on one GPU and its evaluation about 21 minutes [R].
6. Repeat with NEO: score whether a code keeps its meaning, not only accuracy.

## Confounds and limits

- The programs were written by one person for harder, made-up versions of the tasks, so they are longer than the original task needs. 9 of the 400 do not give all original outputs [R]. Another language would give other counts of "one task only".
- Over half of the known tasks have no program. Support from them is not seen, which weakens every support number.
- I looked at many measures. Only depth, grid size, the twin and the smaller-grid kind would survive a strict count of the looks.
- By chance the most alike program was known for 58% of the held-out rows instead of 50% (one in a thousand). I checked the code and other seeds; it is luck. The fits do not depend on the average.
- "Links met" is set to 100 for tasks without a link. With 3 links or more only (518 rows) it stays +0.35 [+0.14, +0.62].
- A task counts as reached only if every test output is among the candidates of 80 views.

## Checks done by hand

Programs 007bbfb7, 00d62c1b, 42a50994, a48eeaf7 (functions built three deep) read against the output of `prog.py`; all 400 followed without a gap. Depths equal the 594 in the report. `trace_memory.py` gives the numbers of the log (48.0%, 66.5%). Twelve known tasks against the visible kinds. Support of 007bbfb7 at seed 0 added up by hand (5.948). Reached or not, worked out again from the saved candidates, equals the report in all 594 rows.

## Commands

In this folder, `PY=/home/minjun_dev/toy-NEO/.venv/bin/python`, `OMP_NUM_THREADS=1`, at most 8 processes. Each prints what its `.txt` holds.

    T=/home/minjun_dev/toy-NEO/scripts/arc/trace_memory.py; D="--dsl /data/minjun_dev/toy-NEO/arc/re-arc --train /home/minjun_dev/toy-NEO/data/arc/rearc_train_30.npz --processes 8"
    $PY -B $T $D --out typed.json > typed.txt;  $PY -B $T $D --load-constants --out typed_const.json > typed_const.txt
    $PY -B check_prog.py 007bbfb7 00d62c1b 42a50994 a48eeaf7      # the program reader, by hand
    $PY -B count_rearc.py        # section 1: tasks_rearc.json, ops_rearc.json
    $PY -B kinds.py              # section 2: kinds.json
    $PY -B barc.py               # section 2: barc_rows.json
    $PY -B other_known.py        # which tasks another program solves
    $PY -B visits.py             # section 3
    $PY -B heldout.py            # rows_heldout.json
    $PY -B analyse.py            # section 4, fits and tables
    $PY -B luck.py; $PY -B luck_test.py; $PY -B luck_test_parts.py
    $PY -B whole.py; $PY -B practice.py; $PY -B domains.py; $PY -B more.py
    $PY -B final_counts.py       # effects in points, rows.json
