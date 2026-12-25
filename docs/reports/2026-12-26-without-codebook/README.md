# NEO without a codebook, measured with NEO's tools

25 December 2026. Runs:

- **NEO**: `neo_on_arc_base_spliced_off_bank_all6_s42`
- **no codebook**: `neo_on_arc_base_spliced_off_bank_all6_vectors_s42`. The same data, practice and seed; the six vectors go to the executor as they are, no entry of a codebook is chosen.
- **no practice**: `neo_on_arc_base_spliced_off_all6_s42` (only for the score)

Every number says how it was got: *measured* (the model was run here), *counted* (from saved files), *read* (from older reports). Intervals are 95 %, by drawing the tasks again 10,000 times. One seed of each run, so no interval covers the difference between two trainings.

## 1. The marks

The marks are those of section 15 of the design text, written before the training. They were not changed.

| question | NEO | no codebook | difference | by the mark |
|---|---|---|---|---|
| 1. The 22 practised kinds with one fixed program (% of new grids; 859 questions, 312 tasks, the same for both) | 82.5 [79.6, 85.4] | **84.2** [81.3, 86.9] | +1.6 [-0.4, 3.7] | **no share of the codebook** |
| 2. Training tasks written as a list of two or more operations, strict count | 6 | **5** | -1 [-4, 2] | **no share** (the mark is "5 or more", so exactly at its edge) |
| 3. A never-met operation joined to a rule, on grids where the rule alone is right (%) | 77.7 [66.3, 87.1] (206 grids) | **65.8** [53.8, 76.3] (243 grids) | -11.8 [-21.5, -2.4] | **the codebook has a share** |

The numbers without a codebook were measured here. NEO's three are the old ones: question 1 came out the same again in full, questions 2 and 3 were checked again in part (section 2). The interval of question 2 was not part of the mark: 400 tasks drawn again with the lists as they were found.

**One of three questions shows a share: the third.** Where it comes from (section 4): not from carrying out the operation and not from joining it to a rule, but from *finding* the library without names. With a library made from 24 readings of an operation in place of 8, for both runs, the difference is **-2.4 [-10.4, 5.8]**. That control was decided after the marks had been seen, so it explains the mark and does not replace it.

### What the paper may write

- Not allowed by the marks: "practice makes the sharing and the codebook only turns it into readable names". The design text allows this sentence only if all three questions show no share.
- Also not allowed: "the codebook makes the tasks share operations". Questions 1 and 2 show no share.
- Allowed: **"Practice makes the sharing. A model without a codebook carries out the practised kinds with one fixed program as often as NEO (84.2 and 82.5 %) and writes about as many tasks as lists of shared operations (5 and 6). The codebook gives the operations readable names, and it makes them easier to find without names: with a library from 8 readings an operation the model without a codebook solved 11.8 points fewer grids where an unseen operation was joined to a rule [2.4, 21.5]; with 24 readings, a control added afterwards, the difference was 2.4 points [-5.8, 10.4]."** "Practice makes the sharing" rests on the earlier comparison with the model without practice (read, not measured here); what is new is that it holds without a codebook too.
- With it belongs: one seed each, and the price of the names, 5.25 points of the score [1.75, 8.75] (section 6).

## 2. Do the changed tools measure the same thing?

All measured.

**A program handed back as numbers acts as the vectors did.** Every vector read gets the next number of a growing table that takes the place of `e.codes`; a vector that is there already, bit by bit, keeps its number. On 380 pairs a run:

| | no codebook | NEO |
|---|---|---|
| row of the table equals the vector, bit by bit | 380 of 380 | 380 of 380 |
| "right or not" the same | 380 of 380 | 380 of 380 |
| written grid the same | 380 of 380 | 380 of 380 |
| greatest difference of the log likelihood; for comparison, the same numbers asked twice | 0.00015; 0.00009 | 0.00037; 0.00012 |
| the same answers as when the network reads the pair itself | 379 of 380 | 380 of 380 |
| control: right with another pair's program | 0 (105 with their own) | 1 (84 with their own) |

After saving and loading the table: greatest difference 0.00015 in both runs. The table lies beside each library (`library_bank-<run>.vectors.npy`).

**NEO's old numbers come again with the changed tools.**

| tool | how much of it | result |
|---|---|---|
| measure_operations.py 40 | all | 123 of 123 old numbers identical |
| library_bank.py 8 60 | all | library identical byte by byte (365 programs), all counts identical |
| write_lists.py ceiling | all | all 182 counts and all 3,471 values of the single lists identical |
| one_new_step.py | all 2,182 questions straight, told and for the rule alone; 40 searched | 11,506 of 11,506 grids the same right or wrong each way; the searched 220 of 220 |
| names.py | all | 33 of 38 programs with one clear name, as before |

`write_lists.py` over all 400 tasks was not run again for NEO: the short check on 60 tasks had to be stopped (section 7). Its ceiling run goes through the same search and came out identical, list by list.

## 3. What had to be decided to compare vectors fairly

1. **Length.** Every vector has length 1 in both runs (measured: 0.9999998 to 1.0000001), because the program is normalised in both. So dot product, cosine and distance give the same order and no run gains by long vectors.
2. **"Looks most like".** One function compares programs everywhere: dot product of the six vectors behind each other. I also tried what the executor reads (the six vectors through their matrices, summed). It changes nothing: a right library program is among the 4 nearest for 87.2 % of pairs one way and 86.1 % the other (NEO 94.5 and 93.2 %). So the lists were made one way only.
3. **Size of the search.** The library takes 60 candidates a pair. NEO's 3,428 readings are 1,960 different programs, the vectors' are 3,428, so 60 is a smaller part. With 105 candidates (the same part) the library without a codebook was not better but worse: 14 of 44 colour exchanges found in place of 24. The marks use 60, NEO's setting.
4. **The fixed program** is one reading, never a mean: of up to 8 readings the one right on most of these 8 pairs; ties go to the first (NEO: the commonest). With ties by likeness: 83.2 and 84.7 % (+1.5 [-0.4, 3.5]). With the mean of the readings: 78.6 and 79.5 %.
5. **The same program in two tasks.** The strict count takes programs that do the same as one, so spellings do not matter there. The first way of counting is below. Numbers that need equal spelling (one-piece programs shared between tasks: NEO 11, no codebook 0) mean nothing without a codebook and are not used.
6. **Grids of question 3.** Each run is asked where its own rule alone is right, so the grids differ. On the 149 grids both were asked on: 83.2 and 72.5 %, -10.7 [-22.1, -2.0]. The same answer.

## 4. Why question 3 differs

All measured; decided after the marks had been seen.

- **Told the operation, both runs do it equally well**: 97.6 and 97.9 % (+0.4 [-1.4, 2.3]). Straight, without a list, both fail: 6.8 and 6.6 %.
- **The loss follows the library.** By kind: exchanges 94.5 against 74.1 % (-20.4 [-38.9, -3.9]); turning by 180 degrees and mirrorings 89.2 against 75.3 (-13.9 [-28.6, 0.9]); the bank's operations 48.5 against 45.2 (-3.3 [-18.0, 10.3]). NEO's library holds 43 of 44 exchanges, the other 24.
- **Why the exchanges are missing.** If a grid holds only one of the two colours, a program that paints that colour gives the same answer as the exchange. All 279 such pairs are explained by some library program; of the 73 pairs that show both colours only 54.8 % are (NEO 95.9 %). The likely reason, not tested by itself: the vectors of operations of one sort lie nearer each other (section 5), so the search for a library program meets the painting programs first; for NEO the nearest program is a right one for 97.1 % of the exchange pairs, without a codebook for 49.8 %.
- **Control: 24 readings an operation in place of 8, for both runs, still without names.**

| | NEO, 8 readings | no codebook, 8 | NEO, 24 | no codebook, 24 |
|---|---|---|---|---|
| programs in the library | 365 | 398 | 451 | 514 |
| of 44 exchanges, with a program | 43 | 24 | 44 | 44 |
| of 379 bank operations, with a program | 293 | 357 | 336 | 365 |
| of 430 operations, with exactly one program | 328 | 368 | 349 | 349 |
| **question 3, %** | 77.7 | 65.8 | 78.2 [66.9, 87.5] | 75.7 [64.4, 85.3] |
| on the grids both were asked on, % | 83.2 | 72.5 | 83.9 | 80.5 |

With 24 readings the difference is -2.4 [-10.4, 5.8], on the common grids -3.4 [-11.5, 3.6]. The run without a codebook gains 9.9 points [3.8, 17.7], NEO 0.5 [0.0, 1.7]; that it gains more is outside chance (9.4 [3.3, 17.3]). Exchanges then: 94.5 and 97.6 %. What is left lies in the 180-degree turn and the mirrorings (-11.9 [-27.5, 5.1]) and is not decided. A loss of up to 10 points is still possible.

## 5. The other numbers

**Operations** (measured, % right with one fixed program):

| | NEO | no codebook | difference |
|---|---|---|---|
| colour exchanges | 100 | 100 | 0 |
| turn by 180 degrees, mirrorings | 99.2 | 100 | +0.8 [0.0, 1.9] |
| **turns left and right, diagonal mirrorings** | **48.3** | **20.4** | **-27.9 [-33.3, -22.3]** |
| new combinations of practised parts | 2.8 | 4.7 | +1.8 [0.2, 3.6] |
| kinds held out | 18.0 | 15.0 | -3.0 [-8.2, 2.1] |

The four turns are no part of a mark, and NEO is clearly better on them. In question 3 they were left out from the start (26.0 against 5.5 %). Whether this is the codebook or the training cannot be said with one seed.

**Lists** (measured, counted over 400 training tasks; "right": right on 4 of 8 new grids):

| | accepted | right | with an operation another task uses | both |
|---|---|---|---|---|
| two or more, strict: NEO | 9 | 6 | 6 | **6** |
| two or more, strict: no codebook | 12 | 10 | 6 | **5** |
| two or more, first way of counting: NEO | 12 | 8 | 7 | 6 |
| two or more, first way of counting: no codebook | 19 | 14 | 13 | 9 |
| all lists: NEO | 43 | 35 | 21 | 17 |
| all lists: no codebook | 44 | 37 | 23 | 18 |
| only the rule told (ceiling), strict: NEO | 10 | 7 | 5 | 4 |
| only the rule told (ceiling), strict: no codebook | 7 | 6 | 5 | 5 |

- Four tasks are in both strict counts: 28bf18c6, 7468f01a, 90c28cc7, f25fbde4. No codebook adds a740d043, NEO adds 7b6016b9 and a79310a0. In both runs one crop program carries them: NEO's stands in the lists of five tasks, the other in six.
- The count is small. Drawn again over tasks, NEO itself would give fewer than 5 in 28 % of draws, the run without a codebook in 44 %. The mark says "no share", but it could hardly have said more.
- The lists were not made with the 24-reading library: that run was stopped after 130 of 400 tasks and left no result (section 7). Whether more readings change the count of 5 is open.
- Names given afterwards: 37 library programs stand in accepted lists without a codebook, 33 of them give the answer of one hand-written operation on 90 % or more of the grids (NEO: 33 of 38).

**How alike are two readings of one operation?** (measured on 3,428 readings of 431 operations; no mark, because a codebook must win here)

| | NEO, codes | NEO, before the codebook | no codebook |
|---|---|---|---|
| cosine, two readings of one operation, mean | 0.844 | 0.893 | 0.829 |
| two different operations | 0.169 | 0.119 | 0.322 |
| two operations of one kind | 0.377 | 0.294 | **0.696** |
| the most alike other reading is of the same operation, bank | 81.6 % [79.4, 83.5] | 88.8 % [86.6, 90.6] | 75.0 % [71.8, 77.7] |
| the same, exchanges | 100 % | 100 % | 94.2 % |
| one reading run on the other pairs of its operation, right, bank | 87.7 % [85.6, 89.4] | not measured | 91.2 % [89.4, 92.6] |
| operations of the bank that one program is enough for | 377 of 379 | not measured | 378 of 379 |

So an operation does not fall apart into more programs without a codebook: one reading does the work of the others at least as well. What changes is the space between operations. NEO keeps operations of one kind far apart, already before the codebook picks an entry; without a codebook they lie close together. That is probably why a search by likeness is easier with a codebook. Two NEO readings of one operation have exactly the same six codes in 30.6 % of cases, and an operation is written with 4.7 different programs on average over 8 readings; these two figures have no counterpart for vectors.

## 6. The price of the names

**Score** (400 evaluation tasks, scored from the answers already handed in, with `scripts/arc/mdl_paired.py`; `results/scores-names.json`):

| | score | |
|---|---|---|
| NEO | 56.12 | |
| no codebook | 61.38 | NEO less this: **-5.25 [-8.75, -1.75]** |
| no practice | 54.50 | no codebook less this: +6.88 [3.38, 10.62]; NEO less this: +1.62 [-1.88, 5.12] |

No codebook is better on 41 tasks, NEO on 17, 342 are equal (counted).

**Which rules lose** (measured on 8 new grids of each of the 400 training tasks, written by the model; the number of colours a rule names is read from the earlier cost study, the background not counted):

| the rule names | tasks | NEO | no codebook | lost by the names | share of the loss |
|---|---|---|---|---|---|
| all | 400 | 26.0 | 29.3 | 3.4 [1.7, 5.1] | 100 % |
| no colour | 232 | 28.1 | 30.7 | 2.6 [0.4, 4.7] | 44 % |
| one colour | 106 | 28.5 | 33.5 | 5.0 [1.2, 8.8] | 39 % |
| two | 37 | 17.2 | 21.3 | 4.1 [-1.0, 9.5] | 11 % |
| three or more | 25 | 8.5 | 11.5 | 3.0 [-2.0, 10.0] | 6 % |
| one colour, new in the output | 81 | 29.9 | 37.2 | 7.3 [3.1, 11.6] | 44 % |

The loss is spread over all groups. Rules that name a colour lose 1.9 points more than those that name none, and that can be chance [-1.7, 5.4]. The clearest loss is where the rule brings in one new colour (4.9 points more than all other tasks [0.2, 9.7]; one of several groups looked at, so weak). Naming several colours is not what the names cost here.

## 7. What went wrong, and what to keep in mind

1. **One seed.** Nothing here tells the codebook apart from the luck of one training. That holds most for the four turns and for question 2.
2. **Question 2 stands on its edge**: 5 is the smallest number that counts as "no share".
3. **The control of section 4 was chosen after the marks had been seen.** Its result is an explanation, not a mark. To make it a mark it would have to be fixed in advance and run with another seed.
4. **Evaluation answers.** The task says that evaluation test outputs are never read. `mdl_paired.py`, which the task also asks for, opens the solutions file to score the answers already handed in. Nothing was chosen or tuned by it, and no other step read them.
5. `library_bank.py` stopped twice at the very end on a number type when writing the extra count file; the libraries were already saved. The counts were made again; the line "pairs explained" in the two count files was copied from the printed output of the first run.
6. The first start of the control for question 3 was stopped after 80 of 288 questions to save time. It was started again for the questions of the mark only (90 of them, the same as in the full run).
7. `compare.py` stopped once on a sort of question that the control had not asked; corrected, the numbers it had printed are unchanged.
8. The queue of jobs failed to start once (missing permission), and its order was changed by hand. No effect on numbers.
9. The turns of question 3 are left out by the mark; with them the difference is -12.3 [-20.9, -3.6].
10. **The list control and the short check of NEO's lists did not finish.** A training of about 60 GB started on GPU 3 while the list control was running. A guard I had set stopped my run when less than 6 GiB stayed free, and then the short check too. For at most a few seconds the free memory was 5,840 MiB and 6,138 MiB, a little under the 6 GiB I was told to leave. The training was still running when I last looked; my runs shared the GPU with it for about 35 minutes and will have slowed it.
11. The libraries with one program an operation, found by name (`told`), were made (431 operations; right on all pairs of its operation: 418 without a codebook, 415 for NEO), but question 3 was not asked with them.

## 8. Files

- `lists/`: the changed copy of `scripts/arc/lists`. Changed: `trained.py` (the table), `library.py`, `library_bank.py`, `measure_operations.py`, `write_lists.py`, `one_new_step.py`, `names.py`, `run.sh`. New: `alike.py` (likeness), `cover.py` (which library program explains which pair), `told_library.py`.
- `results/`: what belongs in the repository (new numbers of NEO are in `results/neo/`). The three marks: `operations-*.json`, `lists-*-all.json`, `one_new_step-*.json`; both runs side by side: `compare-ops.json`, `compare-step.json`, `compare-step-pairs24.json`, `more-readings.json`; `alike-*.json`, `cover-*.json`, `colours-named.json`, `scores-names.json`; the control in `results/pairs24/`.
- `again/`: NEO measured again with the changed tools.
- `work/PLAN.txt`: what was decided before measuring, and what was added afterwards.
