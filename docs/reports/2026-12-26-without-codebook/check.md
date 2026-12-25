# Check of "NEO without a codebook, measured with NEO's tools"

25 December 2026. Runs: **NEO s42** and **NEO s43** (`neo_on_arc_base_spliced_off_bank_all6_s42`, `_s43`), **no codebook** (`..._vectors_s42`). Every number says how it was got: *measured* here, *counted* from saved files here, or *read* from a report. Intervals are 95 %, tasks drawn again 10,000 times. They hold for the grids and tasks asked, not for another training.

## 1. Verdict

The numbers of the report are right. I reproduced all three marks. One conclusion does not hold: **that the codebook has a share in question 3.** The report calls NEO "one seed". A second NEO seed was measured with the same tools and stands in the design text since 18:35 KST, before the report was finished (22:38). Against that seed the same mark says "no share". It also says "no share" against NEO s42 itself when its library is drawn a second time (measured here).

| question | NEO s42 | NEO s43 | no codebook | no codebook less s42 | less s43 | what survives |
|---|---|---|---|---|---|---|
| 1. 22 practised kinds, one fixed program, % | 82.5 | 84.3 (read) | 84.2 | +1.7 [-0.3, 3.6] | -0.1 (no interval: s43's answers were not saved one by one) | no share |
| 2. tasks written as lists of two or more, strict | 6 | 7 | 5 | -1 | -2 | no share |
| 3. never-met operation joined to a rule, % | 77.7 | 72.7 | 65.8 | -11.8 [-21.4, -2.7]: share | **-6.8 [-17.6, 3.1]: no share** | **not decided** |

Question 3, more readings of the same comparison (counted from measured answers):

| no codebook less | points | the mark |
|---|---|---|
| NEO s42, as reported | -11.8 [-21.4, -2.7] | share |
| NEO s42, library drawn again (72.3) | -6.5 [-17.5, 4.5] | no share |
| NEO s43 | -6.8 [-17.6, 3.1] | no share |
| mean of the two seeds as reported | -9.3 [-18.8, -0.4] | not decided |
| mean over two library draws of each, NEO s42 only | -9.0 [-19.1, 0.6] | no share |
| the same with s43 added to NEO's side | -7.8 [-17.4, 1.2] | no share |

"Share" comes only with the one library of s42 that was reported (and with its larger version from 24 readings). The run without a codebook is lower in every pairing at the report's settings, by 5 to 13 points. So I do not write "no share" but "not decided".

## 2. Do the changed tools treat both models alike?

Yes, as far as I could find (code read line by line, then measured).

- **Same settings.** Library steps tried, nearest programs (4), first steps kept (3), lists tried (300) and judged (40), and all thresholds are the same constants for both. The limits cut NEO more, not less: 146 lists not tried and 885 not judged, against 16 and 636 without a codebook (counted). So the limits do not explain fewer lists without a codebook.
- **Nearest programs.** Same function, and every vector has length 1. My own reader found all 398 library programs among its own readings (least likeness 0.99999), and the likeness numbers came out again (0.83, 0.32, 0.70 against the report's 0.83, 0.32, 0.70).
- **Best of up to 8 readings.** This could favour vectors, since their 8 readings are always 8 different programs. It does not create the result: with the first reading, not chosen, the difference is +0.1, +3.6 and +2.9 points in three draws, never in NEO's favour.
- **One true asymmetry, already in the report:** 60 tries reach a larger part of NEO's library candidates because equal programs are counted once. With 105 tries the library without a codebook got worse (read), so it does not explain question 3.

## 3. Do the vectors carry the task and not only the operation?

A trace of the task is there, but it does nothing measurable. All measured, own code.

- **The library programs on new inputs of the very task they were read on**, where that task's rule asks for another answer than the operation: the task's own answer was written **0 of 193** times without a codebook (NEO 0 of 142). The operation's answer was written on 161 of 200 grids (NEO 107 of 142); on grids of other tasks on 574 of 662 (NEO 520 of 634).
- **Every step of the counted lists replaced by a reading of the same operation from another task** (7 replacements a list, 56 grids each: the 16 of the tool and 40 new ones): 84.3 % right in place of 94.3 %. For NEO 68.9 % in place of 85.4 %. The programs without a codebook can be exchanged at least as well. The losses are single bad readings, such as 3 of 7 for "paint the rest black" in a740d043. In NEO's a79310a0 no replacement works for the recolouring step; its shared step, the move, can be replaced.
- **In the numbers:** the operation explains 78 % of the spread of the vectors; the source task explains 1.5 % more than chance (NEO before the codebook: 89 % and 0.6 %).

So a shared program is not one task's own rule.

## 4. The strict counts

Same rules, same code for both. My own count, from my own rewriting, with my own code for what is accepted, left out and shared, gives the same three numbers: **6, 7 and 5**.

**Lists rewritten with my own decoder** (own hand-over of the vectors, every token the network's own choice, no code of the tools except loading the checkpoint), on the same 16 grids and on 40 new RE-ARC grids nobody had used:

| | lists with exactly the same counts | right on the 40 new grids, counted lists | the task's one-piece program on them |
|---|---|---|---|
| NEO s42 | 42 of 43 | 33, 40, 40, 29, 38, 22 (84 %) | 2, 5, 5, 10, 6, 5 |
| NEO s43 | 42 of 46 | 24, 34, 39, 32, 38, 32, 37 (84 %) | 21, 3, 4, 18, 14, 9, 8 |
| no codebook | 41 of 44 | 39, 39, 39, 39, 35 (96 %) | 2, 12, 8, 11, 18 |

Every difference is one grid of eight, and none changes a count. The lists of the repeats below: 9 of 10 (NEO s42, draw 6), and 12 of 14, 15 of 20 and 17 of 17 (no codebook, draws 6 and 7 and 24 readings) with exactly the same counts.

**The count of 5 is not fragile downwards.** The report says it is "exactly at its edge" and could not finish the control. I made the libraries again with other readings, same settings, and searched the 76 tasks that any run had written as a list or that the hand count names. A task outside these could only add to the count.

| | strict count | and right on half of the 40 new grids while the one-piece program is not |
|---|---|---|
| NEO s42: reported, draw 6 | 6, 5 | 6, 5 |
| NEO s43: reported | 7 | 6 |
| no codebook: reported, draw 6, draw 7 | 5, 6, 8 | 5, 5, 6 |
| no codebook, library from 24 readings | 7 | 6 |

The ranges lie on top of each other. The report's five lists all need one crop program; without it none is left (NEO: two in each seed). In draws 6 and 7 a79310a0 is written without the crop, so sharing without a codebook is not only the crop.

## 5. Is a difference between runs larger than the tools' own repetitions?

| | difference between runs | the same run measured again |
|---|---|---|
| question 1 | +1.7, +0.7, +1.4 in three draws of the readings; all intervals hold 0 | NEO 82.5, 82.7, 84.2; no codebook 84.2, 83.4, 85.6 |
| question 2 | -1 | NEO 6, 5; no codebook 5, 6, 8 |
| question 3 | -11.8 to s42, -6.8 to s43 | no codebook 65.8, 66.3 with the library drawn again (+0.4 [-6.3, 5.9]); NEO s42 77.7, **72.3** with the library drawn again (-5.3 [-12.0, 0.0]) |

- For questions 1 and 2 the difference is no larger than a repetition.
- For question 3 the tool's own repetition is **not** small: drawing NEO s42's library again moves it by 5.3 points, as much as another training does (s42 to s43: -5.0 [-12.0, 2.2]). The gap of 11.8 is about twice that; the gaps of 6.5 and 6.8 are not clearly larger. The report gives no repetition for this question.
- **The cause named in the report holds in part.** On the 30 exchange questions the library without a codebook has the operation in 12 and 13 cases in two draws, NEO's in 30 of 30 in both seeds and in 26 in the second draw of s42 (its exchanges then fall from 95 to 84 %). With 24 readings it is 28, and exchanges rise from 74 to 98 %. The exchanges are also what remains against s43: -18.3 [-38.0, -0.5]. This is one of three kinds, looked at afterwards.
- With 24 readings the run without a codebook gets 75.7, more than NEO s43 with 8 (72.7).

## 6. Other sentences of the report

- **"NEO is clearly better on left and right turns, 48.3 against 20.4": does not hold.** NEO s43 has 20.8 (read), the same as no codebook. It was the luck of one training. The report did warn that one seed cannot decide it.
- **"Practice makes the sharing, also without a codebook": was not measured there; it is now.** `neo_on_arc_base_spliced_off_vectors_s42`, no codebook and no practice of the 22 kinds, carries them out in 17.1 % [14.2, 19.8] with one fixed program. With practice 84.2 %: +67.1 [63.6, 70.4] on the same 859 questions. That older run reads one vector an iteration and not all six at once, so practice is not the only difference.
- **The price of the names holds.** 56.12 against 61.38, and s43 56.88: -5.25 [-8.75, -1.75] and -4.50 [-8.00, -1.25] (read from saved scores; I opened no evaluation answer). On new grids of the training tasks 26.0 against 29.3 %, -3.4 [-5.1, -1.6] (counted again).

## 7. What may be written

Safe with one training without a codebook and two of NEO:

> The sharing comes from practising operations one at a time and does not need a codebook. Without a codebook one fixed program carries out the practised kinds as often as NEO's (84.2 % against 82.5 and 84.3 %; 17.1 % without the practice), and about as many ARC tasks are solved as lists of shared operations (5 against 6 and 7). What the codebook adds for certain is a discrete name for each program, and it costs about five points of the score.

With it belongs: "Whether the codebook also makes a never-met step easier to find is open: without it 66 % were solved (two draws of the library), against 78 and 72 % (two draws) and 73 % in NEO's two seeds."

Not safe: "the codebook makes operations easier to find" (the report's allowed sentence says this), "the codebook makes the sharing", and "the codebook **only** gives names". The last needs "no share" in all three questions, and question 3 is not decided. A second training without a codebook would help, with question 3 measured over several draws of the library for every run; one draw is too few.

## 8. What went wrong, and limits

1. There is no second seed without a codebook. Nothing here says how far another such training would lie from this one.
2. The comparison with s43 was my choice after I had seen the marks. The marks name 77.7, the value of s42; by their letter question 3 says "share".
3. From the redrawn library counts (35 of 43 exchanges in place of 24 of 44) I first expected question 3 to move with the draw. It did not (66.3). For NEO s42, where I expected nothing, it did (72.3).
4. The repeated lists were searched on 76 tasks, not 400, and in smaller batches than the report's (30,000 tokens, for memory). The repeats of question 3 also ran in these smaller batches, and there is only one of them for each run, none for NEO s43.
5. My first decoder was too slow and was stopped twice by me. Its drafts now come from hand-written operations and the true answer; a draft token is kept only where the network itself chooses it. The swap test failed once on a wrong argument. Two rewriting runs stopped while printing, after their results were saved (two tasks, b230c067 and d5d6de2d, have no new grids).
6. The training on GPU 3 ran beside my jobs. Its epochs took 50 to 56 s for most of that time, against 43 to 48 s at other times (read from its log). At least 7.1 GiB stayed free; I used about 3 GiB, one process at a time.
7. Not checked: the colour table of the price beyond its total, the names given to the programs (33 of 37), and the claim that one program is enough for 377 and 378 of 379 operations.

## 9. Files

In `check/`: `work/own.py` (reader and decoder), `rewrite.py`, `recount.py`, `needs.py`, `swap.py`, `task_in_vectors.py`, `q3.py`, `q3_draws.py`, `ops_compare.py`, `lists_draws.py`, `small.py`; `results/` (raw answers), `log/` (printed output). `lists/` is a copy of the changed tools with a switch for the draw, a memory limit and a list of tasks. Nothing in the repository was changed or committed.
