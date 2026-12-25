# Rules fixed before any program was read (see the time at the end of each block)

Grids. data/grids.json: 16 new pairs a task from the RE-ARC generators, none of them a training pair of the best setting, also not turned or with renamed colours (check_grids.py). Task feca6190 has only 4 such grids and is left out everywhere: 399 tasks.
The first 8 choose, the last 8 count. All of it is ARC training tasks; no evaluation task is read.

Same rule. Two tasks have the same rule if mdl_edit_list.py says so, or if the hand-written rule of one gives half or more of the other's 16 new pairs. "Other task" below always means: not itself and not the same rule.

The program of a task. Six codes written by ONE pair. Candidates: what its own ARC pairs and its 8 choosing pairs write. Taken: right on most of the 8 choosing pairs when handed over on single cells; then the one most pairs write; then the smallest.
"Works at home": right on 4 or more of the 8 counting pairs.

Question 1. For a task A: grids of other tasks (new ones, at most 2 inputs and 2 outputs a task, at most 400 tokens) on which A's hand-written rule gives a grid that is not the grid itself, is not what the grid's own task would answer, has more than one cell, at most 900 tokens
together with the grid. Up to 24 of them, from 24 different tasks, drawn at random. A task counts if it has 10 or more. A program CARRIES ITS RULE OUT ELSEWHERE if it is right on half or more of them (forced check: every token the likeliest one).
Floor: on each of the same questions the program of another task drawn at random, whose own rule gives something else there.
Beside it, marked as chosen with the hand-written rule: the best of A's candidates, chosen on half of the grids and counted on the other half.

Question 2. Library: the programs of all tasks that are right on 4 or more of their 8 CHOOSING pairs. For task T no program is allowed that T or a task with the same rule wrote in the library. Search and acceptance as in write_lists.py (three smallest own pairs; accepted: 4 of 8 choosing
grids really written step by step, leaving any step out loses 2 of the 8), without private steps. Counted: lists of two or three; right on 4 or more of the 8 counting grids; "true": on the 16 new grids every step writes what the hand-written rule of a task that owns the program gives, in 3 of 4 cases or more.
How many could there be at all: the same with the hand-written rules themselves in place of the programs (no network): T = rule B after rule A, right on 12 or more of the 16 new pairs and on all own pairs but one, neither rule alone right on more than 4 of 16.

Question 3. Pairs of tasks with different rules that share a step (the same operation of the bank in hand_lists.json, or as a whole rule found the same way), against pairs that share none. Alike: equal codes at the same place, of 6. Exchangeable: A's program is right on half or more of B's true grids
before and after the shared step. Interval: tasks drawn again.

Question 4. Every operation of the 22 kinds, the 5 held-out kinds, the 7 turns and 45 exchanges. Grids: new ones (inputs and outputs of data/grids.json), of different tasks; the operation must change the grid and must not give the answer of the grid's own task.
6 grids of one half of the tasks choose, 6 of the other half count; an operation EXISTS if one fixed program is right on 5 of the 6 counting grids (80%). Candidates: (a) what the 6 choosing pairs write; (b) the programs of all tasks (question 1). A kind exists if more than half of its operations do.
A kind "is a whole rule" if one of its operations gives all own pairs of a training task, or all but one, else it is only a part.

Runs. Best setting: neo_on_arc_rearc_all6_s42 at its newest epoch file (330 if it is there in time), neo_on_arc_rearc_s42 (330), neo_on_arc_rearc_spliced_off_s42 (330, turns and exchanges practised). Base setting: neo_on_arc_base_all6_s42 (nothing practised), neo_on_arc_base_spliced_off_bank_all6_s42 (22 kinds practised).
Written 2026-12-25 09:35 KST

Changed while measuring, before any result of the search was seen except the trial on 12 tasks:
- Question 2, 11:04 KST: beside other jobs on the GPU all 399 tasks would take 2.5 hours a run. Now 160 tasks whose smallest own pair has 250 tokens or less (284 of 399 have): all that are one hand-written rule after another, all that are a list of operations found by hand, and the rest at random. The same 160 for every run.
- Question 4, 10:52 KST: for the runs other than neo_on_arc_rearc_s42 and neo_on_arc_rearc_all6_s42, of the tasks' own programs only the 60 most like what the operation's pairs write are tried.

14:33 KST, a mistake of mine found and put right: the first run of the floor "shuffled" of question 2 drew the same order for all six places, so it only put the real programs in another order (and barred the wrong ones). It is kept as out/mistake-reordered-*. It says nothing about chance lists; it shows that the search finds the same lists when the
library stands in another order. The floor was run again with every place mixed on its own, on the first 80 of the 160 tasks.
