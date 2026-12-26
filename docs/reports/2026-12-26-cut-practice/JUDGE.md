# Why this run: the judge's decision of 26 December 2026

Word for word, without the plan for the builder and the marks (`MARKS.md`). After it, on the same day and before the start, two checks led to repairs (`README.md`, `MARKS.md`): 37 pieces and 51 operations in place of 38 and 52 (piece 58 is off), 93 tasks with 43 operations in place of 95 with 44. The text below still has the old numbers. The three designs it speaks of stood in a scratch folder that is not kept.

## Choice

Start one run tonight: `neo_on_arc_rearc_cutbank_all6_s42`.

It is design 1 (wide bank), re-cut by me. The practice list made by a program REPLACES our 27 kinds, where design 1 adds it beside them. Everything else is the best run, `neo_on_arc_rearc_bank_all6_s42`.

- Practised: 52 operations. 14 are kinds of ours that the cut finds by itself, 38 are pieces cut from the RE-ARC verifiers.
- 12 questions beside every batch, in place of 8.
- Kept back on purpose: 11 pieces and 3 of our kinds.
- Not practised at all: 13 of our 27 kinds.

From design 2 I take only its test of whether a program really does its operation on other tasks' grids. It becomes part of the main mark. From design 3 nothing goes in.

The files are made and tested on the processor. No training was started.

## Why

**1. It asks the next question that section 23 sets: can it be done without our own list?**
- Design 1 keeps our 27 kinds in a third of the questions, so it only asks again whether a longer list gives more sharing.
- With the replacement, the finished runs and the new run form a crossed comparison. The finished runs practised our 13 other kinds and not the pieces. The new run does the opposite.
- That shows what practice did, as far as one run can.

**2. The replacement loses little and practises more.** Ceilings are training tasks that can be written with operations two tasks share. Lists must be right on new grids, colours and directions free.

| | Ceiling, tasks | Operations practised | Questions an operation |
|---|---|---|---|
| Our 27 kinds, today | 39 | 27 | 47,000 |
| Design 1 | 107 | 84 | 23,500 ours, 22,000 pieces |
| This run | 95 | 52 | 36,600 |

- From the logs of both finished runs (measured), half the kinds reached 50% right in practice after about 10,000 questions, and 70% after 17,600 to 19,700.
- 22,000 questions is therefore just past the point where a middling kind reaches 70%.

**3. Failure would also teach.** Each operation gets nearly the practice our kinds got. If the pieces stay low, longer rules do not become fixed programs under this kind of practice. The next step is then smaller steps with a small context, not a longer list.

**4. The usual count of tasks is too kind, so I changed the main mark.**
- With programs read on other tasks' grids, the finished networks write 52 and 46 of the 95 tasks. The network with NO practice also writes 46.
- A rough program passes there because the task's own grid says which task it is.
- If every operation must also be right on three quarters of foreign grids, only 17 and 15 tasks count as shared (11 without practice).

**What this run is not**
- It is not discovery of primitives. 32 of the 38 pieces are the whole rule of some training task, and only 12 of the 95 lists have two or more steps.
- The pieces come from hand-written solutions (Hodel's RE-ARC verifiers). Say so beside every number.

## The run

**NAME**
`neo_on_arc_rearc_cutbank_all6_s42`

**BASE**
A copy of `/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_bank_all6_s42`. Unchanged:
- network, codebook of 512, six codes read at once
- losses, optimiser, schedule, 330 epochs, RE-ARC data, seed 42
- evaluation

I checked 120 real batches from epochs 1 and 121: the 16 ordinary sequences are the same, token for token.

**WHAT CHANGES**
1. The list of practised operations.
2. The switch `MDLARC_NEO_BANK` is 12 instead of 8. The weight stays 0.5 a token.

**A PRACTICE QUESTION (as today)**
- One to three pairs of one operation on grids of different tasks are shown. The answer on a grid of yet another task is asked.
- There is no name and no sign that it is practice.
- The question takes the view and the colours of an ordinary sequence of the same batch, so every operation is seen in all colours and all eight views.

**HOW THE LIST WAS MADE (by a program, already done)**
1. The 400 RE-ARC verifiers were cut at every grid they compute. Each piece takes a grid and gives a grid.
2. Lists of up to four pieces were searched for every training task. Kept are those right on all of the task's own pairs and on at least 18 of 20 new pairs.
3. Pieces that do the same on 9 of 10 grids, up to colour and direction, count as one operation.
4. Only pieces and kinds that the cut itself finds may stand in a list. Integer programming then gives the most tasks whose operations are all used by two or more tasks: 95 tasks with 44 operations.
5. The 52 practised operations are these 44 plus the 8 other kinds that the cut finds.

**PRACTISED, 52**
- 14 of our kinds: crop to the figure; enlarge two times; exchange of two colours; half; join four quarters; paint the cells of a colour; paint the holes; paint the figure; repeat beside; repeat in a 2x2 block; quarter turn; half turn; flip; diagonal flip. Our own tested code runs them, because it exists for all ten colours. The choice is the program's.
- 38 pieces: columns 0, 1, 2, 3, 8, 10, 13 to 18, 23, 25, 27 to 30, 32, 33, 34, 37, 38, 39, 43, 47, 49 to 53, 56 to 59, 61, 62, 65 of `pieces.npz`. 19 of them have at most 10 lines, 8 have more than 20.

**KEPT BACK, NEVER PRACTISED**
- 11 pieces: 6, 7, 11, 12, 19, 20, 35, 36, 45, 60, 64.
- 3 kinds: shrink repeated lines, panels to cells, tile itself.
- Conditions, set by a program: a practised operation does the same on at most 35% of their grids, and they take at most 20% of the grids of any practised operation.
- No question may show what one of these would make as well. In 20,000 drawn questions this happened 0 times.
- The other 10 unpractised kinds and the other left-over pieces are too close to practised ones to be a clean control. They are only reported. Pieces 4 and 21 are out, because one pair cannot tell them from a colour exchange or a flip.

**WHERE A PIECE MAY BE PRACTISED**
- On the 14,044 grids of `bank_pool.npz`, at most 2,000 a piece.
- Never on a task it was cut from or can write.
- Never on one further task in four, drawn by a fixed rule.

**SHARES**
- Every operation weighs 0.1 plus its share of wrong answers lately, as today.
- New: none gets more than three times the mean share.

**AMOUNT**
5,760 questions an epoch, about 36,600 an operation over the run.

**EXAMPLE**
Task f25fbde4 = piece 3 (leave out one-coloured rows and columns), then enlarge two times. Piece 3 is also the first step of 7468f01a (then a flip), 2013d3e2 (then a half) and 28bf18c6 (then piece 10, put beside itself). Each is practised alone on other tasks' grids. Nothing tells the network that these tasks contain them.

**WHAT IT CAN SHOW, AND NOT**
- Allowed sentence after a pass: "Operations chosen by a program from published solutions become fixed programs that run on any grid, and N training tasks are written with them together."
- Not allowed: "The network found the operations", or "it takes rules apart".

## What was tested and refuted

Everything here I measured tonight, unless marked READ.

**DESIGN 1, wide bank**

Confirmed:
- The ceiling of 111 tasks with 50 operations (98 without twin tasks), counted again.
- One single piece really writes the tasks of its group. I tried 52 one-step tasks on RE-ARC pairs 900 to 925, which no search had used. 48 are right on at least 22 of 25 pairs. The failures are one task each in the groups 913fb3ed/dc1df850, 1a07d186/5582e5ca, a2fd1cf0/d4a91cb9 and 6b9890af/c909285e.

False or unsupported:
- "The 8 pieces never practised" is false for two of them. Piece 66 gives the same answer as our practised diagonal flip on 100% of its grids. Piece 9 is covered 100% by practised operations (85% by a flip alone). Piece 22 is covered 77%, by the operations of my list. Its mark 5 would have measured practised things.
- The same mistake damages its practice. Its code refuses every question that a held-out piece would answer alike. One of the two diagonal flips is drawn 32 times in 300 instead of 159, and one of the two flips 26 instead of 157.
- Its mark 3 and both looks would have crashed. `measure_operations.py` runs held-out operations through `bank.result`, which raises KeyError on a piece.
- "Finished networks reach 45 to 50 under the new library" is too low as a guess. Seed 42 already shares 49 of the 111 tasks by programs read on foreign grids. Together with the tasks its own tool shares, I count 71. A pass mark of 60 could be met with no training.
- Its marks 1 and 4 cannot tell sharing from rough programs (see point 4 of "why").
- 26 or more of the 57 pieces add no task to the ceiling and only take practice.

**DESIGN 2, own rules**

Confirmed:
- Its three examples: 30, 30 and 29 right of 30 fresh pairs.

Against it:
- Too little practice: 3,729 questions a rule. A middling kind needed about 10,000 to reach 50%. Its own two-minute trial moved practised rules only from 10.8 to 12.1. The hope of 45% on foreign grids has no support.
- READ in its own count: full success moves the honest ceiling from 42 to 66 tasks, and only 12 tasks are new pairs of whole rules.
- Failure would teach little, because too little practice and unlearnable rules would look the same.
- Most rules worth sharing are in the final list anyway (32 whole rules).
- Its best finding stands and I use it: 82 of 110 borrowed programs follow a rule that is wrong for the task.

**DESIGN 3, step writer**

Confirmed:
- With our kinds only 12 tasks need two or more steps, and the outside search writes 8 and 9 of them. So the angle as given is dead, as the designer says.

Against it:
- READ in its log: both trials ended under limits written beforehand (24.7 and 26.0 on pairings never joined).
- READ in its log: the mark that asks for the first step had no effect yet, 26.0 with it and 27.3 without.
- Its eight single questions would serve 81 kinds. That is 15,600 each, below what a middling kind needs for 70%.
- The designer would not start ten hours on this evidence. I agree.

## Not in this run

**From design 1**
- Our 13 other kinds together with the cut list. The ceiling is then about 107 to 111 tasks. This is the next arm after a pass of marks 1 and 2, when the aim is the largest count instead of a run without our list. Use the corrected kept-back list of tonight.

**From design 2**
- Every task's own rule on foreign grids, 354 rules. Its pool is ready.
- Run it only if tonight's whole-rule pieces become programs that run anywhere, and only with about three times the questions a rule.
- Its question "is the borrowed program's rule really right for this task?" should be asked in every later count of sharing. It costs no training.

**From design 3**
- The step writer. The fixed order of steps and the check by all shown pairs are good. So is the count that one pair leaves at most two possible grids in between in 91 to 93% of cases.
- First do a trial of 45 minutes from a finished network, with ordinary and single questions mixed in, when a card is idle.
- Go on only if first steps on pairings never joined reach 40% with the kinds at 75 or more, and the answers with and without the mark differ clearly.
- It fits best on top of tonight's network, after that network has the operations.

**A second seed of tonight's run**
- Only after marks 1 and 2 pass. Without it nothing may be said about the ARC score.

**Smaller steps with a small context beside the grid**
- This is where the other three quarters of the tasks lie. If tonight's pieces fail, this comes before any longer list.

## Not known

**Not known**
- Whether the 38 pieces can be learned at all. The only sign is design 1's two-minute trial: 8 pieces went from 1 to 24% with about 455 questions each, and two stayed at 0.
- The true peak memory and epoch time.
- Which card will be free. It decides between about 10 and 14 hours.

**Weak points of this choice**
- Two things change together, the list and the number of questions (12 for 8). For the pieces this does not matter. For the ARC score it cannot be separated.
- Eight pieces have more than 20 lines. They are whole rules, not primitives. The marks report short pieces apart, but the training mixes them.
- The kept-back pieces start lower (1 to 3%) than the practised ones (23 to 25%), because I chose them to be unlike anything practised. They show whether practice spreads. They are not an equal twin group.
- 16 questions an operation is few. The three-quarters line is rough for one operation and useful only for the count.
- The 95 tasks are a lower bound. The search beyond one step was not complete.
- Whether our code and the cut piece are the same operation was judged on 110 grids at a 90% limit.

**My guesses, one seed**

| | Pass | Fail |
|---|---|---|
| Mark 1, SHARED 40 or more / under 28 | 40% | 25% |
| Mark 2, pieces 65 or more / under 45 | 40% | 20% |
| Mark 3, the 14 kinds at 80 or more | 80% | |
| Mark 4, practice spreads | 10% | |
| ARC kept, above 65.2 | 85% | |
| ARC up, 73.2 or more | 7% | |

Do not expect a higher ARC score. A list of the practised operations fits the demonstrations of only 19 of 400 evaluation tasks (no answers were looked at).

**My card use**
Card 2 only, under the lock, about 8 of the 10 minutes, 2 GiB reserved. My programs have ended. Nothing outside my folder was written.
