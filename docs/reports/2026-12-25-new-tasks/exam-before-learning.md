# Can the plan's exam before learning tell anything?

25 December 2026 22:33 KST. Every number says whether it was measured (a model was run), counted (a program without a model), calculated or read. Percentages come with 95% intervals over tasks where it matters.

## Conclusions

1. **The eleven named tasks tell a run that practised from one that did not, and little else.** Measured with the plan's own search: 7 and 7 of 11 for the two finished base runs, 1 of 11 without practice. During the training of the first base run the count was 1, 5, 8, 7 at epochs 50, 100, 150, 330, while the operations themselves went 39, 54, 64, 85% on new grids. The count was highest at a checkpoint that is clearly weaker than the last one.
2. **The larger exam separates all of these**, asks 6,231 questions instead of 11, has controls, and runs by one command. Both finished base runs pass all twelve marks. The run without practice fails ten; the two it passes are the controls that say nothing alone (places compared with each other, another operation's program).
3. **The question the plan wants to ask is already answered yes for the base setting, without the plan's training.** No finished run was trained on BARC, so BARC tasks were never met by any of them. There the fixed programs are right on 86.8 and 87.9% of the questions, two in a row on 87.3 and 88.0%, three in a row on 82.0 and 80.0%. The search finds the right list from three pairs in 90 / 72 / 58% and 87 / 68 / 53% of the questions with one / two / three operations.
4. For the setting of the best score the same command answers it on `neo_on_arc_rearc_bank_all6_s42` as soon as that training ends. So the plan's training is not needed for the exam before learning. It is needed for its second half: do the meanings survive while the evaluation tasks are learned?
5. **The weak link is the search, not the meaning, from three operations on.** Told which operations, a list of three is right in 76 to 80% on evaluation inputs; the search finds it in 61 to 62%. In the first seed two of the three named tasks of three operations have lists that give every demonstration and that only a wider search finds. Widen the search before any exam on named tasks.

## (a) The count of eleven

Confirmed, counted. `lists_ceiling.py` run again on the demonstrations of all 400 tasks gives 11 tasks, the plan's eleven. My own search without its shortcuts (`brute.py`): up to two operations on all 400 tasks, the same 8; three operations on the three named tasks only, all three found (73182012 with 2 lists, aa4ec2a5 with 2, be03b35f with 18). Not checked by brute force: three operations on the other 389 tasks.

That all eleven are also right on the tests, and that 3 more tasks come out when the background is taken as black, I read in the plan's own file and did not count again. be03b35f also has lists that need only a half turn, no quarter turn.

## (b) What the per-operation numbers predict, and what came out

Calculated from the per-kind numbers of the two runs:

| | expected of 11 | chance to pass | chance to fail |
|---|---|---|---|
| first seed, each grid an independent draw | 3.5 | .08 | .14 |
| first seed, a task's grids all right or all wrong together | 6.9 | .92 | .00 |
| second seed, independent | 3.6 | .11 | .14 |
| second seed, together | 7.3 | .95 | .00 |

This is the plan's "three to seven". The chance to pass runs from .08 to .95 with an assumption that the per-kind numbers cannot settle. The larger exam settles it, because it counts whole tasks: with its rates for real BARC rules, 7.0 and 6.9 expected, pass .89 and .86, fail .00; for the run without practice 0.6 expected, pass .00, fail .99.

Each step with its exact colours on 60 new grids of the task's size, fixed program, first / second seed (measured):

| task | steps |
|---|---|
| 60c09cac | enlarge 2: 1.00 / 1.00 |
| 68b67ca3 | panels to cells: .62 / .73 |
| aa18de87 | fill between, under, colour 2: .85 / .77 |
| ce8d95cc | drop repeated lines: .87 / .90 |
| e1baa8a4 | drop repeated lines: .75 / .75 |
| 19bb5feb | paint 8 to 0: .97 / .77; panels to cells: .48 / .40 |
| 32e9702f | exchange 0 and 5, move left: 1.00, 1.00 / 1.00, 1.00 |
| 7039b2d7 | drop repeated lines .80 / .78; panels to cells .57 / .57 |
| 73182012 | .92, 1.00, .98 / .92, .98, 1.00 |
| aa4ec2a5 | .32, .48, .92 / .33, .57, .78 |
| be03b35f | 1.00, 1.00, .98 / 1.00, 1.00, 1.00 |

The plan's exam itself (its search; the test outputs opened once at the end to count, never used for a choice):

| run | solved of 11 | which | joined |
|---|---|---|---|
| base, first seed | 7 | all five of one step, 19bb5feb, 32e9702f | 2 |
| base, second seed | 7 | the same seven | 2 |
| without practice | 1 | 60c09cac | 0 |
| first seed at epoch 50 | 1 | | 0 |
| first seed at epoch 100 | 5 | not 68b67ca3, 19bb5feb | 1 |
| first seed at epoch 150 | 8 | the seven and be03b35f | 3 |

**These runs had the demonstrations of the eleven in training; a model of the plan will not.** How much that helps I measured apart (`seen.py`): the very grids met in training against the same grids without one outer row and column, less the same difference on grids nobody met. Evaluation inputs: +0.1 points [-2.4, 2.7] and +1.6 [-0.8, 3.9]. So little, but this covers having met the grid, not having learned the task as a task.

Why eleven are too few:
- 7 of 11 means 64% with an interval of 31 to 89%.
- With the same chance r for each task the rule passes with .20 at r = .3, .44 at .4, .70 at .5, .88 at .6; it fails with .62 at .2 and .31 at .3 (calculated). A run that can do 40% ends as pass, fail or neither.
- "Two joined" hangs on 19bb5feb and 32e9702f. 7039b2d7 is the only spare of two steps: there a single wrong program gives all demonstrations and is chosen because it is shorter. With the plan's search the three tasks of three steps were found once in fifteen tries (three tasks, five practised runs or checkpoints).
- With a wider front (60 first steps and 120 second ones, 94 to 225 s a task) the first seed finds lists that give every demonstration for be03b35f (5) and 73182012 (2), none for aa4ec2a5. I did not open their tests.
- The plan has no control without practice. It should: 60c09cac is solved without it.

## (c) The larger exam

`exam.py` with the paper `exam_paper.json.gz`, on top of `trained.py`, `write_lists.py` and `library_bank.py`. The paper was written once on the CPU; the marks were fixed on 25 December 20:50 KST before any run was asked (`log/marks_fixed_at.txt`). Only inputs of demonstrations are used of evaluation tasks; their tests are not read at all.

| part | question | number |
|---|---|---|
| alone | one practised operation on one grid; beside it the program of another operation | 4,671 |
| row | two or three in a row, every grid in between really written; also with one program exchanged | 900 |
| found | three pairs made by such a list on inputs of one task, nobody says which operations, up to three more inputs asked | 450 |
| real | BARC tasks whose rule was written by others: four pairs shown, eight asked | 210 |
| without | 60 of the found questions again after the needed programs were taken out of the library | 60 |

A question of the last three is kept only if a perfect solver can answer it: the commonest answer of the shortest lists that give the shown pairs is right.

Places: evaluation inputs; BARC inputs (9,042 tasks, 43 that share a pair with a training task left out); new grids of known tasks; the known tasks' own grids. In the two known places only tasks that never practised that kind.

### Results, % right (measured)

| | mark: pass / fail | base, seed 1 | base, seed 2 | without practice |
|---|---|---|---|---|
| alone, 22 kinds, up to 200 cells, BARC | 75 / 50 | 86.8 | 87.9 | 15.6 |
| the same, evaluation inputs | | 90.4 | 90.3 | 18.7 |
| the same, known tasks, new grids | | 84.5 | 83.9 | 10.0 |
| the same, known tasks, own grids | | 92.6 | 92.6 | 17.6 |
| BARC less new grids of known tasks, points | -5 / -15 | +2.4 | +4.5 | +6.3 |
| another operation's program, BARC | 5 / 10 | 0.1 | 0.1 | 0.1 |
| two in a row, BARC (evaluation) | 60 / 40 | 87.3 (85.3) | 88.0 (86.0) | 5.3 (4.7) |
| three in a row, BARC (evaluation) | 45 / 25 | 82.0 (86.7) | 80.0 (86.0) | 2.0 (1.3) |
| found, one, BARC (evaluation) | 50 / 25 | 90.0 (88.9) | 86.7 (92.2) | 6.7 (13.3) |
| found, two | 30 / 12 | 71.7 (78.9) | 68.3 (76.7) | 1.7 (0.0) |
| found, three | 15 / 5 | 58.3 (62.2) | 53.3 (61.1) | 0.0 (1.1) |
| right, of questions where some list gives every shown pair | 80 / 60 | 91.7 (92.4) | 88.7 (93.2) | 55.6 (76.5), 9 and 17 questions |
| real rules, one | 50 / 25 | 75.7 | 78.6 | 11.4 |
| real rules, two | 30 / 12 | 62.9 | 58.6 | 0.0 |
| real rules, three | 15 / 5 | 44.3 | 41.4 | 0.0 |

Intervals are about 2.5 points either way for alone, 6 for a row, 7 to 13 for found and real.

In the middle of training, alone, 22 kinds, BARC / evaluation / known new: first seed epoch 50: 44.4 / 46.5 / 38.7; epoch 100: 62.6 / 65.1 / 54.3; epoch 150: 72.2 / 73.0 / 64.1. Best setting at epoch 50 (`neo_on_arc_rearc_bank_all6_s42`): 55.1 / 58.4 / 47.9, two in a row 36.0 on BARC, three 29.3. By the marks for alone, epoch 50 of the base run fails, epochs 100 and 150 and epoch 50 of the best setting are undecided, the end of both base runs passes.

### What the numbers mean

- **Never having met a task costs at most about five points.** BARC lies 5 to 6 points below the known tasks' own grids and 2 to 5 above new grids of known tasks. The run without practice shows nearly the same order of the places, so much of it is how the grids look. Size matters most: 96 and 93% on grids of up to 50 cells, 64 and 67% on 201 to 400 (new grids of known tasks).
- **A row is as good as its steps.** The result of a list agrees within 1 point, in the finished runs, with "every step right on the true grid". It shows no loss from joining, but it is not separate evidence of composing.
- **The program carries the meaning.** Exchange one program for another operation's and 0.0 to 0.7% stay right in the finished practised runs.
- **The network does not join by itself.** When it reads the three pairs at once it is right on 82 to 90% for one operation, 0 to 2% for two and three; on the real rules 54 to 61%, 4 to 7%, 0 to 3%.
- **Weak kinds** (evaluation and BARC, both seeds): panels to cells 45 to 55, painting what has a hole 52 to 65, quarter turns and diagonal flips 45 to 60 in one seed and 20 to 30 in the other. aa4ec2a5 needs the painting of what has a hole.

### How often is the search right by chance?

- A model without practice, own library of 74 programs: 7 to 13% for one operation, 0 to 2% for two and three.
- Without the needed programs (159 and 161 programs taken out): 18.3% [8, 28] in both seeds, 11 of 60, against 78.3% with the whole library. I looked at the eleven in each: 8 and 9 are a half turn written as its two flips, which is right and not luck. For example "exchange 0 and 5, then half turn" became "flip, other flip, exchange 0 and 5". The rest, 3 and 2 of 60, are other operations that agree on that task's grids. So chance is about 3 to 5% for two operations.
- When some list gives all shown pairs, the chosen one is right in 89 to 93% of the made questions and in 74 to 80% of the real rules with four pairs.

### Running it later

    /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/new_tasks/exam/exam.sh <run> <GPU 0-3>            all parts, about an hour and a half to two hours on a busy GPU, 5.7 GiB
    CKPT=tiny.epoch100.pt /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/new_tasks/exam/exam.sh ...   an earlier checkpoint      OUT=<folder>   where results go

It makes the library first when it is missing. It reads from the run's own training files whether evaluation tasks were in training and sets the marks against evaluation inputs if not, against BARC if so. Tried installed in a copy of the worktree's `scripts/arc/lists`: runs. The branch where a run has no evaluation task in training was not run, for there is no such finished run with practice; `neo_on_arc_base_spliced_off_bank_all6_known_arc_s42` (907 tasks, no evaluation task; prepared 22:01 KST by somebody else, no checkpoint yet) will be the first.

## (d) What a passing model leaves open

1. **Do the meanings stay when new tasks are learned?** The exam is before learning. Ask the same paper again afterwards: that is the plan's real experiment, and the exam gives it hundreds of questions instead of eleven.
2. **Can a missing step become a program that is used again?** All asked operations were practised. Lists of them reach 11 of 400 evaluation tasks, so a pass says next to nothing about the score. The open question is whether one learned from three pairs of a new task works in another task.
3. **Who finds and joins?** We chose the operations and our search code joins them. Reading at once gives 0 to 7% for two operations. The plan says this itself.
4. **What does one code mean?** The meaning tested belongs to six codes together. New combinations of parts of programs were right in 0.8 to 2.8% (read in the project's notes). Nor does the exam say that the codebook is needed: the tool cannot ask a run without one.
5. **How far does "never met" go?** BARC rules were written from ideas in training tasks, so its tasks are new but not foreign.

If only one is to be asked next: number 2, because it alone leads from the eleven to the other 389.

## What failed or was not checked

- `exam.py` stopped in `real` at one question that has no single right list. Mended at 21:34 KST, marks unchanged. The `real` part of the first seed ran apart and was merged into its result file.
- The marks "less new grids of known tasks" and "another operation's program" are passed by the run without practice too. They are only of use together with the first mark.
- Two practised seeds, one unpractised, best setting only at epoch 50 with parts alone and row.
- `row` and `found` leave quarter turns and diagonal flips out, because the base runs do them badly; `real` has them.
- A run of the plan's kind may differ from the base runs: other setting, fewer tasks. Nothing here measures that.
- At epoch 50, 100, 150 the named tasks were met in training as well.

## Files

All in /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/new_tasks/exam. Tool: exam.py, exam.sh, exam_paper.py, exam_paper.json.gz. For (a) brute.py, eleven.py. For (b) named.py, wide.py, seen.py, pass_fail.py, power.py. Chance: why_without.py. Results: out/. Logs: log/.
