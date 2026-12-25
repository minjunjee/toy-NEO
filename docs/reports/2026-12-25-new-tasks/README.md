# New tasks for NEO: checked, and what to start

25 December 2026, 22:57 KST. **[m]** measured by me, **[c]** counted by me, **[r]** read in a file or log of somebody else, **[e]** estimated. Brackets are 95% intervals.
"Known tasks" are the 907 training tasks. "Evaluation tasks" are the 400 of ARC-AGI-1, with 1,363 demonstrations and 419 tests. A "fixed program" is the six codes read off one pair and used again on other grids.

## 1. Conclusions

1. **The training that already runs on GPU 3 is sound.** `neo_on_arc_base_spliced_off_bank_all6_known_arc_s42` was at epoch 53 of 330 at 22:53. No sequence of an evaluation task is in its batches, and it differs from the finished run only in what is said below.
2. **Let its second half follow by itself on GPU 3.** That is where the new information is: does a practised program keep its meaning while the network learns 400 new tasks?
3. **The exam before learning is already answered yes for the base setting.** With code of my own and grids no run was trained on, one fixed program an operation is right in 96.2 and 97.1% (two seeds, 12 kinds, 480 questions each) and the program of another operation in 0.0% [m].
4. **The best setting gets the same training on GPU 1 tomorrow about 05:00, but only behind two conditions that a script checks.** Its second half waits for the result of the base second half.
5. **The control without the 22 kinds goes to GPU 0, the long colour run to GPU 2.** The colour run is the longer one, and GPU 2 is empty first.
6. **Do not run the practice of 24 pieces.** Twenty have been practised already, and all 11 evaluation tasks it would add are solved by both 67.5% runs [c].
7. **Do not make the eleven named tasks a gate.** The count is close to a coin toss. This changes a rule in section 24 of the design document, so it has to be written there before the first result, about 02:45.
8. **Do not expect a higher score from any of this.** Lists of the practised operations reach 11 of the 400 evaluation tasks [r, two searches]. What it tells is whether codes mean the same thing on tasks never met, and whether that lasts.

## 2. What I tried to refute

| claim | how | result |
|---|---|---|
| No evaluation grid reaches the first training | own counter on the real loader, whole epochs, every pair looked up in all 8 turns and any renaming of colours | **holds**, table below |
| The runs differ from their comparison runs only in what is said | compared files, specification and switches; for the running training the environment of the live process | **holds**, section 2.2 |
| The exam's numbers and marks are right | 12 kinds again with own operations, own grids, own choice of the fixed program, answers really written | **holds**: 96.2 and 97.1%. The exam has about 95.6 for these 12 kinds in the first seed. Its marks were written at 20:50, before any run was asked [r] |
| The verdict on the pieces follows from the records | recomputed from the raw records | **holds**, with one weak argument, section 5 |

### 2.1 The count

One epoch each (epoch 40) [c]:

| run | sequences | of evaluation tasks | demonstrations met, of 1,363 | tests met, of 419 |
|---|---|---|---|---|
| base, known tasks, running now | 5,618 | **0** | 10 | 2 |
| control, known tasks | 4,082 | **0** | 8 | 2 |
| best setting, known tasks | 9,548 | **0** | 8 | 0 |
| finished base run, to test the counter | 7,490 | 1,878 | 1,363 | 9 |
| best run now on GPU 1, to test the counter | 11,591 | 2,044 | 946 | 2 |

- The few pairs that are met come from known tasks that are twins of an evaluation task (`db695cfb` = `55783887`, `caa06a1f` = `50a16a69`, `40853293` = `070dd51e`) or from grids of 20 to 45 cells by chance. Every run of the project has them. The two tests are at most 0.5 points of score.
- The finished run meets 7 more tests because in 7 evaluation tasks a test equals a demonstration of the same task up to a turn or the colours. No test output is in its task file.
- Limit: my pair check does not recognise a grid that the loader has enlarged. That is why it finds 946 and not 1,363 in the best setting. The count by owner does not have this limit, and it is 0.
- Single grids of 25 cells or more that also stand in an evaluation task: 85, 80 and 52 in the three new runs, 4 or 5 of them outputs of tests. They are simple grids inside known tasks, never with their question.

### 2.2 What differs

- **Base, first half against `neo_on_arc_base_spliced_off_bank_all6_s42`:** the evaluation demonstrations are left out. It follows that an epoch is shorter: 26% fewer updates and practised questions [r]. One code file has the switch that keeps the codebook, which is off here.
- **Best setting, first half against `neo_on_arc_rearc_bank_all6_s42`:** the same. 398 instead of 483 updates an epoch, 17.6% fewer practised questions [c].
- **Second halves:** 180 epochs on the evaluation demonstrations instead of 330, so a lower score has two possible causes: learned later, and seen less often.
- **Control against `neo_on_arc_base_spliced_off_all6_s42`:** newer code. I read the four files that differ. Every difference stands behind the switch for the practice or for the kept codebook, and both are off. I did not compare batches.

## 3. Faults I repaired

All in the worktree `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/new_tasks_tree`, `scripts/arc/`. The earlier versions are in `before/` beside this file.

1. **The best-setting launchers would have repeated the failure of 21:57.** They held the memory from outside with a second program, which had starved the base training of its own memory. Now the training takes its memory itself when it starts (`external/reserve/sitecustomize.py`, the main session's repair). `mdlarc_neo_hold.py` is gone. The amount is 43 GiB instead of 46, what the running best run reserves.
2. **The base starter thought 58,600 MiB were enough.** The running training uses 60,840 [m]. It now waits for 62,000.
3. **The base launcher and starter pointed into the temporary folder.** They now stand in `external/` and use only files beside them. The training's own pid is printed.
4. **New: `lists/after_training.sh`.** It waits until a run has ended, measures its conditions and says by its exit whether they hold, so the next start can stand behind `&&`. Tested tonight: it lets the finished base run through, and it refuses the run without practice (15.9% against 75 wanted) and a run that still trains.

Tested: all shell files parse; the branch merges into 9a204ab and the patch applies on top; 63 tests pass and 5 are skipped; both base starters were called and gave up as they should. **Not tested:** the best-setting launcher at full size, and the whole chain of section 4 in one go.

## 4. What to start, in this order

### 4.1 Cards

Times are [e] from tonight's pace and get later when measuring jobs run beside a training.

| card | free about | then |
|---|---|---|
| 3 | 02:45 to 04:10 | second half of the base run, 2.2 to 4 h |
| 2 | 03:30 to 04:25 | the long colour run (its own study says start; about 39 GiB) |
| 1 | 04:35 to 05:50 | best setting, first half, 7 to 9 h, only if the conditions hold |
| 0 | 04:50 to 06:30 | the control, 2.6 to 5 h. Two older jobs hold 33.7 GiB there, so it fits with about 2 GiB to spare |

If the colour run is not ready when GPU 2 is free, give the control GPU 2 instead. When the control ends, that card is for `neo_on_arc_rearc_bank_all6_s43`, if seed 42 passes its marks in section 23.

### 4.2 Commands

First write the marks of section 6 into the design document. Then commit the open changes in `docs/`; without that git refuses the merge, because `docs/research-log.md` is changed on both sides.

    cd /home/minjun_dev/toy-NEO
    N=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/new_tasks
    echo "docs/research-log.md merge=union" > /tmp/union && git -c core.attributesFile=/tmp/union merge --no-edit 87d05b4
    git apply --index $N/judge/tree.patch          # then copy the reports (section 8) and commit

    A=$PWD/scripts/arc/lists; X=$PWD/scripts/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; K=neo_on_arc_base_spliced_off_bank_all6_known_arc_s42

    # 1. GPU 3: second half of the base run, by itself after the evaluation of the first
    WAIT=86400 nohup bash $X/mdlarc_neo_known_base_start.sh $K 3 new > $R/wait_base_new.log 2>&1 &

    # 2. GPU 0: the control, first half only
    WAIT=86400 nohup bash $X/mdlarc_neo_known_base_start.sh neo_on_arc_base_spliced_off_all6_known_arc_s42 0 known > $R/wait_control.log 2>&1 &

    # 3. GPU 1: conditions of the base run, then of the best run, then the best setting without the evaluation tasks
    nohup bash -c "$A/after_training.sh $K 3 75 19 70 && $A/after_training.sh neo_on_arc_rearc_bank_all6_s42 1 75 0 0 && PRACTISED=1 ONLY=known WAIT=1 EVERY=5 $X/mdlarc_neo_known_run.sh neo_on_arc_rearc_bank_all6_known_arc_s42 1 arc" > $R/wait_best_known.log 2>&1 &

If the base run misses a condition, command 3 ends there and says so in its log. Then measure the best run by hand, because section 23 needs it too: `$A/after_training.sh neo_on_arc_rearc_bank_all6_s42 1 75 0 0`.

Do not edit these scripts or change the branch while they wait: bash reads them as it goes. Each prints its own pid, or the pid of the training, which is how to stop it.

Measuring, one job at a time. GPU 2 beside the colour run or GPU 1 beside the best run has room:

    # after the first base half (its three conditions are measured by command 3)
    $A/run.sh $K 2 library_bank.py && $A/run.sh $K 2 known_lists.py 0          # the eleven named tasks
    $A/exam.sh $K 2                                                           # 6,231 questions, 1.5 to 2 h
    # after neo_on_arc_rearc_bank_all6_s42
    $A/exam.sh neo_on_arc_rearc_bank_all6_s42 1
    # after the second base half
    $A/run.sh ${K}_learned_replayed 3 measure_operations.py 40 $K             # the old programs in the new network
    $A/run.sh $K 3 kept_tasks.py
    $A/exam.sh ${K}_learned_replayed 3
    python scripts/arc/mdl_paired.py ${K}_learned_replayed neo_on_arc_base_spliced_off_bank_all6_s42
    # after the control
    C=neo_on_arc_base_spliced_off_all6_known_arc_s42
    $A/after_training.sh $C 0 0 0 0; $A/run.sh $C 0 library_bank.py && $A/run.sh $C 0 known_lists.py 0; $A/exam.sh $C 0

### 4.3 Not started automatically

The second half in the best setting. First look whether the 22 kinds survive in the base second half:

- They fall by 10 points or less: `WAIT=1 EVERY=5 nohup $X/mdlarc_neo_replay_run.sh neo_on_arc_rearc_bank_all6_known_arc_s42 1 > $R/wait_replay.log 2>&1 &`
- They fall by more: give the practice more weight in the second half first, and try that in the base setting. The first half in the best setting is needed either way, so starting it early loses nothing.

## 5. What of the plan to change or leave out

| plan | decision | why |
|---|---|---|
| best setting first | base setting first | two base seeds already do 82.5 and 84.3% of the 22 kinds, and the answer comes hours earlier |
| exam of eleven tasks | keep as a side number | 1, 5, 8 and 7 solved at epochs 50, 100, 150 and 330 of one training, while the operations rose steadily from 39 to 85% [r]. With a true rate of 40 to 60% a task the plan's mark is passed in 44 to 88% of cases [r, calculated] |
| no larger exam | add the exam of 6,231 questions and the 880 on grids of evaluation tasks | they separate the finished runs with and without practice clearly |
| no control | add one without the 22 kinds | without it a solved task cannot be credited to the practice: `60c09cac` is solved without it |
| known tasks' new grids 60% or more | 19 in the base setting | the finished base run has 23.9 |
| "drop of the operations" with new programs | the same programs before and after | freshly written programs would hide a changed meaning |
| training of 24 pieces | leave out | below |
| `pkill -f` in the appendix | never use it | it can end other people's runs. Use the printed pid |

**The pieces** [c]. 20 of 24 were practised in finished trials. Choosing is right in 80.0% (10 pieces) and 80.8% (6), doing in 97.9% (4) and 77.8% (3). Full success would add 12 training tasks to 41. It adds 11 evaluation tasks, all solved by both 67.5% runs and 8 of them by the base run.
The weak argument: "12 is under my line of 15" is that part's own line, and 12 is not far below. The two reasons that carry the verdict are that finished models already answer the marks, and that no score can be gained.

## 6. Marks to write into the design document before the start

### 6.1 Addition to section 24, before the first result, about 02:45

- **Changed rule.** The best setting starts when the 22 kinds reach 75, the known tasks' new grids 19 and the 880 questions 70. The eleven named tasks no longer decide it. Reason: the count moves by chance. Changed on 25 December before any result of this run.
- **The control starts in any case,** not only after a pass.
- **Added, before learning,** `exam.py` with its marks of 20:50, on inputs of evaluation tasks:

| % right | pass | fail |
|---|---|---|
| one operation, 22 kinds | 75 | 50 |
| two / three in a row | 60 / 45 | 40 / 25 |
| the search finds the list, one / two / three operations | 50 / 30 / 15 | 25 / 12 / 5 |
| of the lists that give every shown pair, right | 80 | 60 |
| rules written by others, one / two / three operations | 50 / 30 / 15 | 25 / 12 / 5 |

- **Added, after learning:** the same exam on BARC grids, which neither half learns. One operation, 22 kinds, falls by at most 5 points: pass. By more than 10: fail.
- Counts on evaluation tasks are given twice: all, and without the nine tasks whose rule a known task has (`KNOWN_RULE` in `known_lists.py`) and the near twin `d017b73f`.

### 6.2 New section, best setting, before about 04:30

`neo_on_arc_rearc_bank_all6_known_arc_s42`, compared with `neo_on_arc_rearc_bank_all6_s42`. One seed; values in between are undecided.

| when | what | pass | fail |
|---|---|---|---|
| condition | 22 kinds, new grids | 75 | the rest is not read |
| condition | known tasks' new grids | 60 | the rest is not read |
| before learning | `exam.py` on inputs of evaluation tasks | the table above | the table above |
| before learning | eleven named tasks, side number | 5 | 2 or fewer |
| after learning | fall of the 22 kinds, same programs, same new grids | at most 5 | over 10 |
| after learning | fall of the known tasks' new grids | at most 5 | over 10 |
| after learning | score below the comparison run, points | at most 4 | over 7 |

If the comparison run itself has under 65 on the known tasks' new grids (command 3 measures it), the 60 has to be set again before the new run is measured, and that has to be noted.

### 6.3 What may be written after a pass

- "Programs of operations that we chose keep their meaning on tasks the network has never met."
- Not: "NEO composes by itself." Our search finds the list. When the network reads three pairs of a two-step rule at once it is right in 0 to 2% [r].
- Not: "one code means one thing." The meaning tested belongs to six codes together.

## 7. What the user must be told

1. The plan was taken in changed form: base setting first, many more questions, a control, no pieces.
2. The first training runs since 22:01 and has seen no evaluation task. Its first start at 21:57 failed for lack of memory. The other prepared launchers had the same fault, now repaired.
3. The question before learning is already answered yes for the base setting, on tasks from another collection. The new question is whether the meaning lasts while new tasks are learned.
4. No gain in score is expected from this. We chose the operations, and our search joins them.
5. The open question that matters most afterwards: can a missing step, learned from one new task, be used again in another? That is what leads from 11 tasks to the other 389.
6. Two decisions depart from written rules: the best run continues although colour exchange missed its mark at epoch 100 (42.5 of 60), and the eleven named tasks no longer decide the next start.
7. Measuring jobs slowed the best run on GPU 1 this evening, from about 150 to about 450 seconds an epoch for a while [r]. It is back at 97.

## 8. Files for the repository

By `git apply --index` of `tree.patch` (17 files, sha256 fd7a88ac…), after the merge of 87d05b4:

- `scripts/arc/external/`: `mdlarc_neo_held.sh`, `mdlarc_neo_known_run.sh`, `mdlarc_neo_replay_run.sh`, `mdlarc_neo_known_base.py`, `mdlarc_neo_known_base_run.sh`, `mdlarc_neo_known_base_start.sh`, `reserve/sitecustomize.py`
- `scripts/arc/lists/`: `after_training.sh`, `exam.py`, `exam.sh`, `exam_paper.py`, `exam_paper.json.gz`, `operations_on_new_tasks.py`, `reference.py`, `measure_operations.py`, `kept_tasks.py`, `run.sh`

Not `launcher/launcher.patch`, which `tree.patch` replaces, and not `mdlarc_neo_hold.py`.

Reports and results, by copying (`$N` as in section 4.2):

    D=docs/reports/2026-12-25-new-tasks; mkdir -p $D/checks
    cp $N/judge/DECISION.md $D/README.md; cp $N/exam/report.md $D/exam-before-learning.md; cp $N/pieces/RESULT.md $D/pieces.md; cp $N/pieces/MARKS.md $D/pieces-marks.md
    cp $N/base/REPORT.md $D/base-setting.md; cp $N/base/MARKS.md $D/base-setting-marks.md; cp $N/launcher/report.txt $D/launchers.txt
    cp $N/judge/{count_batches,twins_inside,own_ops,own_ops_check,ask_barc,pieces_check}.py $N/judge/*.log $D/checks/
    cp $N/base/out/{reference,operations_on_new_tasks}-*.json $N/exam/out/exam-*-short.json docs/reports/neo-on-arc/

The commands inside the copied reports still name the temporary folder. The commands in section 4.2 are the ones to use.

## 9. What failed or was not checked

- My first own version of "paint between" did not agree with the project's definition, so that kind is not among my 12.
- I repeated the part with one operation only. Rows, the search and the rules written by others are read, not repeated.
- I tested the counter on one or two epochs of each run, not on all 330.
- The exam's run without practice is `neo_on_arc_base_all6_s42`, which had no practice of turns either. The new control had. So the exam has to be run on the new control too before the 22 kinds alone get the credit.
- The merge was tested on 9a204ab without the changes that are still open in `docs/`.
- Memory of the best setting without evaluation tasks is taken from the run on GPU 1 (43.1 GiB reserved), not measured for itself.
- All hours are estimates.
