# Marks of neo_on_arc_rearc_cutbank_all6_s42

Three parts: the marks that count; what was changed against the judge's text, when and why; the judge's text, word for word. `marks.py` carries out the first part. Everything here was written before the start of the run (27 December 2026, 00:06 KST).

## 1. The marks that count

One seed. "Now" = the finished runs s42 / s43. "No practice" = `neo_on_arc_rearc_all6_s42`. All measured on the exams of this package.

**How it is measured.** `exam_cut.py` asks seven exams, about one and a half minutes and 2 GiB a network. In each: 16 questions an operation, on RE-ARC grids no run was trained on, of tasks that never meet the operation, with one fixed program an operation, read on foreign grids; and 16 pairs of each of the 93 tasks, step by step, with programs read on other tasks' grids. **Every number is the mean of the seven exams.**

A task counts as SHARED only when all three hold:
- Its list is right on 8 of 16 unseen grids, with programs read on other tasks' grids.
- Every operation in the list is right, with its one fixed program, on three quarters of the foreign grids asked.
- Another such task uses one of its operations.

**After the run**

| Mark | Now | No practice | Pass | Fail | A perfect network |
|---|---|---|---|---|---|
| 1, main: SHARED tasks, of 93 | 17.3 / 16.6 | 10.6 | 55 or more | under 38 | 93 |
| 2: the 37 pieces, one fixed program each, % right | 29.9 / 30.6 | 24.3 | 78 or more | under 54 | 100 |
| 3: the 14 kept kinds (28 operations) | 92.4 / 89.8 | 36.7 | 80 or more | under 65 | 100 |
| 4a, does practice spread: 8 kept-back pieces | 2.0 / 1.3 | 2.8 | 15 or more | under 8 | |
| 4b, the same: 11 of our kinds that are not practised | 93.8 / 93.0 (practised there) | 17.7 | 35 or more | under 28 | |
| 5: ARC, 400 evaluation tasks, two attempts, 80 views | mean 69.2 | mean 66.4 | up at 73.2 | down at 65.2 | |

- Between pass and fail a mark is open. For mark 5 everything between 65.2 and 73.2 is "kept", with no claim.
- A "fail" in 4 means only that practice does not spread, which the judge expects. A network without any spread already reaches up to 3.8% in 4a and 21.5% in 4b, because practised operations in other colours or from another side give some of the answers. Only a pass says something.

**What may be said**
- "Operations are shared between DIFFERENT rules" only if, in more than half of the seven exams, at least one operation runs in two different lists of counted tasks AND at least one SHARED task has two steps or more. Now: 0.0 and 0.0 (s42), 0.3 and 0.1 (s43), no practice 0.3 and 0.1; a perfect network 20 operations and 12 tasks. 81 of the 93 lists are one operation, and a network that never writes two steps can reach 68 SHARED tasks.
- Otherwise only: "N tasks are written with fixed programs that also write another task with the same rule."
- In the first sentence, if mark 1 passes only through tasks with the same rule (the count "SHARED with a task of another rule" under 55), through twin tasks of the project's file, or through pieces of more than 10 lines. A perfect network has 42, 78 and 54, so the first is almost sure to have to be said.
- Beside mark 1 also: operations that run anywhere, tasks whose operation has three or more users. Beside mark 2: the same without the pieces 8, 10 and 39, which on 90, 69 and 75% of their practice grids do what one of our practised kinds does.
- The pieces come from hand-written solutions (Hodel's RE-ARC verifiers).

**Look at epoch 50** (finished run at the same epoch in brackets). Stop if one holds:
- ordinary answers wholly right under 12.3% (15.8)
- fewer than 300 codes evenly used (470)
- the 14 kinds under 25 (41.8)

**Look at epoch 100.** Stop if one holds:
- ordinary under 21.6% (26.9)
- the 14 kinds under 45 (61.1)
- the 37 pieces under 34.5%, which is ten points above the finished run's 24.5

By an estimate (not measured) a sound run stands at about 47 to 53 in the 14 kinds at epoch 100, because it has asked only 9,100 to 11,100 questions about each of them by then, where the finished run had asked 14,000. A value just under 45 is therefore a weak reason to stop; one under 40 is not.

**If a look fails**
- Only the ordinary share fails: the next try uses weight 0.25.
- Only the pieces fail: the next try uses only pieces of at most 10 lines.
- Each is a new run with new marks.

**What the result means**
- 1 and 2 pass: a list chosen by a program can replace ours. Next is a second seed.
- 2 passes, 1 fails: `marks.py` prints two counts, SHARED with only the first condition (the lists are written on the tasks' own grids) and with only the second (the operations run anywhere). If the first is the smaller, look at reading. If the second is the smaller, the operations are not steady enough yet: more practice, not reading.
- 2 fails, 3 passes: long rules do not become fixed programs with this practice. Go to smaller steps with a small context.
- 3 fails: the list is too wide for the time.

## 2. What was changed, and why

**27 December, 00:47 KST, the lead, before the start.** The lines of mark 1 go from 40/28 to 55/38 and those of mark 2 from 71/51 to 78/54. On the repaired exam a perfect network reaches more than on the faulty one, so the old lines had become easier than the judge meant them; these are as hard as his were. No other line is touched. Where the text below speaks of 40/28 and 71/51 this goes before it.

Changed by the repairer after two checks, 27 December 2026, 00:06 KST, before any training of this run was started (only test starts of a few epochs under other folders, removed again). No line was lowered.

| What | Before | Now | Why |
|---|---|---|---|
| Practice grids of the pieces | 13.7% of them had an answer that hangs on the order of a set in Python's memory; 34% of the drawn questions were not told by their pairs | only grids with one answer; 0 of 1480 drawn questions not told | the network was asked for things nobody can know, and the shares rule gives most practice to what stays wrong |
| Practised list | 52 operations, 38 pieces | 51, 37: piece 58 off | it joins THE 8 with THE 2; of 14,044 grids 103 have one of each |
| Exam | 150 of 608 questions about practised pieces had such an answer, 52 of 228 pairs to read too; a perfect network could reach 83.3% in mark 2 | none; 100% | a middling result could not be read |
| Tasks counted | 95 with 44 operations | 93 with 43 | the two tasks of piece 58 (d4a91cb9, a2fd1cf0) |
| A step that rightly changes nothing | counted as wrong; a perfect network got 88 of 95 | asked like every other step; 93 of 93 | e179c5f4 and 913fb3ed could never pass, and five tasks lost their partner |
| Number of exams | one | the mean of seven | one exam moves mark 1 by about 2 today and by about 4 near the line of 40 |
| Mark 4a | 11 kept-back pieces | 8, without 7, 11 and 64 | the judge's own two conditions for a kept-back operation (a practised one does the same on at most 35% of its grids, and it does the same on at most 20% of a practised one's) were only checked in one colouring and direction; training shows all |
| Mark 4b | 13 kinds | 11, without "enlarge as many times as there are colours" (it is piece 39) and "paint the cells of no solid 2x2" | the same condition: practised operations answer 100% and 68% of them |
| Beside mark 1 | counts without the file's twins | also operations in two different rules, SHARED tasks of two steps, tasks that share with another rule | mark 1 could pass with no operation in two different rules, and nothing followed from it |
| "2 passes, 1 fails" | always "look at reading" | decided by two counts | operations right on two thirds of foreign grids give the same picture, and then practice is the answer |
| Mark 2, the lines | 65 and 45, with the finished runs at 23.8 / 24.5 | 71 and 51, with the same networks at 29.9 / 30.6 | without the questions nobody can answer the same networks score six points more; the lines go up by the same six, so that the run has to gain as much as the judge asked |

**The other lines are the judge's: 40/28, 80/65, 15/8, 35/28, and ten points at epoch 100.** On the new exams the finished runs and the run without practice stand within 2 points of the old values there (mark 1: 17.3 / 16.6 for 17 / 15), except the run without practice in marks 3 and 4b (36.7 for 40.8 and 17.7 for 19.6).

**What has to be known about marks 1 and 2.** The judge set 40 of 95 tasks and 65% as if a perfect network reached 95 (his table of ceilings) and 100. In the faulty exam it reached 68 tasks and 83.3% with the likeliest guess, and 45 to 60 tasks and 75.3% without guessing. In the repaired exam it reaches 93 and 100. So the lines now ask what the judge meant, and that is easier than what his numbers would have asked in the faulty exam. Lines as hard as those, scaled by what can be reached, would be 55 and 38 tasks in mark 1, 78 and 54% in mark 2. A pass below these four numbers has to be reported with this sentence; `marks.py` prints it.

Not changed although a checker asked for it: the stop line of 45 for the 14 kinds at epoch 100. The mean of seven exams takes away most of the chance in it, and the estimate stands beside it.

## 3. The judge's text of 26 December 2026, word for word

It holds only where part 1 says the same.

Fixed before the run. One seed.

**HOW IT IS MEASURED**
`exam_cut.py` takes about one minute and 2 GiB a network. It asks 16 questions an operation, on RE-ARC grids no run was trained on, of tasks that never meet the operation. `judge_run.py` then counts.

A task counts as SHARED only when all three hold:
- Its list is right on 8 of 16 unseen grids, with programs read on other tasks' grids.
- Every operation in the list is right, with its one fixed program, on three quarters of the foreign grids asked.
- Another such task uses one of its operations.

**AFTER THE RUN** (now = finished runs s42 / s43; "no practice" = `neo_on_arc_rearc_all6_s42`; all measured tonight)

| Mark | Now | No practice | Pass | Fail |
|---|---|---|---|---|
| 1, main: SHARED tasks, of 95 | 17 / 15 | 11 | 40 or more | under 28 |
| 2: the 38 pieces, one fixed program each, % right | 23.8 / 24.5 | 22.7 | 65 or more | under 45 |
| 3: the 14 kept kinds (28 operations) | 93.8 / 91.3 | 40.8 | 80 or more | under 65 |
| 4a, does practice spread: the 11 kept-back pieces | 1.7 / 1.1 | 3.4 | 15 or more | under 8 |
| 4b, the same: our 13 kinds not practised (29 operations) | 92.2 / 93.1 (practised there) | 19.6 | 35 or more | under 28 |
| 5: ARC, 400 evaluation tasks, two attempts, 80 views | mean 69.2 | mean 66.4 | up at 73.2 | down at 65.2 |

- Between pass and fail a mark is open.
- For mark 5 everything between 65.2 and 73.2 is "kept", with no claim.
- A "fail" in 4 means only that practice does not spread, which I expect.

**ALWAYS SAY BESIDE MARK 1**
- Operations of the list that run anywhere: now 9 and 8 of 44.
- Shared tasks without twin tasks: now 11 and 9.
- Tasks written with operations of at most 10 lines only, tasks whose operation has three or more users, tasks with two or more steps.
- If mark 1 passes only through twins or through pieces of more than 10 lines, say so in the first sentence.

**LOOK AT EPOCH 50** (finished run at the same epoch in brackets). Stop if one holds:
- ordinary answers wholly right under 12.3% (15.8)
- fewer than 300 codes evenly used (470)
- the 14 kinds under 25 (42.0)

The pieces are only reported (15.0).

**LOOK AT EPOCH 100.** Stop if one holds:
- ordinary under 21.6% (26.9)
- the 14 kinds under 45 (58.3)
- the 38 pieces under 29, which is ten points above the finished run's 19.1

SHARED tasks are only reported (5).

**IF A LOOK FAILS**
- Only the ordinary share fails: the next try uses weight 0.25.
- Only the pieces fail: the next try uses only pieces of at most 10 lines (55 tasks with 26 operations).
- Each is a new run with new marks.

**WHAT THE RESULT MEANS**
- 1 and 2 pass: a list chosen by a program can replace ours. Next is a second seed.
- 2 passes, 1 fails: the operations exist but do not work on the tasks' own grids. Look at reading, not at practice.
- 2 fails, 3 passes: long rules do not become fixed programs with this practice. Go to smaller steps with a small context.
- 3 fails: the list is too wide for the time.
