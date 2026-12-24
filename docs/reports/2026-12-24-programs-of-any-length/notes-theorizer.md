# Finding the grids in between (24 December 2026, 19:28 KST)

Question: an ordinary ARC task shows only its first and last grid. How can it be written as a list of shared operations, without names and without hand-written traces?

Every claim is marked **measured** (here, on neo_on_arc_base_spliced_off_s42, one seed, base setting), **read** (in the records; RL = line of docs/research-log.md, DEC = line of docs/decisions.md in /home/minjun_dev/toy-NEO) or **guess**. Square brackets are 95% intervals over tasks. "New grids" are RE-ARC grids of the same task that were never trained on. The repository, the frozen trees and the runs were not changed. No evaluation task was used. Hand-written RE-ARC programs were used only to count and to judge, and to make the shown grids of the built questions; never as labels of codes.

Words used below. **Bank**: the 52 operations practised alone (7 turns, 45 exchanges of two colours), each with six fixed codes. **Stored program**: the codes a training task's own pairs give. **Straight**: today's way, the program read directly from first and last grid. **From the others**: each demonstration is answered with the codes of the other demonstrations.

## 1. Answer

1. Searching one step works when the step is an operation the executor can really carry out on any grid, that is, one practised alone (bank). It then recovers almost all that can be recovered: 2.1% to 14.0% of new grids, where the plain rule without the added operation reaches 15.3% (measured, section 3).
2. It does not work yet on ordinary tasks, for three separate reasons, all measured:
   - Few tasks are two known steps. With perfect hand-written operations, 28 of 400 training tasks (7%) are one or two steps out of the bank and other tasks' whole rules (section 2).
   - A stored program is not yet an operation. On the inputs of other tasks it is right in 6.1% (section 4).
   - Trained demonstrations cannot refute a wrong split, because the executor recognises the grid (section 5).
3. So the order of work should be: first make operations that run on any grid (practise alone), then search, then sleep. Search before that finds wrong lists and would teach them.

## 2. How much is there to find? Exact counting, no network (measured)

Hand-written programs as operations: the bank and the whole rule of every other training task, tasks with the same rule left out. Chosen on the demonstrations, judged on the test pair and 16 new grids (right = 90% or more).

| 400 training tasks | tasks |
|---|---|
| one known operation | 7 |
| some chain of two known operations gives every demonstration | 73 |
| of these, some such chain is right on new grids | 21 |
| of these, only wrong chains | 52 |

- Passing chains: 106 right, 432 wrong. So with perfect operations and about 3 demonstrations, most chains that pass are still wrong. Drawing one passing chain at random is right in 13.4 of the 73 tasks; preferring chains with a bank operation, 15.4; preferring the operations most tasks use, 13.1.
- Two demonstrations are too few: 0 of 9 tasks right; three: 15 of 45; four: 4 of 13; five: 2 of 6.
- Examples: 28bf18c6 = crop the object, then repeat it; f25fbde4 = crop, then double; a5313dff = fill (rule of 00d62c1b), then exchange 1 and 4; 1b2d62fb = rule of 94f9d214, then exchange 2 and 8.
- Consequence: whole rules of other tasks are the wrong size for operations. Parts smaller than a task are needed for more than 7%. (Read, agrees: grid-only steps with shared operations cover at most 9.8% of ARC, RL 878.)

## 3. Built questions: one pair shows rule and bank operation together (measured)

780 questions from 69 tasks, 3 demonstrations, 6 new grids each. Search: undo each bank operation on the shown outputs (operation last) or run it on the shown inputs (operation first), read the rest, score by the likelihood of each demonstration from the others, minus ln 104 for naming one of 104 places. About 83 to 98 places remain.

Exchanges and the turns with codes of their own (2, 4, 5), 328 questions:

| | demonstrations trained on | demonstrations never trained on |
|---|---|---|
| right operation chosen | 93.0% | 86.0% |
| of it, in the place where it was built / in the other place | 44.5 / 48.5 | 42.4 / 43.6 |
| wrong operation chosen | 1.5 [0, 4] | 11.9 [7, 17] |
| another operation gives every demonstration | 4.6 [2, 8] | 0.0 |
| the built split gives every demonstration | 79.0 [69, 88] | 3.0 [0, 8] |
| new grids right: straight | 2.5 [1, 4] | 2.1 [1, 4] |
| new grids right: search | **14.0 [8, 20]** | **14.0 [8, 20]** |
| new grids right: split told | 15.0 [9, 22] | 14.9 [9, 22] |
| the plain rule alone (ceiling) | 15.4 [9, 22] | 15.3 [9, 22] |
| only where the plain rule is right: straight / search | 12.2 / 82.2 | 13.6 / 83.1 |

- Tasks that never met the operation in training (118 questions, new demonstrations): straight 0.6, search 13.6 [6, 21], ceiling 16.4.
- Rule then operation and operation then rule do equally well (14.2 and 13.8, trained demonstrations).
- "Built place" and "other place" are often both correct descriptions: "rule, then operation" equals "operation, then the rule seen in another view". Section 6 says why this matters.
- Accept by likelihood, not by "every demonstration exactly right": on demonstrations never trained on the exact rule keeps the straight program in 95% and gets 5.5%.
- **Failure:** the four turns that share codes (1, 3, 6, 7). The executor carries them out in 3 to 5%; the search then picks a wrong operation in 92 to 93% and gets 0.0%. The exact rule would keep the straight program there: safe, no gain. An operation that cannot be told apart in the codebook must not enter a search.

**Caveat.** The bank was practised beside tasks in training. "Never trained" holds for the shown grids and, in the never-met rows, for the pairing; it does not hold for the operations.

## 4. Stored programs of other tasks used as operations (measured)

- Right on the task's own trained pairs 84.5%, own new grids 15.9 [13.8, 18.2], **inputs of other tasks 6.1 [4.7, 7.4]** (truth = the task's hand-written program, for counting). 26 of 397 programs are right on a quarter or more of foreign inputs, 7 on half or more; those 7 are the pure turns and exchanges.
- The 106 true chains of section 2, run by the network with the true grid between: 28 chains in 8 of 21 tasks give every demonstration.

## 5. Ordinary training tasks with their real demonstrations (measured)

**Bank operation + rest, 380 tasks.** The straight program gives every demonstration from the others in 74.5% [70, 79]: the demonstrations were trained on. In 49.7% of tasks some split does as well, 3.5 splits a task.

| how the split is accepted | tasks split | new grids right, all tasks | on the split tasks: split / straight |
|---|---|---|---|
| never (straight) | 0 | 15.8 [13, 18] | |
| likelihood minus ln 104 | 3 | 15.8 | 0.0 / 0.0 |
| gives every demonstration | 16 | 16.0 | 10.4 [1, 23] / 6.2 [1, 15] |
| the rest looks like a stored program | 127 | 12.7 [11, 15] | 17.2 / 26.5 |

**Both steps known.** For 127 of 380 tasks a bank operation plus the stored program of another task gives every demonstration. New grids right: 14.3 [11, 19], straight 26.5 [21, 32] on the same tasks; better in 10 tasks, worse in 51. For 8 of the 127 an exact split with a bank operation exists. For 191 tasks one stored program of ANOTHER task alone gives every demonstration (16.6 against 19.8 straight).

**Whole search by the network alone** (first step: any stored program of another task or any bank operation, really written out; second step: the four stored programs whose codes look most like the rest, or a bank operation):

| | 17 tasks known to be two steps | 32 tasks drawn at random |
|---|---|---|
| a chain of two known steps gives every demonstration | 16 | 17 |
| such chains a task (mean) | 20.7 | 23.9 |
| tasks with a true chain among those kept (at most 16) | 6 | 0 |
| likeliest chain is true | 4 | 0 |
| new grids, tasks with a passing chain: chain / straight | 3.1 / 14.6 | 6.9 / 14.7 |

So yes, many are split into two known operations; no, the splits are not right on new grids. Even the four true splits (4c4377d9, 6fa7a44f, 8be77c9e, a5313dff) give 0 of 6 new grids, because the stored programs do not carry over.

**Why wrong ones pass: the executor recognises trained grids.** Programs of 20 random other tasks, 200 tasks:

| shown grid | the task's OWN output comes out although another task's program is given | other programs, of 390, that give all shown grids |
|---|---|---|
| trained | 3.2% [2.2, 4.2] | 5.3 a task |
| new | 0.4% [0.2, 0.7] | 0.2 a task |

**The same search with demonstrations never trained on** (20 of the known two-step tasks, small sample): chains giving every demonstration remain in 4 tasks only (163 chains, 149 of them in b9b7f026, whose answer is one cell). The likeliest chain is true in 2 tasks (4c4377d9, 6fa7a44f), a true chain was among those tried in 8. New grids: likeliest chain 15.0%, straight 16.7%. Wrong passes mostly vanish; nothing is gained, because the steps do not carry over (section 4).

**Limits of the whole search.** In 12 of these 20 tasks no true chain was tried: the true second step was not among the four stored programs that looked most alike, or it does not run. The straight program of a random task was itself trained on its demonstrations, so comparisons on trained demonstrations favour it.

## 6. The design that follows

**Fit cannot choose a split; sharing must.** For an operation that can be undone, the rest is always a well-defined rule, so no demonstration can refute the split. In section 2 most chains that pass are wrong as well. What separates "exchange, then a rule nobody else uses" from "one rule" is only the price of the second. The price must therefore sit on operations that ONE task uses: an operation already used by other tasks costs its name (ln N), a private one costs its full description (guess; no such price on new storage has been tried on ARC, read in design/pressure/tried/NOTES.md, which also notes that the price on use tried earlier taxes sharing instead).

1. **Admission.** Something counts as an operation only if it runs on grids of other tasks. Practise operations alone, on other tasks' grids. Measured: practised ones run at 99.9% (exchanges), stored programs at 6.1%. Without a truth for a stored program, a test could be whether codes read from two halves of its demonstrations agree on foreign grids (guess).
2. **Waking, one step at a time.** Read the straight program. Then search one step: forward from the input with every admitted operation, backward from the output only with those that can be undone. Read the rest. Score the whole task by likelihood from the others, minus the price above. Take a list only if the rest is itself shared, and with three demonstrations or more; otherwise keep length 1, which is today's model and loses nothing. Repeat on the rest for more steps.
3. **Demonstrations used to judge must not have been trained on.** Search half of the tasks with a network trained on the other half, or keep one demonstration a task out of training. Otherwise section 5 repeats. The demonstrations of evaluation tasks are the difficult case if they are trained on too (guess).
4. **Sleep.** Retrain on the found lists with their written middle grids, on single practice, and on dreams: chains of admitted operations run by the executor, whose middle grids are known for free. Read: dreams lifted long programs in the small world (length 5, 6, 8, 10 from 44, 34, 22, 6 to 56, 49, 38, 23%), but wrong programs that pass rose from 24 to 36% (RL 178); dreams mixed with verified real pairs did better (RL 193); replay by dreams keeps old knowledge (98.2 against 15.8%, RL 377); one sleep cut new codes from 150 to 49 (RL 367).
5. **The programmer writes one operation at a time from (current grid, target).** It cannot today. Measured: on the built questions the straight codes put the true operation among the first five of about 44 to 50 in 0.8 to 5.9%, below chance (10 to 12%). It must be trained, and the material needs neither names nor traces: join a bank operation to a real pair, give only first and last grid, and ask for the codes the operation has alone, then for the grid between.

**What to do first (guess at the most useful step).** Point 5 inside a training run, tested on the built questions with never-met pairings. Go on if the true operation is among the first five in 80% or more and the search with those five alone keeps the 14.0% of section 3. Stop if it stays near chance. Separate codes for turns 1, 3, 6, 7 are needed first.

**What not to repeat (read).**
- Choosing middle grids by distance to the target: threw away the right first step (RL 765); in the small world width 4 by distance was worse than width 1 (RL 169, DEC 49).
- Search over a small codebook without new operations: 2.9% and almost no new program (RL 654, 657); every program of one code 1.0%, up to two codes 1.4% of 210 evaluation tasks (RL 873); 740 times more search did not help (DEC 235).
- A price on length for each pair apart: 0.4 to 0.7% on Compositional-ARC (RL 903). One theory for the whole task, at most three codes, 0.5 nat a code: 72.2 and 59.0% (RL 905, 912).
- Two-step pairs without single practice: 0.0%; with it 81.5% (COGITAO, RL 911).
- In the small world the right program runs at 92 to 97% at length 8, but the search finds 30 to 42% (RL 173): there the finding, not the running, was the limit. In ARC today both are.

## 7. Cost

All times were taken while GPU 0 was shared and 91 to 97% busy, with at most 12 GiB here; alone it should be faster (not measured).

| | seconds a task |
|---|---|
| one-step search with the bank, middle grids really written (24 tasks, 75 places, 306 grids) | 9.6 (writing 8.5, reading 0.4, asking 0.7) |
| every stored program and the bank as first step, then a second known step (random tasks) | 36.6 |
| today's evaluation: 400 tasks, 80 views, 931 s (read in the run's log) | 2.3 |

- 400 tasks in 30 minutes = 4.5 s a task. After today's evaluation about 2.2 s are left. The full one-step search takes 64 minutes for 400 tasks and does not fit; the search with stored programs takes about 4 hours.
- Exchanges that touch no colour of a grid need no writing: 37% fewer grids (counted).
- Five operations proposed by the programmer, both places, 3.3 demonstrations: about 33 grids, about 1.1 s a task at the measured rates (calculated). That fits. So point 5 of section 6 is also what makes the time limit possible.

## 8. Checks, failures and limits

- This engine gives the same answers as the repository's tool in 360 of 360 questions; the greedy writer and the teacher-forced check agree on 99.1% of 440 grids, both 18.4% right.
- Failures: turns 1, 3, 6, 7 (0.0%); no gain on ordinary tasks in any form of the search, a loss when "looks like a stored program" is the reason to split; the whole search finds true chains in 6 of 17 tasks and none of them helps.
- One seed, base setting, where only 16 to 18% of new grids are right at all; every absolute number is held down by that ceiling. The random sample of the whole search is 32 tasks, the search with new demonstrations 20.
- Not tested: more than one searched step on ARC, any training, sleep, the price on private operations inside training, the best setting (67.5).
- Nothing was pushed: all files are in this scratch folder, outside any repository.

## 9. Files in this folder

engine.py, split.py, run.sh (tools); ceiling.py, ceiling.jsonl (section 2); built.py, read_built.txt (3); foreign.py, known.py, known.log (4); ordinary.py, read_ordinary.txt, read_ordinary2.txt, full.py, read_full.txt, recognise.py, full_new.py, read_full_new.txt (5); guess.py, guess.txt (6); speed.py, speed.log, cost.py (7); check.py, check_write.py, check_write.log (8). Run: `bash run.sh neo_on_arc_base_spliced_off_s42 <script>`.
