# The new-tasks training in the base setting: ready to start, and worth GPU 3 tonight

25 December, KST. Everything named here is in this folder unless a full path is given. The marks are in MARKS.md; they were written at 20:50, before there was any result, while a first test with small batches was still compiling.

## 1. Conclusions

1. It is ready. One command waits for room and starts the training (section 2). It is the finished run with the 22 practised operations, without the demonstrations of the 400 evaluation tasks and with nothing else changed.
2. No evaluation task is in it. Over four whole epochs of real batches (0 and 150 to 152, 22,176 sequences) none belongs to an evaluation task (counted). The practice and the spliced sequences take their grids from
   training material only, so nothing had to be rebuilt. The same check finds all 1,363 demonstrations in the finished run, so it can see them.
3. It takes about 3 hours for the training alone on a card and up to 5.5 beside other jobs, 55 GiB (estimated from the finished runs). The second stage takes 2.2 to 4 hours more.
4. I would give it GPU 3 tonight, before the colour run. Reasons in section 6. The colour repair has a working version by now, so this is a question of order, not of either or.
5. Three marks of the plan do not carry over to the base setting. One of them would have stopped the reading of every result: the plan wants 60 % of the known tasks' new grids, and the finished base run has 24 (measured tonight).
6. The strongest thing it can say is not the count of eleven tasks. Operations are right on 81 and 83 % of grids of the evaluation tasks in the finished runs, 15 % without practice (measured tonight, 880 questions). Those runs had
   learned the demonstrations. If the new run stays near 80 without having seen them, the meaning of the programs reaches tasks the network never met.

## 2. How to start it

The commands, in this order. Each one waits by itself; the second and third can be given at the same time as the first.

    B=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/new_tasks/base; K=neo_on_arc_base_spliced_off_bank_all6_known_arc_s42
    # first half: 907 known tasks and practice, 330 epochs, then the 400 are read without learning
    nohup bash $B/start_held_base.sh $K 3 56 known > $B/start_known.log 2>&1 &
    # second half: starts by itself when the first has its network and has finished its evaluation
    WAIT=86400 nohup bash $B/start_held_base.sh $K 3 56 new > $B/start_new.log 2>&1 &
    # the control without the 22 kinds, first half only: in the morning, on whichever card is free. It does not start in a pause of another training there (tested on all four cards)
    nohup bash $B/start_held_base.sh neo_on_arc_base_spliced_off_all6_known_arc_s42 "0 1 2" 56 known > $B/start_control.log 2>&1 &

"3" is the card. It needs 58,600 MiB free and no other training there. The user's two older jobs on GPU 3 hold 24 GiB, which leaves room for this run and about 14 GiB for small tests, but not for a colour run (37 GiB) beside it.
The pid of the training is printed in the log of the starter. The second command must be given after the first training has made its folder or with it; if the first breaks off without a network it says so and ends.

Measuring, after the first half (8 GiB; can run beside the second half):

    T=$B/tools/lists; O=$B/out
    bash $T/run.sh $K 3 measure_operations.py 40 --out $O             # condition 1, 5 minutes
    bash $T/run.sh $K 3 reference.py --out $O                         # condition 2, the known tasks' new grids, 2 minutes
    bash $T/run.sh $K 3 operations_on_new_tasks.py 40 --out $O        # the operations on grids of the evaluation tasks' demonstrations, 1 minute
    bash $T/run.sh $K 3 library_bank.py --out $O && bash $T/run.sh $K 3 known_lists.py 0 --out $O       # the eleven named tasks
  after the second half:
    bash $T/run.sh ${K}_learned_replayed 3 measure_operations.py 40 $K --out $O           # do the old programs still do their operations?
    bash $T/run.sh $K 3 kept_tasks.py --out $O                        # the known tasks before and after

## 3. The control

The control is the same training without the 22 practised kinds, neo_on_arc_base_spliced_off_all6_known_arc_s42. It keeps the third of the sequences with a turn, a mirror or a colour exchange added ("spliced off").
The other choice, no practice of any kind, is the wrong one for the claim:
- It differs in two things at once, so a difference could come from either.
- Its counterpart that learned all tasks at once does not exist with this code, so the later score would have nothing to be compared with. The one with "spliced off" exists.
- "Spliced off" is the harder control: turns 2, 4, 5 and colour exchanges have a meaning there too (99 to 100 %). None of the eleven named tasks can be written with turns and exchanges alone, so every named task
  that the run writes and the control does not is due to the 22 kinds.
What it cannot say: whether practice of any sort is needed. That is a broader question and none of the plan's claims rests on it. The control needs its first half only (2.6 to 5 hours).

## 4. What was checked

| check | result |
|---|---|
| task file | 907 known tasks, 4,082 pairs. With the 400 evaluation tasks (1,363 demonstrations) it is exactly the file of the finished run |
| specification, theirs against ours | only the name of the run, the name of the evaluation, and which file the evaluation reads |
| code | all files as in the finished run, except the one with the switch that keeps the codebook, which changes nothing when it is off (checked) |
| batches of the first half, epochs 0, 150, 151, 152 | 5,544 sequences an epoch, 0 of an evaluation task. Hashes of all different pairs f89f5069d6745622, 1e3e4fdf8be484e4, e14071449ebe0bb0, 10c121963912c76b; of the evaluation pairs 73bb150f238b22c0 |
| pairs in them that equal an evaluation pair up to a turn and the colours | 9 to 11 of 1,363 demonstrations and 2 of 419 tests. They come with known tasks that are twins of an evaluation task (40853293 is 070dd51e, db695cfb, caa06a1f), as in every run so far, and with two or three tiny grids by chance |
| the control's batches, epoch 0 | 4,032 sequences, 0 of an evaluation task, hash 3e91de895b5b1d6b |
| the same check on the finished run | 1,883 sequences, 1,363 of 1,363 demonstrations: the check sees them |
| the bank's grids | 1,738 grids of 328 training tasks, no evaluation task |
| the grids of the spliced sequences | 5,364 grids of 726 known tasks, no evaluation task. In the second half, where the evaluation tasks are in the file, still none (counted) |
| every question the practice can ever ask | 193,483 of the bank and 163,565 turns and exchanges: 7 equal a demonstration of an evaluation task (all with inputs of 4 to 9 cells), none a test |
| second half, epoch 0 | the very same batches as the finished run's first epoch (hash 570c6997e7521ef7): all 1,363 demonstrations, no test output in the task file |

Known tasks that share a rule with an evaluation task are left in on purpose: the plan names nine and counts with and without them.

A small run of both halves with the real files, the real code and the real launcher, on GPU 3 between 20:55 and 21:30, in try/ (batches of 4 and 8 instead of 32, 2 views instead of 80):

- First half, 2 epochs of 63 updates, as counted beforehand. Loss 1.76 to 0.73, no invalid number. The log has the practice, the spliced sequences and the codebook.
- Its evaluation reads the 400 evaluation tasks from the file without test outputs and writes a score file. 0 of 400 after 126 updates, as it must be; nothing follows from it.
- Second half, 1 epoch of 170 updates from that network. The loss goes on where the first half ended (0.65 to 0.57), so the network was really taken over. The practice goes on (3 questions beside every batch of 8).
- The codebook after the second half is the one from before, number for number: codes, the matrix that hands them to the network, the empty code and the centre. 87 of the 91 other weights changed, and so did the
  matrix by which a pair chooses its codes. That is as intended, but it means that the same pair may write other codes afterwards; the marks therefore use the programs that the first network wrote.
- The launcher refuses: a name outside the pattern, GPU 4 to 7, a run that exists, a card with too little memory or with another training, a second half without a first network. The starter sees the three long trainings
  as holding their cards also while they change from training to evaluation, so it cannot slip in there.
- The second half's evaluation also ends with a score file (0 of 400, as expected).
- The measuring tools run on the small networks: the known tasks before and after, the operations, and the same with the programs of the first network. The exam of the eleven named tasks ran on a stand-in, the finished network
  with the new run's files, and with the demonstrations put in the place of the tests, so that no test grid was opened: 5 minutes for eleven tasks. For 8 of the 11 a list was found that gives every demonstration.
  That network had learned these demonstrations, so 8 is an upper limit and not a forecast. 73182012, aa4ec2a5 and be03b35f had none.

## 5. Memory and hours

Counted, over four epochs of batches: an epoch has 6.4 to 6.5 million tokens against 8.55 in the finished run (75 %), and 126 batches against 170. The largest batch has 74,180 tokens against 75,678, so the peak stays the same.

| | finished run (read) | first half | second half | control, first half |
|---|---|---|---|---|
| memory | 55.0 GiB at most to train | 55 GiB | 55 GiB | 51 GiB |
| an epoch, alone on a card | 41 to 44 s | 31 to 33 s | 41 to 44 s | 27 to 30 s |
| all epochs | 4.5 h (s42), 7.1 h beside others (s43) | 330: 2.8 to 3.0 h, up to 5 beside others | 180: 2.1 to 2.2 h, up to 3.7 | 330: 2.5 to 2.8 h, up to 5 |
| compiling and evaluation | 10 and 15 to 23 min | about 30 min | about 30 min | about 30 min |

Hours and memory of the three new runs are estimates from the token counts; nothing was run at full size. Disk: about 1 GB a run (read from the finished ones).
With batches of 16 (BATCH=16 and _b16 in the name) it would take about 27 to 30 GiB (estimate) and could stand beside another training, but then the batches are no longer those of the finished run. I would only do that if GPU 3 has to be shared.

One thing changes that nobody chose: the epochs are shorter, so 330 of them are 26 % fewer updates (20,790 against about 28,050) and each kind is practised 22,680 instead of 30,600 times. That follows from "leave the demonstrations
out and change nothing else", and the plan's best-setting training has the same effect in a smaller measure. It is why I expect 79 and not 83 on the practised kinds.

## 6. Is it worth a card tonight?

Yes, and first on GPU 3.

- What it decides. In the morning three cards become free (GPU 0 about 05:30 to 06:00, GPUs 1 and 2 between 06:00 and 10:00, estimated at 21:15 from their pace, which measuring jobs have slowed a lot) and the plan wants 12 to 18 hours of one of them.
  This run answers beforehand, in 3 to 5 hours, whether known programs reach tasks the network never met, and with the second half whether practised operations survive learning. If either fails, the long training should be planned differently.
- What it does not decide. The score in the best setting, and whether a wider training of the 400 pays. The base setting loses 7.9 points without any codes when the 400 come later (68.25 against 60.38, read), the best setting 1.8.
- Compared with waiting: nothing is gained by waiting. The plan falls back to the base setting if the best-setting run fails; the two finished base seeds (82.5 and 84.3 %) already meet its condition of 75.
- Compared with the colour run. When this part began the repair had no winner. By 21:05 it has: with what all pairs share taken off, the right colour is named for 97 % of pairs on new grids, in two draws, and the rules that name
  a colour are right on 39 to 41 % of recoloured grids (read from its logs; its own report decides). It is a best-setting training of 230 epochs or more at 110 to 220 s, so 7 to 14 hours: on GPU 3 it would run beside the two older
  jobs all night and into the morning. It informs no decision that falls in the morning. The base run does. So: base run now, colour run on the first card that is free, at about 06:00, alone and faster, or on GPU 3 right after
  the first half if the main session prefers that to the second half.
- What speaks against it: the base setting solves 56 of 100 tasks and the user's interest is in codes that mean something in the best network. A pass here is no proof there. And of the two tasks that would allow the words
  "a new combination", one (aa4ec2a5) is too large for any practised operation, so that sentence will most likely not be earned.

## 7. Expected and marks, in short (MARKS.md has all of them)

| | pass | fail | expected |
|---|---|---|---|
| condition: 22 kinds on new grids | 75 or more | | 79 |
| condition: known tasks' new grids (plan: 60) | 19 or more | | 22 to 25 |
| named tasks before learning, of 11 | 5, two of them joined, one with a new rule | 2 | 3 to 6; control 0 or 1 |
| operations on the evaluation tasks' grids (added) | 70 | under 50 | 74 to 80; control 10 to 20 |
| after learning: fall of the 22 kinds | 5 points | over 10 | 0 to 5 |
| after learning: fall of the known tasks (plan: 5 and 10) | 3 points | over 6 | 0 to 3 |
| after learning: score against 56.12 (plan: 4 and 7 lower) | 10 lower | over 13 lower | 5 to 10 lower |

Measured tonight on the finished runs, as the values to compare with (GPU 2, 2 to 5 GiB):

| | s42 | s43 | without the 22 kinds |
|---|---|---|---|
| known tasks' new grids, network reads the demonstrations (380 tasks x 8) | 23.9 | 24.1 | 18.9 |
| the same with the programs of two of its pairs | 23.7 | 23.1 | 18.4 |
| 22 kinds, one fixed program each, on grids of the evaluation tasks' demonstrations (880 questions) | 81.4 | 83.2 | 15.1 |
| of these: up to 50 cells / 51 to 150 / 151 to 250 / 251 to 400 / more | 90 / 87 / 81 / 70 / 8 | 95 / 88 / 82 / 71 / 0 | 33 / 14 / 8 / 7 / 0 |
| colour exchanges; turns 2, 4, 5; turns 1, 3, 6, 7 | 100; 100; 52 | 100; 100; 21 | 100; 99; 21 |

The last class has only 12 questions. It matters because 7039b2d7 and aa4ec2a5 have grids of 729 and 644 cells: they are not expected to be written by a network practised on grids of at most 150 cells that never met them. (The finished network did find a list for 7039b2d7, but it had learned these very grids.)

## 8. What failed, and what was not checked

- My first small test ended at 20:53 for lack of memory. The limit was my own (18 GiB, with batches of 8). I repeated it with batches of 4. The code was not the cause.
- That test stood on GPU 3 while the colour trials needed it. At 20:51 the colour trial centre_scratch did not start, because 22 GiB were free and it wanted 36; my test held between 10 and 20 GiB then, another part's test 16.
  Its owner started it again at 21:16 and it was running when I last looked.
- My measurements on GPU 2 (eight short runs, about 10 minutes together) will have slowed neo_on_arc_rearc_s43, whose epochs took 215 to 250 s this evening. After the main session's note of 21:09 I used GPU 3 only.
- I first set the score mark by the re-ranked scores (6.0 points lost without codes) and corrected it to votes (7.9), because our runs are scored by votes. That was at 20:51, before any result. The first values were 6 and 10.
- No run at full size was made: GPU 3 never had the 57 GiB. Memory (55 GiB) and hours are estimates. The starter looks 7 minutes after the start for an error.
- Batches of 16 were not tried. The 27 to 30 GiB are an estimate from the token counts (batches of 4 took 12.7 GiB, of 8 17.7, of 32 up to 55.0).
- The starter, the launcher and the program that holds the memory were tried together at 21:27 with batches of 4: files made, training started, memory handed over, pid printed. I then stopped that training by its two pids.
  I sent the stop before reading my own check, which had said "not mine" for one of the two, only because that process was started with a relative path. It was the pid my launcher had printed a minute before. All other trainings were
  still running afterwards. They were not tried together for the second half, nor at full size.
- The search for lists on the other 389 evaluation tasks (about three hours, estimated) was not tried.
- What to expect on the named tasks is worked out from the chances per operation, as if they were independent. It is a rough guess.
- The tools in tools/lists are a copy of the worktree's from 20:52. Another part was changing them this evening; a later change is not in the copy.
- Seven demonstrations of evaluation tasks, all with inputs of 4 to 9 cells, can come up in the practice by chance. I left that alone. For the named task 60c09cac it is one of its two demonstrations, and a known task has its rule anyway.
