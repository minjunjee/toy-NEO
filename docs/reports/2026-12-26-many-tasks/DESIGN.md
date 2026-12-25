# Many different tasks: does NEO then share the parts of its programs?

Final design, 26 December 2026, 03:05 KST. **Nothing is installed and nothing is started.** All of it was tested, but not at full size (section 9).
In this file: **measured** = with a network, **counted** = without one, **read** = in a log or a report, **worked out** = from such numbers, **guess** = nobody checked it.
Folder: `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_tasks/final`, called FINAL below. It is a scratch folder and can be cleared, so copy it first (section 6).

## 1. In short

- **MANY** is the finished run `neo_on_arc_base_spliced_off_bank_all6` with 4,000 more questions an epoch, about 100,149 outside tasks. **FEW** is the control: as many questions, about 1,000 of the same tasks. They differ in the list of tasks and in nothing else.
- Train **MANY alone, seed 42**. FEW follows only if MANY shares parts, because FEW explains a success and says nothing about a failure.
- MANY costs 7.3 to 11.6 hours of a card (worked out). At epoch 150, after 3.3 to 5.3 hours, it gives its card away if no part is shared and another training waits.
- I expect that it does **not** share parts: about 1 chance in 10 that it does (guess). I would still spend one run on it, for the reasons in section 8.

## 2. The question, with one example

Two real BARC tasks that no run was trained on. Both need the step "find the largest thing".

```
barc04261: keep only the largest thing          barc04506: paint the largest blue thing yellow
. . 9 9 . . .      . . 9 9 . . .                . 1 . . . . . . .      . 4 . . . . . . .
. . 9 9 . . .      . . 9 9 . . .                . 1 1 1 . . . . .      . 4 4 4 . . . . .
. . 9 9 5 4 .  ->  . . 9 9 . . .                1 1 1 . . 1 1 . .  ->  4 4 4 . . 1 1 . .
. . . . . 1 1      . . . . . . .                . . 1 . . 1 1 . .      . . 4 . . 1 1 . .
. . . . 5 4 .      . . . . . . .                . . . . . 1 1 . .      . . . . . 1 1 . .
```

What NEO writes now (finished runs, first demonstration; measured):

| | seed 42 | seed 43 |
|---|---|---|
| barc04261, keep only the largest | `129 277 33 113 74 182`, right | `276 6 315 207 427 102`, right |
| barc04506, paint the largest yellow | `401 505 489 352 39 230`, **wrong** | `439 191 80 60 209 493`, **wrong** |

No code is the same. Over all 16 pairs of demonstrations the two tasks have 0.19 and 0.31 of 6 codes in common; two tasks drawn at random have 0.12 and 0.11, two demonstrations of one task 2.67 and 2.63.

What barc04506 does share: `barc00470` turns small blue blocks yellow and leaves the largest thing alone, the opposite choice. Seed 42 writes nearly the same program for it (2.56 of 6 in common, as much as two demonstrations of one task). So the program says "some blue things become yellow" and not **which**, and both answers are wrong.

It is no lack of knowledge. "Erase the smallest thing" is `254 279 405 507 123 85` and "paint the smallest thing orange" is `401 369 437 143 179 395` (seed 42). Both are answered rightly, and no code is the same. When "the smallest" is taken out of the program of one task and put into that of another which does something else with it, the answer is right in **0 of 53** cases (seed 42) and **0 of 45** (seed 43).

**What would have to come out.** Both tasks of the picture carry the same code or codes, at the same places, for "the largest", and other codes for "keep" and "paint yellow". Put into the program of barc00470, the code for "the largest" makes it paint the largest thing.

**Why more tasks could do it (the idea under test).** Training holds 1,307 ordinary tasks, each coming back 330 times. A name for every whole rule is then cheap. 100,149 tasks need far more rules (20,000 to 50,000, guess) than a book of 512 single codes can name one by one. **Why it may not:** six codes of 512 can still name every rule separately, and nothing in the loss prefers shared parts.

## 3. What the model is told, and what it is not

**Told, by our choice:**

1. **22 kinds of single operation are practised** (2,040 questions an epoch), such as "paint the holes". We chose them by counting what two or more of the 400 training tasks can use. This is in the finished runs too, and it is unchanged.
2. In a third of the known tasks' sequences the network sees a turn, or an exchange of two colours, alone or together with the task. No place is told to it. Also unchanged.
3. The form: every demonstration is read alone and gets six codes of 512; the executor reads all six at once. Turns of the grid and exchanges of colours leave a task the same task.
4. **New:** which outside tasks it meets. They are BARC tasks, which language models wrote starting from 160 ARC **training** tasks. The library of steps behind them is people's knowledge about ARC.

**Not told:** names of tasks; that a question is from BARC or is practice; BARC's concept words, descriptions, programs or library calls; that two tasks need the same step; what a code or a place should mean. No loss asks for sharing.

**Kept out:** answers of the tests of the evaluation tasks. None is in MANY or FEW (counted: 0 of the test pairs). The demonstrations of the evaluation tasks are in the ordinary training, as in all our runs. Nine tasks of MANY hold a trivial demonstration pair of two evaluation tasks. 2,721 BARC tasks and all 9,278 tasks made from 16 of the 160 are never trained, for the marks.

## 4. MANY and FEW exactly

| | finished run | MANY | FEW |
|---|---|---|---|
| ordinary questions an epoch | 5,440 | the same, token for token | the same |
| practised questions an epoch | 2,040 | the same | the same |
| further questions an epoch | 0 | 4,000 | 4,000 |
| about how many tasks (pairs) | - | 100,149 (979,886) | 1,000 of these (9,758) |
| a further task comes back in 330 epochs | - | 13 to 14 times | 1,320 times |
| updates | 28,050 | 28,050 | 28,050 |
| tokens against the finished run | 1 | 1.64 | 1.65 |

- A further question shows 2 to 4 pairs of a task and asks for one more, in one of the 8 turns and with its colours exchanged at random. 47 or 48 go beside every update, with 0.6 of their mean loss. Which question comes hangs only on seed, epoch and update, so a stopped run goes on with the same ones.
- **Compared with:** the two finished runs, seeds 42 and 43, scores 56.12 and 56.88 (read). Against them MANY differs in the further questions. MANY against FEW differs in the list alone. This difference is "different tasks" and "different grids" together, and the two cannot be told apart here.
- **Time:** 7.3 to 11.6 hours a run, with about 15 minutes of evaluation (worked out from 4.5 and 7.1 hours of the finished runs times 1.63; two trainings on a card take the longer time).
- **Memory:** 55 GiB expected (the finished runs reserved 55.0 and 53.7; the further questions go in small parts before the ordinary ones). Not measured at full size. The launcher asks for 60 GiB free.
- **Disk:** 2 GB a run. /data had 46 GB free at 03:02 KST. The run's `pool/` (0.6 GB) may go once the score is there.

## 5. The marks, fixed on 26 December 2026, 02:58 KST

The limits stand in `marks/verdict.py` and nowhere else. It prints the verdict in words. All values in %.

| mark | what is done | now, seed 42 / 43 | seed noise |
|---|---|---|---|
| **Moved parts** | From the program of another task a part is taken and put into this one: is the answer the wanted one? Mean of "which things" and "what is done with them". | **0.3 / 1.6** | 1.0 |
| **Wrong part** | The same with a part that says something else. This is chance. | 0.0 / 1.4 | 0 to 1.7 at all looks, once 4.7 |
| **Same things** | Two tasks take the same things and do something else with them: codes in common, where two demonstrations of one task are 100. | **2.3 / 1.8** | 0.4 |
| **New tasks right** | 2,353 BARC tasks that were never trained. Shows that the further questions are learned, not that parts are shared. | 13.5 / 13.5 | 0.7 |
| **Score** | 400 evaluation tasks, two attempts. | 56.12 / 56.88 | 1.7 |

Moved parts was at the level of chance at every one of the six epochs in both finished runs. That the method can see a shared part is shown by the colour, which moves in 42.6 and 44.6 of 100 cases. The most one can expect is about 74, because a whole program read on another task's grids is right that often.

**At the end (epoch 330)**

| verdict | when |
|---|---|
| **Shared** | moved parts 10 or more, **and** 5 or more above the wrong part, **and** same things 10 or more |
| **Not shared** | same things 5 or less, **and** moved parts 5 or less or not 5 above the wrong part |
| **Open** | anything between |
| **The number of tasks did it** | MANY over FEW: moved parts 5 or more higher with its interval above 0, **and** same things 5 or more higher |
| **Score** | up at 60.5 or more, down at 52.5 or less, level between (4 points are 1.9 times the noise of one run against the mean of two) |

**Looks on the way**

| epoch | finished runs there | limit | then |
|---|---|---|---|
| 50 | new tasks right 8.3 / 9.0 | under 11 | **stop**: the further questions are not learned, look for the fault |
| 100 | 10.5 / 11.9 | under 15 | **stop**, the same |
| 150 | moved parts 0.0 / 0.5, same things 0.9 / 0.9 | both under 3, or moved parts no better than a wrong part and same things under 3 | **stop if another training waits for the card**; FEW is not started |
| 200 | 0.0 / 1.1 and 1.1 / 1.1 | both under 5 (chance counted as above) | **sharing has failed**; FEW is not started; the run ends for its score, 60% is spent |

The two sharing marks stop nothing before epoch 150: colour, the one part that ever came apart, had only 42 and 66% of its last value at 150. That a part appears later than 200 is possible; I accept this risk. Nothing stops by itself: somebody must read the verdict and act on it.

**Printed, but deciding nothing:** the exchange with the colour in it (12.3 / 15.7), the part share (31.9 / 32.2) and the old share by concept words (4.2 / 4.7). The first two also rise when only colour comes apart or with longer training. The old one is about 4% by our count, but two tasks with the same concept word need the same operation in only 6% of cases (counted), and programs that only say how the grids look already get 6.0%. The planned limit of 6% is therefore dropped.

**Two checks without a limit.**
(a) Tasks of the 16 seed tasks nobody trains on: 13.4 / 13.1% of 8,779 right now. For those far from everything in MANY and explained by no single operation it is 6.6 / 6.5% of 2,129; only a rise there speaks for new rules.
(b) The 22 practised kinds: 82.5 / 84.3 now; under 75 the practice was damaged.

**What is done for each outcome**

| outcome | next |
|---|---|
| **Parts shared, score up** | FEW, seed 42. If the number of tasks did it: seed 43 of both. Then the same questions in the best setting. |
| **Parts shared, score level** | The owner's first aim is met and the second is not. FEW, then seed 43 of both. Then ask whether new combinations of shared parts are answered. |
| **Parts shared, score down** | As level; the loss is reported beside it. |
| **Score up, parts not shared** | No FEW. These are more training data and no step to the first aim. One run in the best setting for the score, reported apart as "with outside data". For sharing: codes carried out one after another. |
| **Nothing moves** | This way is dropped: no FEW, no second seed, no larger number of tasks. Next is a design in which codes are carried out one after another, each on the grid the last one left. |
| **Open** | Seed 43 of MANY before anything else. |
| **FEW shares as well** | The further questions did it, not the number of tasks. 1,000 tasks are enough, and nothing is said about 100,000. |

## 6. Commands

**Install** (three new files, no existing script changes, so there is no further patch):

```
FINAL=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_tasks/final
X=/home/minjun_dev/toy-NEO/scripts/arc/external
K=/data/minjun_dev/toy-NEO/arc/barc/marks_many
R=/data/minjun_dev/toy-NEO/runs_mdlarc
N=neo_on_arc_base_spliced_off_bank_all6_many_s42

cp -n $FINAL/launcher/mdlarc_neo_many.patch $FINAL/launcher/mdlarc_neo_many.py $FINAL/launcher/mdlarc_neo_many_run.sh $X/
cp -r $FINAL/marks $K                                    # 123 MB
```

**Start**, once the owner wants it. At 03:02 KST every card had a training or an evaluation on it, and another start was already waiting for each. MANY must not take the card from under these, so it stands behind one. Card 3 looks best to me: its training had ended, so its next one begins first. Look again before using the pid.

```
G=3; BEFORE=1658058        # the start that waits for card 3; check: ps -o pid,args -p $BEFORE
nohup bash -c "tail --pid=$BEFORE -f /dev/null; $X/mdlarc_neo_when_free.sh $G 61440 $X/mdlarc_neo_many_run.sh $N $G" > $R/wait_many.log 2>&1 &
```

If nobody waits: `nohup $X/mdlarc_neo_when_free.sh $G 61440 $X/mdlarc_neo_many_run.sh $N $G > $R/wait_many.log 2>&1 &`

**After the first epochs** `$R/wait_many.log` must say "pool: the one of 26 December, 01:28 KST", and `$R/$N.log` must show `more epoch=.. asked=4000 .. waited=0.0s`, about 55 GiB reserved and 67 to 120 s an epoch. Over 62 GiB or over 150 s: stop and look.

**Look** (2.5 minutes and 5 GiB on the card each; it waits for the checkpoint, prints the verdict, stops and starts nothing). While other agents still measure on cards 1 and 2, use `$FINAL/marks` in place of `$K`, because only there it takes their locks:

```
nohup $K/looks.sh $N $G > $K/out/looks-$N.log 2>&1 &     # epochs 50, 100, 150, 200 and the end by itself
$K/look.sh $N $G 150                                      # or one look
```

**At the end**

```
$K/look.sh $N $G                                          # all marks, the score, the verdict
$K/run.sh $N $G held_seeds.py                             # check (a), 139 s
/home/minjun_dev/toy-NEO/scripts/arc/lists/run.sh $N $G measure_operations.py 40 --out $K/out/practised     # check (b)
```

**FEW, only after "shared":** the start command with `N=neo_on_arc_base_spliced_off_bank_all6_few_s42`, then `$K/look.sh neo_on_arc_base_spliced_off_bank_all6_many_s42 $G --few $N`. Seed 43: the same names with `_s43`. MANY and FEW do not need the same card.

**Stop:** `cat $R/$N.pids`, compare with `ps -o pid,args -p <pid>`, `kill <pid of the training>`. Never by a pattern. **Go on:** after 10 s `$X/mdlarc_neo_go_on.sh $N $G`.

## 7. What may be written after a pass

**May**, if MANY shares and FEW does not: "In our base setting, a NEO that also trains on 4,000 questions an epoch about 100,149 synthetic tasks uses the same codes for 'which things' and for 'what is done with them' in different tasks. With 1,000 of these tasks it does not."

**Always beside it:**
- one seed, until the second is there;
- outside data, written by language models from ARC training tasks, so the score stands apart from our other scores;
- we chose the 22 practised operations;
- the marks stand on single operations of our own library on BARC grids, not on ARC tasks;
- number of tasks and number of grids were not told apart.

**May not:**
- "NEO finds the primitives of ARC by itself";
- "100,000 tasks are needed" (only 1,000 and 100,149 are tried);
- "the score rose because parts are shared", or, without FEW, "because of many tasks";
- "it reads rules it never met", unless the far tasks of check (a) rise as well;
- "shared" on the strength of colour alone, of the part share or of a single pair such as the one in section 2.

## 8. What I expect, and whether I would spend the hours (all guesses)

| mark | now | MANY at the end | FEW at the end |
|---|---|---|---|
| moved parts | 0.3 / 1.6 | 3 (1 to 8) | 2 |
| same things | 2.3 / 1.8 | 4 (1 to 9) | 3 |
| new tasks right | 13.5 | 30 (22 to 40); 14 at epoch 50, 19 at 100 | 16 |
| exchange with colour | 12.3 / 15.7 | 17 to 25 | 15 |
| score | 56.5 | 60 (56 to 64), "up" with 45% | 56 |

Chance that MANY shares parts: **about 10%**. Others who worked on this preparation said 10 to 25%. The most likely outcome is a better score without shared parts.

**Would I spend the hours? For MANY once, yes.** It tests the cheapest explanation of the missing sharing directly (an open result is possible, then a second seed is needed), it can stop half way when it fails, and it probably shows what outside data is worth for the score. Only behind the starts that already wait. **For FEW, no**, unless MANY shares. **If a design with codes carried out one after another were ready to train, I would train that first**: it attacks what I believe to be the cause.

## 9. What was tested, and what was not

**Passed on this very tree** (one command each in `checks/`, results in the `.log` beside it):
- `code.sh`: the tree is the finished run's code plus the patch, byte for byte. Without further questions, losses, gradients and weights after 20 updates equal the original's to the last bit. With them, the ordinary batches of 5 whole epochs do not change. Stopped and gone on, it asks the same questions and ends with the same weights.
- `launcher_files.sh`: files for MANY and FEW, seeds 42 and 43. They differ only in the name and in the list. It refuses a changed pool, a run that exists, a wrong card, seed or name, too little disk. The waiting command passes its arguments on.
- `short_run.sh 1 many`: a tiny network, 2 epochs, from the launcher through to the score. 4,000 questions an epoch, no waiting for data.
- `test_verdict.py`: 23 made-up and finished cases, among them "only colour moved" and "right no more often than by chance". The finished runs fail every look, as they must.
- `look.sh` on seed 43, epoch 150, gives the earlier measurement again: 0 of 13,890 answers differ.

**Changed or settled in this last round**
- The old control for chance was wrong: in 40 of 120 and 54 of 132 squares about "which things" the "wrong" part meant the same things on that grid. These are left out now, and "5 above the wrong part" was added.
- The earlier limit "exchange 30 or more" is dropped, since colour alone can lift it.
- The pool was rebuilt at 01:28 KST. The launcher compares its sha256 and refuses any other.
- 427 measured squares and 368 never-trained tasks of which the pools hold a pair, up to turns and colours, are left out of the marks in all runs.
- Three cheap additions from the literature (a price on the number of codes, chained practice, restarting the reader) are left out, so that one thing differs. None is needed to start.

**Not checked, or known weak points**
- Time and memory at full size: no test above 9 GiB was allowed.
- "The largest" of section 2 is **not** in the measured squares: they hold no operation of the practised or held-out kinds, and one held-out kind cuts out the largest thing. They have "the smallest", "without a hole", "every thing" and others. The two tasks of section 2 are printed at every look, for the eye.
- The marks cover rules of one step. About 80% of the 2,721 real tasks are not explained by one step of our library (counted).
- No trained NEO that shares parts exists to try the marks on; they were tried on made-up answers.
- The five held-out kinds are no longer unseen for MANY: BARC holds such rules. That older test must not be used on it.
- About 4 of 10 BARC tasks have no rule that a reader could say (read, 40 tasks); the weight 0.6 is a choice and was not tuned.
- After going on, dropout draws other numbers than without a stop. The original code does so too. `mdlarc_neo_go_on.sh` was not tried on a real run of MANY.
- Other colours for "its own colour number" rules make some questions unanswerable: at most 5.3% of MANY by their wording (counted, loose).
