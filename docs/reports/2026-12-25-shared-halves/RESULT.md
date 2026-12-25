# Only the halves that several ARC tasks share: can they be learned, and can they matter?

25 December 2026. Marks were written before the first trial (`MARKS.md`). Every number says how it was got: **counted** (programs run on grids, no network), **measured** (a trained network asked), **read** (from the project's notes), **guessed**. Intervals are 95%, made by drawing the halves again (not the questions). No evaluation test output was read.

Words used here:

- A **half** is one part of a rule. The **choice** marks cells of the picture: chosen cells keep their colour, the rest become empty. The **act** gets the picture and the marks and writes the answer.
- A **shared** half is used by two or more of the 400 ARC training tasks. A **private** half is used by one.
- A **class** is a set of halves that differ only by a turn or by a colour. It counts once in every interval.
- A **fixed program** is the six codes read from one pair, then used unchanged on pictures of other tasks. If it works there, the half has a shared code.

## In short

**No, a long run with only shared halves is not worth its 5.7 hours, and the reason is the count, not the learning.**

- The shared halves CAN be learned. After 6,000 steps (22 minutes) the model gets 67% of the shared choices and 87% of the shared acts right on unseen pictures. After 12,000 steps it gets 72% and 91%. The long run had 44% and 58% on these same halves at epoch 100. (measured)
- They also join. Two halves in a row that never met in training: 51%, and 53% after the longer run. (measured)
- They are only partly shared codes. One fixed program works on other tasks' pictures for 9 of 12 acts, but for only 18 of 48 choices (24 of 48 after the longer run). (measured)
- **But they can write only 11 ARC training tasks that are not already a single operation.** The mark was 15, and the project needs 56 and has 41. In the usual task (229 of 400) one half is shared and tiny and the other is private and about 17 lines long. (counted)
- **Without protection the trials destroyed the old abilities**: colour exchanges 100% to 0%, the 22 single operations 82.5% to 3.3%. (measured)

## 1. What it could give at best (counted)

400 training tasks. 284 come apart into a choice and an act; 116 do not.

| | tasks of 400 |
|---|---|
| choice AND act of one cut both really used by another task | **12** |
| the same, both halves at most 8 lines long | 5 |
| the same as the first row, a turn or another colour allowed | 18 (9 with both halves at most 8 lines) |
| no such cut, but one shared half and one private one | **229** (194 have a private act, 35 a private choice) |
| come apart, but no half is shared | 43 |

"Really" means that the other task's half does this task's job on this task's own pictures. A looser test, equal on a common set of probe pictures, says 19 and not 12.

**The private half is the large one.** In the 229 tasks the smaller private half has a median of 17 lines (middle half of the tasks 9 to 32). It has at most 4 lines in 20 tasks and at most 8 lines in 55. The shared half has a median of 2 lines. So the shared half is usually "all objects" or "everything that is not the ground", and nearly all of the rule sits in the private half.

**What the practised shared halves can write.** One choice and one act of arm A, any colour and any turn, right on 12 of 12 of a task's own pairs: 17 tasks. 6 of the 17 are already one of the 22 practised single operations. So **11 of 400 tasks are new**: 0b148d64, 1f85a75f, 23b5c85d, 39a8645d, 44d8ac46, 5582e5ca, 6f8cd79b, a5313dff, be94b721, c1d99e64, d9fac9be. This is a ceiling. It takes for granted that every half is learned perfectly and that the right two are found.

| programs of two halves can write | training tasks | evaluation tasks (demonstrations only) |
|---|---|---|
| shared halves of arm A | 17 of 400 (11 new) | 4 of 400 |
| every half of up to 8 lines, each task's own private halves included | 71 of 400 | 11 of 400 |

**How much of arm A was known before.** 236 tasks stand behind the halves of arm A, and 11 of these tasks are single operations of the 22 kinds. For the halves the overlap is larger: 7 of the 12 shared acts (paint in one colour, cut out, erase) and 9 of the 48 shared choices are already practised by the finished model in another form. Those 7 acts cover about 46 of the 54 tasks that have a shared act.

## 2. The trials

Each trial continues from the finished bank model (22 single operations learned): 6,000 steps, at most 11,000 tokens a step, learning rate 2e-4 (60 steps up, flat, falling over the last 30%), two choice questions to one act and one "picture and answer to marks". Turns and colours of whole questions were drawn at random. Ordinary and single-operation questions were NOT mixed in, because an ordinary sequence costs two to three times the tokens of a half question. **Nothing protected the old abilities here.** Section 5 says what was lost.

| arm | choices | acts | mean lines, choice / act | questions a class got, choice / act |
|---|---|---|---|---|
| A: shared by two or more tasks | 48 in 44 classes | 12 in 7 classes | 3.4 / 3.3 | 984 / 3,034 |
| B: private, matched to A | 45 in 44 | 7 in 7 | 3.5 / 5.1 | 959 / 2,909 |
| C: all practised halves (holds A and B) | 252 in 230 | 101 in 89 | | 189 / 239 |

Choices are matched well: number of classes, lines, what they return (cells, one object, several: 12/19/13 against 11/19/14) and how many the bank knows in another form (6 against 6). **Acts are not matched well**, because few private acts are short: B's are longer (5.1 lines against 3.3) and the bank knows 1 of 7 classes against 3 of 7. Paint-only acts are 4 of 7 in both. Four of the 52 shared choices only look at the size of the grid and were left out.

All questions are on 2,434 RE-ARC pictures that no trial was trained on, three pairs shown, whole answer right, and only questions that the shown pairs settle.

### The curve (measured, % right on unseen pictures)

| step | A on its halves, choice / act | B on its halves | C on A's halves | C on B's halves | C on the rest |
|---|---|---|---|---|---|
| 1,000 | 51 / 62 | 20 / 49 | 32 / 40 | 22 / 30 | 16 / 16 |
| 2,000 | 56 / 70 | 31 / 55 | 41 / 44 | 28 / 32 | 21 / 23 |
| 3,000 | 61 / 77 | 34 / 65 | 41 / 54 | 26 / 36 | 22 / 26 |
| 4,000 | 55 / 82 | 37 / 67 | 48 / 49 | 33 / 40 | 26 / 24 |
| 5,000 | 65 / 84 | 43 / 71 | 51 / 62 | 34 / 47 | 28 / 29 |
| 6,000 | 67 / 87 | 50 / 74 | 59 / 66 | 39 / 48 | 30 / 34 |

Training took 22 minutes for A, 22 for B and 32 for C. A gained 13 points in choices and 5 in acts from step 4,000 to 6,000, so by the rule in `MARKS.md` it was still rising, and A was run once for twice as long (49 minutes):

| A, twice as long, step | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | 12,000 |
|---|---|---|---|---|---|---|
| choice / act | 60 / 74 | 53 / 77 | 62 / 83 | 65 / 85 | 71 / 87 | 72 / 91 |

While the learning rate is flat the choice score swings by up to 10 points from one exam to the next. The falling rate at the end adds 7 to 13 points. So "flat since epoch 50" in the long run, which was read under a flat rate, understates that run somewhat. It does not explain away the distance to its mark of 70%.

## 3. Results at the end (measured)

% right [95% over halves]. "Long run" is the stopped run at epoch 100, asked the same questions.

| | A, own halves | A twice as long | B, own halves | C on A's halves | C on B's | C on the rest | long run on A's / B's / rest |
|---|---|---|---|---|---|---|---|
| choice alone | **67** [58, 76] | **72** [63, 81] | **50** [42, 58] | 59 [49, 68] | 39 [31, 47] | 30 [25, 36] | 44 / 28 / 21 |
| act alone, true marks given | **87** [80, 94] | **91** [82, 98] | **74** [52, 90] | 66 [47, 84] | 48 [26, 70] | 34 [27, 41] | 58 / 43 / 27 |
| both in a row, pairing never met, each half shown by other rules | **51** [38, 64] | 53 [40, 66] | **29** [20, 38] | 38 [26, 51] | 13 [10, 17] | not asked | 22 / 7 / not asked |
| the same from the rule's own three pairs, where these settle it | **45** [31, 59] | 46 [31, 61] | **23** [15, 32] | 32 [21, 44] | 13 [8, 19] | not asked | 18 / 12 / not asked |
| one fixed program right on 80% of other tasks' pictures: share of the choices | **38** [23, 53] | 50 [36, 64] | **16** [6, 27] | 33 [19, 49] | 9 [2, 18] | not asked | 15 / 4 / not asked |
| the same, share of the acts | **75** [50, 91] | 75 [54, 100] | **57** [14, 86] | 50 [0, 84] | 14 [0, 43] | not asked | 58 / 14 / not asked |

Questions: 528 choice, 420 act and 300 never-met questions for A's halves and as many for B's; 426 and 375 for the rest. The last two rows count halves: 48 and 12 for A, 45 and 7 for B, 20 pictures each. With so few acts their intervals are wide.

More about arm A (measured):

- **Control.** The same questions with another act's program: 3% [1, 6]. Asked in one go instead of two steps (never practised in these trials): 2% [0, 4].
- **From a rule's own pairs** the loss is in reading the marks between picture and answer: 62% [48, 75] of the marks come out right. When all three shown pairs came out, 37 of 45 answers were right.
- **Shared codes inside ARC.** Asked on the pictures of the ARC tasks that use the half, one fixed program is right (80%) in 105 of 183 pairs of choice and task, and in 51 of 53 pairs of act and task. It does so in two or more of its ARC tasks for 24 of 48 choices and 9 of 10 acts. After the longer run: 125 of 183, 51 of 53, 26 of 48 and 9 of 10.
- **Twice as long** gave +4.7 points [1.1, 8.5] on choices and +3.3 [-0.5, 7.9] on acts. It gave almost nothing on two in a row (51 to 53, and 45 to 46).
- **Same steps, fewer halves.** On the same halves arm A is ahead of arm C by 9 points [4, 14] on choices and 21 [9, 35] on acts. Arm B is ahead of C by 11 [6, 17] and 26 [7, 46]. That is what concentrating brings, shared or not.

## 4. Is it the sharing, or are these halves simply easier?

Both, and for the acts it is not the sharing.

- **Practised equally, shared choices do end higher**: 67 against 50, difference +17 points [5, 30]. Acts: +14 [-4, 37], not settled.
- **They are ahead even without practice.** Arm B never practised A's choices and still gets 46% of them, nearly as many as of its own (50%). Arm A gets only 33% of B's choices. The gap between A and B was 31 points after 1,000 steps and 17 after 6,000, so practice closes it.
- Regression over all 230 choice classes and 89 act classes (found afterwards, not an experiment), with lines, kind, "known to the bank" and paint-only held equal: sharing goes with +21 points [9, 31] on choices in arm C and +18 [7, 30] in the stopped long run, but **-7 [-40, 13] on acts** (-6 [-37, 14] in the long run). For acts the advantage belongs to "the bank knows it" (+48 and +56) and to "only paints" (+22 and +19). So the 30/54/88/91% for acts in the task text is mostly the bank's earlier practice.
- **I see no sign that the number of halves hurts; what counts is the practice each half gets.** Arm C, with 252 choices, gets 59% on the shared ones after 189 questions a class. Arm A had 51% after about 164 questions a class (step 1,000). This comparison favours C, because C was read after the learning rate had fallen and A before. After 6,000 steps arm C is above the stopped long run at epoch 100 on every group, although the long run gave each class about three times as many choice questions (about 610) and six times as many act questions (about 1,550). Two things differ that I did not separate: the long run was read out under a flat learning rate, and it mixed these questions with 86% others.
- **What stays hard is the same in both arms**: choices that compare objects and take one (largest, first, second). A 44% [33, 57] of 19 classes, B 49% [38, 60] of 24. The other choices of A: 88% [80, 94] (25 classes).

**"Not learnable" or "not yet learned"?** For shared choices that do not compare objects: learned (90% after the longer run). For those that compare objects and take one (the largest, the first, the second): slow, 44% after 6,000 steps and 51% [37, 64] after 12,000. For the private halves of arm B: not yet learned. B still gained 13 points in choices over its last 2,000 steps, and it was not run longer, so I do not know where it ends.

## 5. What the trials lost (measured)

The project's own measures, one fixed program on new pictures of other tasks:

| % right | start model | A | A twice as long | B | C |
|---|---|---|---|---|---|
| exchange of two colours (120 questions) | 100 | **0** | 0 | 0 | 0.8 |
| flips and half turn (360) | 99.2 | **0.3** | 0 | 1.1 | 0.6 |
| the other turns (480) | 48.3 | **0** | 0 | 0 | 0 |
| the 22 practised single operations (859) | 82.5 [79, 86] | **3.3** [2, 5] | 3.7 [2, 5] | 7.6 [6, 10] | 8.0 [6, 10] |

A zero this clean could be an error of measuring, so I checked. The same script gives the long run's epoch-100 checkpoint 96.4% on exchanges, exactly the number in the project's notes. The trials do not simply write marks where an answer is wanted either: only 1 to 8% of the cells come out as "empty", and forbidding that token changes nothing. The abilities are gone. **So no checkpoint of these trials can be used for ARC, and any real run would have to keep the ordinary and single-operation questions in the mix.** I did not test how much that costs the halves.

## 6. Do two shared codes in a row write an ARC task? (measured)

The 17 training tasks that arm A's halves can write (counted, section 1), on 12 of each task's own RE-ARC pairs. Each half has one fixed program, read from a picture of a task outside this list. The right two halves are handed over; nothing is searched. "Right" is 80% of the pairs or more.

| | start model | long run, epoch 100 | A | A twice as long | B | C |
|---|---|---|---|---|---|---|
| two fixed shared programs, tasks of 17 | 0 | 3 | **8** | **11** | 3 | 4 |
| of these, tasks that are not yet a single operation (of 11) | 0 | 2 | 4 | 6 | 2 | 2 |
| in one go from three of the task's own pairs, tasks of 17 | **7** | 2 | 0 | 1 | 0 | 0 |

So two shared codes in a row do write real ARC tasks. The start model already does 7 of the 17 in one go; these tasks were in its own training, on other pictures. Arm A at double length adds 6 that the start model does not do (23b5c85d, 39a8645d, 9565186b, a5313dff, c1d99e64, d9fac9be). Two things flatter this: where a task can be written in up to four ways I kept the best on the same pairs, and 39a8645d had only one pair small enough to ask (250 cells).

## 7. Against the marks

| mark, written before | result | |
|---|---|---|
| a. choice 70% or more, act 75% or more | 67 and 87; twice as long 72 and 91 | passed only by the longer run; the interval for choices [63, 81] includes the mark |
| b. never met 50% or more; from own pairs 40% or more | 51 and 45; twice as long 53 and 46 | passed, both intervals include the marks |
| c. one fixed program for 60% or more of the halves | choices 38, twice as long 50; acts 75 | **failed for choices**, passed for acts |
| d. A minus B on choices +10 or more, interval above 0 | +17 [5, 30] | passed, but see section 4: part of it was there before any practice |
| e. 15 or more new tasks of 400 in reach | 11 | **failed** (counted) |

All five were needed for 5.7 hours. Two fail, so the long run is not worth it. Of the three ways to end the direction, "not learnable" and "not a code" did not happen, and "cannot matter" did. **By the marks this direction ends.** The mark that ends it had already failed in the count before the first trial; `MARKS.md` says so.

My guesses beforehand, for honesty: A 70/85 (came out 67/87), B 60/65 (50/74), never met 50 (51), fixed programs 50% and 70% (38% and 75%). I was far off on the losses: I guessed that single operations would fall to 40% and exchanges below 50%, and they fell to 3% and 0%.

**Can the direction matter for ARC's own tasks? Not by itself.** Its ceiling is 11 new training tasks and 4 evaluation tasks of 400 each, with everything learned perfectly and the right halves found. What stands in the way is the private half, which is long and belongs to one task. Two results are worth keeping for another plan. More practice for each half helps, shared or not (arm C to A and C to B: +9 and +11 points on choices, +21 and +26 on acts, for about 5 times the choice questions and 12 times the act questions). And two learned halves do join in pairings never met.

## 8. What went wrong, and what is not known

- **One seed for each arm.** The first start of the longer run is an accidental second sample of the same settings: at steps 2,000, 4,000 and 6,000 it had choices 58, 48 and 61 against 60, 53 and 62. So the same settings differ by up to 5 points, and differences of that size between arms mean nothing.
- **The longer run was killed once** at about step 7,750 by the two-hour limit of my own command, which had spent part of that time waiting for the other arms. It had saved nothing. I added saving and ran it again from the start.
- **Arm B's acts are poorly matched** (section 2), and with 7 classes a side the comparison of acts settles nothing.
- **Arm B was not run longer**, so the gap A minus B is known only at 6,000 steps, where it was still closing.
- **Nothing protected the old abilities**, as section 5 shows. How the halves do in a protected mix was not measured.
- An early version of the shared count was too generous (19 tasks instead of 12), because some long acts do nothing on the probe pictures. The stricter count is the one used.
- The first version of arm B held two acts that were equal but for a colour. One was replaced before any training.
- The regression and the split by "compares objects" in section 4, and the check with "empty" in section 5, were thought of after seeing results.
- The long run's epoch-100 checkpoint was trained with other shares and more kinds of question, so it is a reference and not a fourth arm.

## 9. Files

All in `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/shared_halves`: `MARKS.md`; counts `count*.py`, `reach*.py`; arms `make_arms.py`, `arms.py`, `made/arms.json`; trials `trial.py`, `measure.py`, `queue.sh`; tables `table.py`, `each.py`, `posthoc.py`, `regress.py`; losses `lost.py`; ARC tasks `arc_data.py`, `arc_tasks.py`; outputs and four checkpoints in `out/`. Nothing in the repository or in any run was changed.
