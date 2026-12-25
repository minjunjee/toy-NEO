# Check of the trials with shared halves

25 December 2026. **Measured**: a trained network was asked. **Counted**: programs were run on grids, no network. **Read**: from files or notes. **Estimated / guessed**: as it says.
Intervals are 95%, made by drawing halves (or tasks) again, never questions. No evaluation test output was read: the counts on evaluation tasks keep the demonstrations and drop the rest on loading.

Words as in the report I check. A **choice** marks cells of a picture; an **act** gets picture and marks and writes the answer. A **shared** half is used by two or more of the 400 training tasks, a **private** one by a single task. Arm A practised shared halves, arm B matched private ones, arm C all of them.

## In short

**The decision survives: no long run with only shared halves. The reason given for it does not fully survive.**

- The training results hold. On 2,496 new questions, made with my own code on pictures nobody used, arm A gets 66.5% of the choices and 86.2% of the acts; the report says 67 and 87. (measured)
- "Only 11 new tasks in reach" is wrong in both directions. One of the 11 needs a half that arm A does not hold, and one is already a practised operation, so it is **9**. But this counts rules of exactly one choice and one act. In lists of up to **two steps**, together with the operations the model already knows, the shared halves add **16 tasks** [9, 24]; the mark was 15. (counted)
- So mark (e), which by itself "ends the direction", is not failed but undecided as a count. It was also not a prediction: its count was known before the mark was written, as `MARKS.md` says.
- A count is not the model. Given the right list, the trained models really write only **4 of the 13** of these tasks that I could test [1, 7]. (measured)
- The long run is still not worth it, because **mark (c) fails** whatever one thinks of (e): one fixed program works for 38% of the shared choices, 50% after twice the training, and 60% was asked.
- "Practice closes the gap between shared and private halves" is not supported beyond 6,000 steps. I ran arm B for twice as long: 56% against 72%, a gap of 16.5 points after 17.4; on my questions 11.9 after 15.9. All of that is inside the noise. (measured)
- The old abilities need not be lost. With one old question in three, the shared halves are learned as well as in arm A, and the 22 single operations stay at 83% and colour exchanges at 99%. (measured, one extra trial)

## 1. What I checked and found right

| question | answer |
|---|---|
| Were the marks written before the trials? | Yes. `MARKS.md` was last changed at 06:33, arm A started at about 06:42. Not a blind mark: (e), see section 2 |
| Were they applied as written? | Yes for (a) to (d). The rule "if A still rises, run it twice as long" was also followed |
| Same tokens and steps? | Yes: 63.5, 63.4 and 63.5 million tokens in 6,000 steps for A, B and C (read from the logs) |
| Are the test pictures in training? | No picture is identical. 45 of 2,434 equal a training picture after a turn and a renaming of colours; they are asked in 6 of 528 choice questions for A and 18 of 528 for B. Too few to matter (counted) |
| Are the never-met pairings practised somewhere? | None, by class, in any arm (counted) |
| "Settled by what is shown" applied alike? | Yes: one function, always against all 277 choices or 117 acts, whatever the arm. My own version, written apart, gives the same scores |
| Is the help with the marks ("empty or the picture's own colour") inflating choices? | No: without it 66.5 instead of 66.5 for A, 49.8 instead of 50.6 for B (measured) |
| Is "colour exchange fell to 0%" real? | Yes. With my own questions: start model 99, long run 86, A, B and C 0 (measured, 120 questions) |
| Are shared halves only variants of one rule? | In the arms, hardly: 1 of 44 choice classes and 0 of 7 act classes (counted). But 22 of the 44 classes are used by exactly two tasks |
| Are they trivial? | One of 44 choice classes is "everything that is not ground". It cannot lift arm A's average. In the counts it matters more: it is the shared half of 111 tasks |

### The main numbers again (measured)

My questions: three pairs shown, four pictures from four different tasks, none in `train.npz` or `exam.npz` even after a turn or recolouring. 528 choices, 420 acts, 300 pairings never met for each arm.

| % right | A | A, 12,000 steps | B | B, 12,000 steps | C on A's halves | C on B's halves | long run, epoch 100, A's halves |
|---|---|---|---|---|---|---|---|
| choice alone, report | 67 | 72 | 50 | not run | 59 | 39 | 44 |
| **choice alone, mine** | **66.5** [57, 76] | **69.5** [60, 79] | **50.6** [43, 59] | **57.6** [49, 66] | 54.7 [45, 64] | 41.3 [33, 49] | 40.2 [30, 50] |
| act alone, report | 87 | 91 | 74 | not run | 66 | 48 | 58 |
| **act alone, mine** | **86.2** [76, 95] | **90.0** [83, 96] | **73.8** [51, 91] | **79.5** [58, 95] | 71.4 [54, 87] | 52.6 [31, 74] | 65.7 [46, 83] |
| two in a row, never met, report | 51 | 53 | 29 | not run | 38 | 13 | 22 |
| **two in a row, never met, mine** | **56.3** [47, 65] | **60.7** [51, 70] | **37.3** [28, 47] | **43.0** [34, 52] | 39.7 [30, 50] | 24.0 [17, 32] | 27.0 [19, 36] |

Two in a row comes out higher in mine, for all arms alike: I spread the questions over more pairings (44 classes instead of 28 for A), and the report dropped every question where a practised pairing gives the same four pairs.

Mark (a), 70% on choices, is a coin toss for the longer arm A: 72.2 on their questions, 69.5 on mine.

## 2. What changes

**a. The count of new tasks: 9, or 16 with two steps, not 11.**

- The script that counts what arm A can write uses 52 choices. Arm A holds 48; the four that look only at the size of the grid were left out of training. One of the 11 tasks, 6f8cd79b, can only be written with one of those four. So 16 tasks are written, not 17.
- a5313dff is not new: one practised operation is right on 99.8% of its own pairs. The report's check missed it because of one odd small picture. That leaves **9 new**: 0b148d64, 1f85a75f, 23b5c85d, 39a8645d, 44d8ac46, 5582e5ca, be94b721, c1d99e64 (each right on at least 99% of 400 own pairs) and d9fac9be (81%).
- By the plan's own rule, a list does not count when its marks are simply the cells that change. That removes 2 more (44d8ac46, c1d99e64) and leaves 7. The report does not mention the rule.
- The project wants programs of any length. I counted lists of one or two steps, where a step is a shared choice with a shared act, or one of the operations the finished model already practised:

| written on 12 of 12 own pairs (counted) | training tasks of 400 | evaluation tasks of 400, demonstrations only |
|---|---|---|
| old operations alone, one or two steps | 42 | 12 |
| the shared halves add, one step | 9 | 4 |
| the shared halves add, two steps | 7 | 7 |
| **added in all** | **16** [9, 24] | 11, of which about half are probably accidents |

  On training tasks I count only lists that also hold on other pairs: the best list of each task is right on 88 to 100% of 100 others, and on 81% of 400 for d9fac9be. (That task is in the table because the report counts it; it does not pass 12 of 12.) In 23 tasks not every pair of steps could be tried, so 16 is a lower bound. 17 of the 60 halves are enough for 15 of the 16 (all but d9fac9be).
  On evaluation tasks only two to four pairs can be checked. I tried the same on training tasks with three pairs shown: 32 tasks got such a list and in 17 of them it held on other pairs. So about 6 of the 11 are real (estimated).
- **Does the model write them?** (measured; no mark was set beforehand) I handed over the list from the count, gave every step one fixed program read from one picture of another task, kept the best of up to four lists on 6 own pairs and judged it on 12 others. Three of the 16 tasks could not be tested on small pictures (25d8a9c8, 39a8645d, 7f4411dc).

| right on at least 80% of 12 pictures | arm A at 12,000 steps | the extra trial of section 4 | the start model |
|---|---|---|---|
| the list, step by step, of 13 tasks | 4 [1, 7] | 4 [1, 7] | 0 |
| in one go from three own pairs, of 15 tasks | 1 | 2 | 6 |

  The weak steps are the choices that have no good fixed program, which is mark (c) again. The start model has trained on these tasks as whole tasks, so its 6 say nothing about new rules. Only 3 of the 4 lists of the extra trial are tasks that the start model does not already write in one go.

**b. "12 tasks have both halves shared" is right by its definition, but the definition is narrow.** My own cuts give 10 of the same 12 and no other; the two missing ones are cuts that my filter refuses. (counted)

- Seven of the 12 are not sharing between rules. 0dfd9992, 29ec7d0e and 484b58aa have the same act of 27 lines and are one rule. 6430c8c4 and f2829549 are one rule up to a colour or a turn. c3e719e8 and cce03e0d share their act only with each other. That leaves 5 tasks in 4 rules.
- On the other hand, "shared" asks that two halves do the same on 150 foreign pictures, including those where both fail. If one asks only whether another task's half does the job on **this** task's pictures, 51 tasks have a cut with both halves available elsewhere, and 68 can be written by a choice and an act out of other tasks' programs (27 of them with one other task's whole rule).
- Choosing the halves by use does better than choosing them by sameness. 20 choices and 23 acts of at most 8 lines, each serving at least two different rules, write 44 tasks, 36 of them not yet one operation. Arm A's 60 halves write 16 and 9. But that is still about one new task for each half learned. (counted)

**c. Whether practice closes the gap between shared and private halves is open.** Arm B for 12,000 steps (I ran it with the same script and data; their exam, measured):

| step of the 12,000 | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | 12,000 |
|---|---|---|---|---|---|---|
| choices, A | 59.5 | 52.8 | 61.9 | 65.0 | 70.6 | **72.2** [63, 81] |
| choices, B | 32.0 | 36.7 | 39.8 | 43.2 | 51.1 | **55.7** [48, 64] |
| gap | 27 | 16 | 22 | 22 | 20 | **16.5** |
| acts, A | 74.0 | 76.9 | 83.3 | 84.8 | 86.9 | **90.7** [83, 98] |
| acts, B | 59.8 | 64.3 | 68.8 | 69.5 | 75.5 | **78.3** [56, 93] |

The report read "practice closes it" from 31 points at step 1,000 and 17 at step 6,000. Much of B's last rise there came from the falling learning rate: at step 6,000 of the longer run, before the rate falls, B stands at 40 and not at 50 (A at 62 and not at 67).

| gap A minus B at the end of the run | 6,000 steps | 12,000 steps |
|---|---|---|
| choices, their exam | 17.4 [5.5, 29.2] | 16.5 |
| choices, my questions | 15.9 [3.4, 28.2] | 11.9 [-0.8, 24.4] |
| acts, my questions | 12.4 [-8.6, 38.3] | 10.5 [-7.6, 33.3] |

The change from doubling the practice is 1 to 4 points and far inside the noise. It could be closing slowly or not at all.
This is not proof that being shared helps. Arm B gets 43 to 46% of A's choices without ever practising them. The shared ones are easier, or close to things everyone has seen.

**d. The comparison with the long run was unfair to the long run.** 6 of A's 44 choice classes and 1 of its 7 act classes had been kept out of that run on purpose. On the ones it did practise it had 50% [40, 60] and 62% [42, 80] at epoch 100, not 44 and 58. Arm A has 63 and 90 on the same ones. The conclusion stays: more practice for each half helps. The regression for the long run becomes +23 points [11, 34] for shared choices instead of +18, and stays at nothing for acts (-9 [-48, 17]). (measured, computed again)

**e. Mark (e) could not be passed.** The trials were started when their deciding mark had already failed. The report says so openly. It means that the trials tested (a) to (d) only, and "this direction ends" rests on a count and on where the line of 15 was drawn. The 41 tasks behind that line are counted in another way (32 of them are "kind of act and colour"), so 41 + 15 = 56 adds unlike things.

## 3. The marks after this check

| mark | report | now |
|---|---|---|
| a. choices 70, acts 75 | passed only by the longer run | undecided for choices (69.5 to 72.2 after 12,000 steps), passed for acts |
| b. never met 50, from own pairs 40 | passed | passed (56 to 61 on my questions; own pairs not measured again) |
| c. one fixed program for 60% of the halves | failed for choices (38, then 50) | **failed**, not touched by anything I found |
| d. A minus B at least 10 on choices | passed, +17 | passed (15.9 on my questions). After twice the training 16.5 and 11.9: still above 10, but the interval of the second one touches zero |
| e. 15 new tasks | failed, 11 | 9 in one step, 16 in up to two: undecided as a count. The model writes 4 of 13 |

All five were needed, so the 5.7 hours stay unjustified. But the sentence "by the marks this direction ends" is too strong: with (e) undecided, no rule for ending applies. Ending it is a judgement, and I share it for the "only shared halves" run, for these reasons:

1. Private halves are long. In my cuts the private half has a median of 16 lines (17 in the report), and 236 tasks have one shared and one private half (229 in the report).
2. Half of the shared choices still have no single program that works on other tasks.
3. A half brings about one new ARC task on paper, the model writes about a third of those, and the evaluation tasks gain about 6 of 400 (estimated).
4. The project measured before that even perfect hand-written operations add 0.25 points in the base setting (read).

## 4. Extra trial: the old abilities can be kept

The report's trials destroyed what the model knew (22 kinds 82.5% to 3.3%, exchanges 100% to 0%). Is that the price of learning shared halves, or only of not practising the rest? I trained arm A's halves again with one old question in three (the 22 kinds, turns and exchanges), 9,000 steps, so that the halves got about as many questions as in arm A. One seed, 41 minutes. The marks are in `MIX_MARKS.md`, written before the start. (measured)

| % right | start | arm A | extra trial | mark | |
|---|---|---|---|---|---|
| choices, my questions | 0 to 4 | 66.5 [57, 76] | 67.4 [58, 77] | within 5 of arm A | passed |
| acts, my questions | 0 to 4 | 86.2 [76, 95] | 87.9 [79, 95] | within 5 of arm A | passed |
| two in a row, never met, my questions | | 56.3 [47, 65] | 57.0 [46, 67] | none | |
| the 22 practised kinds | 82.5 [79, 86] | 3.3 (report) | 82.9 [80, 86] | 75 | passed |
| exchange of two colours | 100 | 0 | 99.2 [98, 100] | 95 | passed |
| turns 2, 4, 5 | 99.2 [98, 100] | | 90.3 [87, 93] | none | lower |
| turns 1, 3, 6, 7 | 48.3 [44, 53] | | 32.7 [29, 37] | none | lower |
| kinds held out | 18.0 [13, 24] | | 7.5 [4, 11] | none | lower |

So the loss was a matter of missing practice. It is not free: the turns and the kinds held out went down. Ordinary ARC tasks were not in the mixture and the ARC score was not measured, so this trial does not say what happens to ARC.

## 5. What I would do next

**Something else, small: no run of its own, but a few of these halves as extra kinds in the practice that already works.**

- Not a long run with shared halves only, and not the 245 + 100 halves of the stopped run.
- Take the 17 halves that write 15 of the 16 tasks: 11 choices (among them the cells of one colour, the largest object, the smallest part, square objects, the dividing lines' panels) and 6 acts (cut out the chosen, paint it, erase it, and three more). List: `lists2_read.py`, `out/lists2_training.json`.
- Add them to the single-operation practice of the best setting (section 23 of the design report), once that run has passed its own check at 100 epochs. The extra trial says that this should cost the 22 kinds and the exchanges nothing, as long as they stay in the practice.
- Marks before the start: one fixed program for 60% of the added halves; the 22 kinds stay at 75% or more; and at least 8 of the 16 tasks really written by the model on new pictures. That last one asks the model and not the count; today it is 4 of the 13 tested.
- Do not expect a better ARC score from it (guessed from point 4 above).

If only one of these can be done, leave this direction and let the best-setting run finish.

## 6. What went wrong here, and what I did not check

- My first count of lists used the old operations with a size limit and lost some of them; it showed 20 added tasks. The corrected count, with every pair of old operations tried, gives 16. An earlier draft of this check said 10 and 15; it had missed that a5313dff is already an operation and that d9fac9be holds on 81% of 400 pairs.
- My first run of the count of shared halves was too slow and was stopped; the second finished. Two of my scripts crashed once (tasks without small pictures; raw answers overwritten). The raw answers were made again and gave the same scores.
- The test of whether the model writes the 16 tasks was made last, after I had seen the other results, with no mark, 12 pictures a task and small pictures only.
- Arm B at double length and the extra trial have one seed each. Two starts of the same settings differ by up to 5 points (read), so I do not lean on smaller differences.
- "From a rule's own pairs", "one fixed program" and "two shared codes write 8 or 11 of 17 ARC tasks" were read from their logs and code, not measured again. In the last one the best of up to four ways was picked on the pairs it is judged on, as the report says.
- The count of what a library chosen by use can write has the same limits as every count here: it takes perfect learning and the right halves for granted.
- The four numbers of the start model on halves (0 to 4%) only show that nothing was known before; it has no token for "empty".

## 7. Files

In `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/shared_halves/check`: `leak.py` (pictures), `marks.py`, `regress2.py` (long run on practised halves), `mine.py`, `recount1.py` to `recount3.py`, `private.py`, `library2.py` (my own cuts and counts), `lists2.py`, `valid2.py`, `oldold.py`, `spurious.py` (lists of two steps), `recheck16.py` (the 16 tasks on other pairs), `written_data.py`, `written.py` (does the model write them), `fresh.py`, `remeasure.py`, `gaps.py` (new questions, scores, gaps), `who.py` (variants, trivial halves), `b2/` (arm B, 12,000 steps), `mix/` and `MIX_MARKS.md` (the extra trial), outputs in `out/`. Nothing was changed outside this folder.
