# Marks, written before the first trial

25 December 2026. When I wrote this I knew the counts in part 0 and the speed of 150 throwaway steps of arm C (for memory and time, no exam asked). No arm had been trained and no checkpoint had been put through the new exam.

## 0. What I already knew (counted on programs and grids, no network)

- 17 of the 400 training tasks can be written with one choice and one act that are both in arm A, any colour allowed. 6 of these 17 are already one of the 22 practised operations. So 11 tasks are new.
- 12 of 400 tasks have a cut whose two halves are both really used by another task. For 5 of them both halves are at most 8 lines long.
- 4 of the 400 evaluation tasks (demonstrations only) can be written with two halves of A.
- 7 of the 12 shared acts are "cut out", "paint in one colour" and "erase", which the finished model already practised in another form.

## 1. The trials

Same start (finished bank model), 6,000 steps, 11,000 tokens a step, learning rate 2e-4 (60 steps up, flat, falling over the last 30%), two choice questions to one act and one "between". Exam at 6 points. Unit of drawing and of all intervals: the class (halves that differ only by a turn or a colour count once).

| arm | choices | acts |
|---|---|---|
| A: used by two or more ARC tasks | 48 in 44 classes | 12 in 7 classes |
| B: used by one, matched | 45 in 44 classes | 7 in 7 classes |
| C: all practised halves (contains A and B) | 252 in 230 classes | 101 in 89 classes |

## 2. A long run with only shared halves is worth 5.7 hours if ALL of these hold

| | mark |
|---|---|
| a. arm A learns the halves | choice alone 70% or more, act alone 75% or more (the marks of the long run) |
| b. they join | both in a row, pairing never met, shown by other rules: 50% or more; from the rule's own pairs, where these settle it: 40% or more |
| c. one code for a half | one fixed program is right on 80% of other tasks' pictures for 60% or more of the halves, choices and acts each |
| d. sharing is the reason, not the small number of halves | A minus B on choices at least +10 points, interval above 0 |
| e. it can matter for ARC | at least 15 of the 400 training tasks become writable that are not already one operation. The project's own mark is 56 tasks and the best model has 41, so 15 are missing |

If a, b and c hold but d does not: concentration on few halves is what helps. Then a long run is a question about HOW MANY halves, not about shared ones.

## 3. This direction ends if ANY of these holds

- Not learnable: arm A is under 50% on choices or under 60% on acts at the end, and it is no longer rising (less than 3 points gained between two thirds and the end); or it still misses these after the run of twice the length.
- Not a code: one fixed program works for under 30% of the halves of A.
- Cannot matter: mark e fails. By the counts of part 0 it already fails (11, not 15). So the trials can only save the direction by showing something that changes what is in reach, for example that private halves are learned just as well. They cannot make the "only shared halves" run worth 5.7 hours by themselves.

Between the marks of 2 and 3: undecided.

## 4. "Not learnable" against "not yet learned"

"Still rising" = arm A gains 3 points or more in choices or in acts between step 4,000 and step 6,000. The learning rate falls in that stretch, which by itself lifts the numbers, so I also compare with the run of twice the length at the same step. If A is still rising, that run is done.

## 5. What I expect (guessed)

A: choice 70, act 85. B: choice 60, act 65. C: choice 40, act 45. Never met in a row, A: 50. One fixed program: 50% of the choices, 70% of the acts of A. The single operations fall to about 40% and the colour exchanges below 50%, since nothing protects them here.
