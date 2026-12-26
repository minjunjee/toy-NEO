# The second gate: limits and arms, written 2026-12-26 15:58 KST, before any training of these arms

The first version of this file (old/LIMITS.md, 14:13 KST) stands in its limits; two arms have become four, two things are repaired and two are added. Why: four audits between 14:35 and 15:52 KST.

## What was wrong or weak, and what is done

| found | done |
|---|---|
| **A fault of gate2.py:** its loader pasted nothing into the picture between the steps (0 of 960 questions; in the first gate 516 of 960), because the arm has another name than "paste" | repaired; tests_cpu.py now takes the questions from the loader itself: 957 of 1,920 have a pasted thing, the same as in the first gate |
| **The tries hardly act at this size.** Another task's code was taken only if it cost under 4 nats in all. 4 is a number of the small world. Here a task's own code costs about 22 nats in the median, so another code was taken in 1 to 2% of the tasks. A likely reason why so little is shared, not shown | arms *right*: another task's code may be taken also if with it EVERY cell comes out right (marks of the first step, answers of the second), whatever it costs in nats; and among all codes with which every cell comes out right, the task's own included, the most used one is taken. Arms *cost*: as in the first gate |
| **"which" did not name the colour** in the trial of 537 updates (near chance), and in seven dense trials with the colour beginning at a tenth of the code's size | the colour begins at the code's own size (MIX=1), all arms. In a dense trial the right colour was then named in 88% after 300 updates |
| Tasks whose choice is one colour are 981 of 8,618, 1 in 9 | in the first 1,000 of 3,000 updates half of every batch is drawn from these 981 (FIRST=1000), all arms |
| Limit 3 can be passed by colours alone | the verdict asks the same of the pairs whose common choice is no colour |

## Arms, one seed each, 3,000 updates, side by side on card 2

| arm | first codes | another task's code is taken | 
|---|---|---|
| colour_cost | 256 | under 4 nats |
| colour_right | 256 | under 4 nats, or all cells right |
| few_cost | 64 | under 4 nats |
| few_right | 64 | under 4 nats, or all cells right |

In all four: a colour or none beside each of the two codes; demonstrations in another colour naming than the question; things pasted between the steps; losses, price, rates as in arm *half* of the first gate (the new colour matrix at the network's rate, 2e-4), from the same network (MANY, epoch 150).

## Limits: go = the first four in one arm, and 3b

| | first gate | go | stop (all arms) |
|---|---|---|---|
| 1. marks exactly right, 402 held tasks | 58.7 | >= 50 | < 31 |
| 2. with another task's first code and colour | 24.6 | >= 20 lower than 1 | |
| 3. same first code (the code alone): same choice, other deed / nothing in common | 2.5 / 1.1 | >= 10 and >= 3 times | < 1.5 times |
| 3b. the same, only choices that are no colour | | >= 10 and >= 3 times, both sides counted over pairs in which neither task chooses by a colour | |
| 4. second code and colour over right marks: same deed / other deed | 93.6 / 1.4 | >= 70 / <= 10 | |
| 5. marks right on the 43 held tasks whose choice only a colour can name | 11.6 | >= 50, reported beside the go | |

3 without 3b is called "shared through the colours only" and is no go: a code for "the things of the colour beside me" is then shared, "the largest" is not. 5 is not needed for the go; without it the sharing came, but the colour place does not do what it is there for.

At 1,500 updates or more: stop if marks are right in under 15 in all arms. Between go and stop: no long run.

## What it can and cannot show

- **Four arms are four chances.** Limit 3 moves by 3 to 4 points between evaluations of the same network size (audit). A go by less than 4 points in limits 1 to 4 is repeated with a second seed before a long run.
- 64 names in place of 256 make every two tasks alike more often. Only the ratio of 3 guards against that.
- Limit 3 is also reported for pairs in which both tasks' own marks are right: a shared code that does nothing right is no sharing.
- With the code alone, "do" may be right with a code of the "other" deed where the two differ only in the painted colour. That is wanted; such pairs are reported apart.
- In 402 tasks 5 points are noise (2 standard errors), in the 43 colour tasks 15.
- All arms have the new colour size and the easy tasks first. The four together therefore do not show which of the two was needed; *right* against *cost* and 256 against 64 can be read, with one seed each.
- No network of these arms saw demonstrations in the question's own naming in training; the exam shows them so.
- If 3b misses while 3 passes, the next step is to practise single choices, told which, as the 22 kinds of single operations were.

## Order

*colour_right* and *few_right* first, side by side, about two hours. Then *colour_cost* and *few_cost*, to see whether the new rule for taking codes did it. "All arms" in the stop rules means the two that run together.

## Checked by two others, 16:02 to 16:21 KST, before the start

- The training text differs from the first gate's in 11 places, all of them meant. With TAKE=cost every choice of the tries equals the first gate's (1,152 of 1,152).
- The rule *right* hardly acted as first written: with it all right, a code was only allowed and still had to cost less than the own. It took another code in 1.4% of the tasks. As it stands now 7.1% for the first code and 4.8% for the second, against 1.2% and 1.2% with *cost* (168 tasks, the first gate's network).
- 3b compared pairs without a colour with ALL pairs that have nothing in common. A third of those are a colour choice against another, which share nothing for that reason alone. A network could have passed at a true ratio of 2. Repaired in the verdict.
- Seven of the 402 held tasks share at least one pair of pictures with a training task up to turning and colour names (h019673 and s086032 all six pairs, s078492 three, four others one). At most 1.7 points of limit 1. The first gate had the same.
- In the first gate's network only 16% of the 600 hand-made tasks have right marks. Limit 3 over pairs with right marks in both rests on some 200 pairs there; it is printed beside the limits.

## Expectation [guess]

Marks 55 to 60 in all. Limit 5 passes in at least one arm with 60%. Limit 3 in *cost* with 20%, in *right* with 45%; 3b in *right* with 25%. A go in one arm or another: 25%.
