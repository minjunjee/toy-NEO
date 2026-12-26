# A program is a list of rounds: mark some cells, then change only what is marked

Design 2, 2026-12-26 KST. Angle: the owner's first wish (codes that different tasks share) decides the build; the score is kept by leaving today's path as it is.
[M] measured, [C] counted, [R] read in earlier reports, [W] worked out, [G] guess. Nothing was trained at ARC size.

## 1. The idea

**Nothing happens to what is not marked, and nothing is marked where nothing happens.** Both halves can be read off any pair, without naming a rule. In training the first half is enforced by hand: between marking and changing, a **twin** of a changed thing (same shape and colour, elsewhere on free ground, not marked) is put into the picture and, unchanged, into the answer.

Example: the last round of ARC training task a61f2674, "erase the grey bars that are left". The twin is the grey bar at top right:
```
picture + twin  marks           wanted
........5       .........       ........5
..1.....5       .........       ..1.....5
..1...5.5       ......#..       ..1.....5
5.1...5.5       #.....#..       ..1.....5
5.1...5..       #.....#..       ..1......
5.1.5.5..       #...#.#..       ..1......
5.1.5.5.2 (x3)  #...#.#.. (x3)  ..1.....2 (x3)
```
A code that privately means "erase everything grey" erases the twin and is wrong. "Erase what is marked" is right, and is the same code for every task that erases. A private name for a whole rule stops paying.

## 2. The build

A **round** = one marking code (book of 64) + one changing code (book of 128). A **program** = any number of rounds, closed by nothing or by a remainder: today's six codes, read from (picture reached, answer). **State** = grid + one yes/no layer of marks (the small bounded context), emptied after each round.

| part | what happens | shape |
|---|---|---|
| read | today's programmer reads each shown pair (current picture, answer); end token → 2 new read matrices → mean over pairs → nearest codes | (B, P, 384) → (B, 2) |
| canvas | all cells of the rectangle that holds every grid of the question, plus 0–3 rows and columns at random; 10 colours and "outside" | (B, N) colours, (B, N) marks, N ≤ 900 |
| network | code as first token, a cell = colour + mark embedding; today's looped layers 2–5, two iterations, every cell sees every cell | (B, 1+N, 384) |
| marking step | head 384 → 1; the picture is copied, not written | (B, N) yes/no |
| changing step | head 384 → 11; the marks are emptied | (B, N) colours |

**State between steps in a model that writes token by token:** it does not write them. The same layers fill a state in one parallel pass over all cells; it is rounded to a real picture (straight-through gradient) and embedded afresh, and nothing else passes on. The token-by-token writer still writes the ordinary answers.

**Whole task.** a61f2674 = [largest][paint 1] [smallest][paint 2] [colour 5][erase], right on all 3 pairs; ea32f347 is the same list with [paint 4] last, right on 5 of 5 [M: hand-written steps, no network]. The state after each step, first pair, first row left out and last row standing for three:
```
picture     largest     paint 1     smallest    paint 2     colour 5    erase = answer
..5......   ..#......   ..1......   .........   ..1......   .........   ..1......
..5...5..   ..#......   ..1...5..   .........   ..1...5..   ......#..   ..1......
5.5...5..   ..#......   5.1...5..   .........   5.1...5..   #.....#..   ..1......   (twice)
5.5.5.5..   ..#......   5.1.5.5..   .........   5.1.5.5..   #...#.#..   ..1......
5.5.5.5.5   ..#......   5.1.5.5.5   ........#   5.1.5.5.2   #...#.#..   ..1.....2
```

## 3. Training and use

The running trial with 100,149 further tasks (MANY) stays token for token. Added: 32 list questions an update (12 practised, 20 further; answer as large as the picture), weight 0.5.
1. **Guess of the marks**, training only: the programmer reads the asked pair, a head per cell says what was marked. It starts from the things in or round which the pair shows a change and may learn away from it. The marking code is pulled to the guess.
2. Twin and one thing from another task are pasted. The changing code must give the edited answer, from the guessed marks and from the marking code's own marks.
3. **Six codes of other tasks are tried** at each place on two edited pairs; the best is taken if it explains them, commoner codes being cheaper. This makes codes that do the same equal in *name*.
4. Lists of 1–3 rounds put together from codes in use are run and read back (weight 0.1).
5. Gradient goes through one round. **Earlier rounds** are found with codes already learned: a round is accepted if, in every shown pair, each cell it changes then has the answer's colour (true for all rounds above [M]); (picture reached, answer) is then a new question. Move first, paint later fails this rule and is left to the search. Only the better half of an update's list questions counts, so misfits push nothing.

**Told:** a step marks or changes; unmarked things stay; a thing = touching cells unlike the ground. **Not told:** rules, chosen cells, operations, which tasks share, number of rounds. (12 practised operations a batch are told, as today.)

**At test time** lists are searched: all 64 × 128 rounds on the shown pairs, longer lists by a beam in which the programmer proposes from each picture reached. A list counts only if it reproduces every shown pair, also when found with one pair left out. Its answer is then the first attempt, today's top vote the second. **No list: today's six codes and two votes, unchanged.** The score can fall only where a wrong list displaces the second vote.

## 4. Evidence from the small world, in the two seeds where the best earlier arm (E) fell

Right answers in % after moving the "which" / "do" half of a program between tasks (wrong half in brackets):

| arm | seed 5 | seed 2 |
|---|---|---|
| E, after 9,000 updates [R] | 10.6 / 13.1 | 0.9 / 0.5 |
| F: things of other tasks pasted, 4,500 updates [M] | 53.1 (10.5) / 53.8 (4.4) | 0.0 / 0.0 |
| G: F + twin + guess starts at the change, 4,400 updates [M] | **44.0 (13.3) / 68.7 (4.0)** | **62.7 (11.9) / 82.1 (4.5)** |

By the limits written before, G is **partly** a pass (asked: both halves ≥ 50 and ≥ 40 above the wrong one in both seeds). The gain is seed 2; in seed 5 "which" fell and "do" rose. Only two seeds, F stopped early by me; twin and start of the guess are not told apart; G's learning rate had run out, F's had not. Rules known from training: 59.1% and 56.4%, under my guard of 74 (E after 9,000 updates 71–73).

**Where G still fails [M]: marking, not changing.** With the truly chosen cells drawn in by us 92% / 86% of the answers are right (seed 2 / 5), with its own marks 59% / 56%. 11 and 10 of 18 choices (largest, smallest, touching the border ...) have no code that marks them exactly. Private words are not gone: with *everything* marked by us the answer is still the task's own in 21% / 13%.

**Why the twin [C, 7,741 pictures]:** a private whole-rule name stays right in 62% of the pictures with a thing of another task, in 29% with a twin. A twin finds room in at least half of the pairs of 38.8% of the 400 training tasks and 56.8% of 2,000 further tasks; twin or other thing 57.0% and 69.8%.

## 5. Cost

**Training.** [M: real network, random weights, 8 questions, beside another training] ordinary batch 189 ms and 5.1 GiB; three passes of 8 list questions 41 ms and 0.56 GiB; trying 6 codes a place on one pair 43 ms. [W, at mean sizes: 168 cells a canvas, 288 tokens a pair] an update takes **1.35 times** as long: 8.5–13 hours for 330 epochs against MANY's 6–9.5. Run after the ordinary batch, the new part leaves the peak at 55 GiB.
**Use.** [M] one step on 32 pictures of 30 × 30: 40 ms. [W] all single rounds of a task: 6 s; 400 tasks: 40 minutes, with longer lists 1–2 hours.
**Files,** about 750 lines in a copy of the tree: `neo_lists.py` new 260 (step, pasting, guess, trying), `tinytransformer.py` 60 (books, heads, parallel pass), `more_tasks.py` 70, `train.py` 45, `build.py` + `common.py` 25, `neo_program.py` 10, search 200, joining attempts 30, marks 80.

## 6. The score

Lists add only on tasks they explain (43–46 of 400 training tasks can be written with practised operations [R]), so expect MANY's level, 56–60 [G]. Looped mdlARC's 66.2 (best setting 80.5) is **not** reached by this alone: rounding to six codes costs about 5 points, the rest of NEO another 5 (56.5 / 61.4 / 66.2 [R]). Once shared codes live in the lists, the remainder could be passed unrounded (61.4; best setting 73.25 [R]): a second run, and the owner's decision.

## 7. Marks, fixed before any run (control: MANY seed 42; epoch 100: moved parts 3.6, wrong 1.7 [R])

| when | pass | stop |
|---|---|---|
| gate: small world, 5 new seeds, 9,000 updates | which and do ≥ 50, ≥ 40 above the wrong half, in 4 of 5; known rules ≥ 74 | 2 or fewer |
| epoch 50 of 330 | lists alone right on ≥ 40% of the 22 practised kinds; marks empty or full in ≤ 50%; changing code follows marks drawn by us in ≥ 50% | empty or full in > 80% |
| epoch 150 | moved halves ≥ 10 and ≥ 5 above wrong | ≤ 3 |
| end, sharing | which and do each ≥ 25 and ≥ 15 above wrong; same change → same changing code ≥ 10% | ≤ 5 = not shared |
| end, score | not under MANY by more than 4 | < 52.5 |

## 8. How it fails, and my odds

- **Likeliest:** marking codes stay poor or private (see 4). Shows in the small world by update 3,000, at ARC by epoch 50.
- **Next:** real tasks are not of this form. Of 400 ARC programs cut into steps with picture and chosen cells between, 148 have only short steps [R]; 34.5% of the training tasks have an answer of another size [C] and get no pressure. Then practised kinds share and real tasks do not. Shows at epoch 150.
- Left out on purpose: numbers and colours handed on (268 of 400 instead of 148 [R]). Eight free bits nearly name a rule; they come once marks alone work.

Odds [G]: sharing at ARC size 25% (gate passed: 45%); score not falling 75%; rising by 4 or more 10%.
Untested: everything at ARC size, the "better half" rule, the rule for early rounds in training, lists longer than one round, the search. Scripts: `small/` (`MARKS_small.md`: limits and their changes, with times) and `arc/`.
