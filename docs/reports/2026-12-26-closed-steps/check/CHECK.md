# Check of the small world

Closed 2026-12-26 09:19 KST. I did not build it. Numbers are % of whole answers with every cell right unless said otherwise. **[m]** measured by me, **[t]** measured by them, **[c]** counted, **[r]** read, **[g]** guessed. What counts was written first (`LIMITS.md`, 07:24 KST);
its three later changes are dated there, each made before the runs it names. "Which" and "do" = right after that part was taken from another task's program.

## What may be claimed

**In one made-up world, letting the training pair guess the marks between two closed steps *can* make "which things" and "what is done" exchangeable between tasks without being told (2 of 6 fair tries; without the guess 0 of 1), but no recipe does it
dependably, the runs that share give up 4 to 20 points on trained rules, it did not carry over to a changed world, and nothing may be claimed for ARC.** The success named in WORLD.md does not survive as a recipe. It survives as a proof that it is possible, and as a lesson about what is missing.

## The numbers

"Real choices" = without squares that contain "every thing", which is no choice at all. "One place" = only the first code is exchanged for "which", only the second for "do" (for A the better place). Counted where the arm knows all four rules, as in WORLD.md.

| Run | Trained rules | Which / do, as in WORLD.md: theirs → mine | Which / do, one place, real choices only (squares) | Shared? |
|---|---|---|---|---|
| A s1, s2 [t runs] | 83.2, 84.6 | 0.3 / 0.3 → 0.3 / 1.0; 0 / 0 → 1.0 / 0 | 6 / 5 (214); 7 / 7 (214) | no |
| A s4 (new) | 86.4 | 1.8 / 0.0 | 9 / 13 (230) | no |
| D s1, closed steps with marks | 77.4 | 0 / 0 → 0 / 0 | 0 / 0 | no |
| **D+ s2 (missing arm, new)**: Em without the guess | 69.4 | 0 / 0 | 0 / 0 (103) | no |
| A+ s1: trying, price, dreams, no states | 69.5 | 6.1 / 13.4 → 7.7 / 9.1 | 0 / 0 (114) | no |
| E s1 (picked among about 25) | 79.0 | 64.4 / 59.3 → 57.8 / 54.9 | 46 / 50 (188) | half |
| E s2 | 72.9 | 0.9 / 0.5 → 1.4 / 0.5 | 8 / 10 (130) | no |
| **E s3** | 80.4 | 83.9 / 74.3 → 83.1 / 73.3 | **83 / 87** (229) | **yes** |
| E s4 (new) | 66.9 | 36.1 / 42.9 | 15 / 14 (95) | no |
| E s5 (new) | 71.3 | 12.4 / 13.0 | 22 / 26 (127) | no |
| **Em s1** (merging variant) | 64.4 | 79.8 / 74.1 → 78.9 / 71.7 | **82 / 83** (142) | **yes**, trained −20 |
| **Em s2** | 76.7 | 86.5 / 64.0 → 85.7 / 64.7 | **90 / 92** (132) | **yes**, trained −8 |
| Em s3 (new) | 75.1 | 1.7 / 0.0 | 3 / 0 (121) | no |

- **Their counting is right.** Own network code on their weights, own reading of the rules, own fresh squares, 10 of their runs: every "which" and "do" within 7 points, trained rules within 1.4 [m]. In my run E s4 the two counts lie further apart (theirs 41 / 52, mine 36 / 43): there the result hangs on how many squares contain "every thing". All 15,000 task answers and 64,000 square answers agree with my rules [m].
- **Arm A is steady, E is not.** A reads 83, 85 and 86 on trained rules (mean 84.7) and never shares. **The winner E passes in 1 of 4 fair tries** (s2, s3, s4, s5); the four average 73 on trained rules. Without "every thing" s1 falls to 39 / 40 by their mark (limit 50) and s4 from 36 / 43 to 10 / 10. Em, set aside in WORLD.md for its score, shares in s1 and s2, but in my run of seed 3 (theirs was stopped unmeasured) it fell as well. By the full limits (trained rules at most 5 under A as well) E s3 alone passes; E s1 now lies 5.7 under the mean of A.
- **What holds in every seed of E:** never-met rules found by search over codes: 48, 31, 59, 35, 28, against 7 and 8 for A s1 and s2 in my search (theirs 48, 28, 66 against 15, 14) [m]. Not in every seed of Em: 37, 49, but 13 in s3.

## One example: a private word in the best run

Rule "stretch the things with a hole upwards", E s3, codes [131, 292]; 292 is "stretch upwards" in WORLD.md's own example.

```
 asked               marks after step 1    answer of E s3 (right)    "stretch EVERY thing upwards"
 . . . . . . . .     . . . . . . . .       1 1 1 . 8 8 8 8           1 1 1 5 8 8 8 8
 . . . . . . . .     . . . . . . . .       1 1 1 . 8 8 8 8           1 1 1 5 8 8 8 8
 1 1 1 . 8 8 8 8     # # # . # # # #       1 1 1 . 8 8 8 8           1 1 1 5 8 8 8 8
 1 . 1 . 8 . . 8     # . # . # . . #       1 1 1 . 8 8 8 8           1 1 1 5 8 8 8 8
 1 . 1 . 8 . . 8     # . # . # . . #       1 1 1 . 8 8 8 8           1 1 1 5 8 8 8 8
 1 1 1 . 8 8 8 8     # # # . # # # #       1 1 1 . 8 8 8 8           1 1 1 5 8 8 8 8
 . . . . . . . .     . . . . . . . .       . . 5 5 5 . . .           . . 5 5 5 . . .
 . . 5 5 5 . . .     . . # # # . . .       . . 5 5 5 . . .           . . 5 5 5 . . .
```

Step 1 marks everything, the 5 too, yet step 2 stretches only the two rings. "Everything marked" has become a private word for "those with a hole". It was free for that: no trained rule says "stretch every thing". In E s3, 35 of 36 tasks "with a hole:
stretch" work this way; given a grid with everything marked, its stretch codes act on the holed things only in 71%, on everything in 15%. The same private word arose by itself in E s1 (62 against 6), E s4 (54 against 6) and Em s3 (58 against 6) [m].

## Ways it could be wrong

| Suspicion | Found |
|---|---|
| "The state is honest: 0.0% of 760 answers change" [t] | That test can hardly fail: in 93% of the 760 cases both states were identical. In my count 87 of 1,456 differ in E s3, none changes. A better test: with the true cells drawn in, 99.9% of right answers stay right in E s1, s3, s4 (99.8 in Em s2, 98.8 in Em s1, 89.4 in the fallen E s5). So mostly honest, but neither test sees the private word above |
| Second step only works on met pairs | No. Marks drawn by me, each "do" code on all 18 choices, E s3: 97 on met pairs, 84 on never-met ones, but 27 on "every thing" where it was never met [m] |
| Zeros of arm A | Forced: in 87 to 100% of its cases both codes differ, so the exchange copies the donor's whole program, which the condition excludes. One place at a time: 8 to 24, on real choices 5 to 13. The distance to the sharing runs (82 to 92) stays |
| Number of cases | The 700 squares are only 89 different ones. Mean over different (ordered) squares, E s3: 82 / 72, same picture |
| Never-met rules nearly the same as met ones | One is ("keep only those not touching the border" = "erase those touching it"); a trained rule fits the shown pairs of 28 of 1,788 tasks. Without them E s3 reads 42.0, with them 41.7. No leak |
| Host or donor already gives the wanted answer | Properly excluded. Wrong part, when it truly is another part: 11 (which), 1 (do) in E s3 |
| Choices that fail are not counted | True: "touching the border", "not touching it" and "the most frequent shape" got no code in any of 8 runs and make up 5 of 326 cases. Over all squares E s3 has 61 / 44, not 83 / 73 |
| Told by a side door | Two codes with separate halves of the book and one layer of marks on coloured cells *are* "which, then do". 200 tasks a rule, all rules equally often; a task meets another with the same "which" in about 1 of 6 rounds of trying [c]. Not tested: choices that marks cannot name |
| Size, data, length of training | Same tasks and updates, sizes within 0.7%. E takes twice the time and uses the asked pair's answer in training |
| Best of many | Yes: that is what broke. Also, one seed run twice on the card is not one result: s4 at update 1,500 had "do" 30 in a run I stopped and 0 in its repetition |
| "Stop a run that reads 0 after a third" [t] | Held in my new runs E s4, E s5 and Em s3 (0 at a third, fallen at the end), but would have stopped their own E s1 (0 / 3 there). A sign of my own that needs no rules (share of the commonest first code) failed: it promised s4 and s5 |

## The missing arm

D+ was written into `arms.sh` and never run: closed steps, marks, trying, price, dreams, merging, but **no guess of the state from the pair**. Result: which 0, do 0, trained 69.4; the first place kept a single code for every task and marked nothing (one try) [m]. So the
guess is what keeps the first step alive. It is needed, not enough. (I first planned it at E's settings; as E mostly fails, I took Em's before anything was read.) A+ differs from Em, not from E, by the state and the guess, so compare it with Em s1.

## Changed world

12×12 canvas, 18 other choices (bottommost, widest, second largest, has a twin, upper half ...), 22 other deeds of 8 kinds (whole rows and columns, shadow, cut an edge, spread its colour, flip, echo ...), 150 private rules instead of 73, same settings and updates.

| Run | Trained rules | Private rules | Never met, read | Which / do, squares where all four rules are known | Which / do over all 700 squares (wrong part) | First step does nothing |
|---|---|---|---|---|---|---|
| A s11 | 58.3 | 98.2 | 10.7 | 0 / 0 (61, 68 squares) | 4 / 7 (4 / 0) | – |
| Em s12 | 35.3 | 98.4 | 8.2 | no square to count | 19 / 14 (13 / 0) | 84% of tasks |

**The marks do not stay** [m]. Em falls in the usual way and ends 23 points under A; the small lead over all squares is a trace, not sharing. That arm A shares nothing does stay. But the test is weak against the recipe: this world is harder, A itself reaches only 58 after the same 9,000 updates, and it is one try each.

## What the failure teaches, and what to copy

- **Where a run falls, the first step goes idle and the second code names the whole rule**: step 1 does nothing on 42 to 82% of all known tasks in the four fallen runs of the first world and on 84% in the changed one, 2 and 10% in E s3 and s1 (but 28 and 54% in Em s2 and s1, so it is no safe alarm) [m]. Carrying out is not the obstacle; which code
  comes to stand for which choice is a lottery between seeds [m]; why it falls one way or the other I do not know. The same failure is in the project's history (row 9 of `../history/HISTORY.md`), and there it ended only when the first part got a target of its own [r].
- **No setting is ready to be copied to ARC size.** If one is tried, copy the form and the pressure, not the recipe as a whole:
  1. state = rounded grid + one hard yes/no layer on coloured cells; a step reads the state and its own code only (alone: 0 / 0);
  2. the guess: the asked pair with its answer proposes the marks, step 1 has to foretell them (weight 1; the guess is pulled back towards the step by 0.05 rising to 0.2), the answer is asked for along the guessed and along the own marks (without it: 0 / 0);
  3. other tasks' codes tried place by place over the guessed marks: 6 a place, judged on two pairs, taken over only under 4 nats, price 2 × −log of the code's share; put-together programs read back, weight 0.1, in the last third;
  4. the merging phase (from 60%: no new codes, 6 nats, price 4) only with a way out for tasks whose code does not do the job: it cost 8 to 20 points.
- **Add before going there [g]:** (a) a signal that pins step 1, such as short practice of choices alone or a target for the changed thing read from the pair; (b) states from elsewhere for every second code, "everything marked" and "nothing marked" included, so that no pattern stays free as a private word;
  (c) a gate: the small world has to pass in at least 4 of 5 tries, on real choices, before an ARC training is spent on it.
- **Tests to carry over:** exchange at one place, real choices only, over all squares as well; second step on marks drawn by us; share of tasks where step 1 does nothing.

## Failed, departures, not checked

- E itself was not run in the changed world. After it had failed 3 of 4 fair tries I gave the card time to Em (third seed, and changed world), noted in `LIMITS.md` before those runs. So the task's "winner in a changed world" is unanswered; only its merging variant was tried.
- D+ and the two arms of the changed world are one try each. What is said on reliability rests on 4 fair tries of E and 2 of Em; 2 of 6 is a rough figure.
- E s1 differs from their "which" by 6.6 points, just over my own limit of 6 (fresh squares). My search for A is weaker than theirs (one best program kept, not six).
- A first start of E s4 and s5 (6 min) and of D+ (2 min) was stopped by me: too slow for the 25-minute limit, and the change of plan above.
- Not checked: B and C beyond a recount of B, programs of three steps, choices that marks cannot name, fewer tasks a rule, whether longer training rescues fallen runs, search over codes in the changed world (stopped after 14 min) and for A s4, arm A given E's computing time, anything on ARC. Why "touching the border" never gets a code is unknown.
- Card 3 only, 107 of the 120 minutes allowed, stopped runs included. About 2 hours in all, begun 07:23 KST. Nothing in the repository, in /data or in `world/` was changed.

## Run it

In `own/` (`PY` as in WORLD.md): `recount.py` (all marks), `oneplace.py`, `state.py`, `message.py` (the private word), `search.py`, `audit.py`, `lean.py`, `table.py`; network `ownnet.py`, rules `ownrules.py`. Example: `$PY -B message.py ../../world/out/Ea_s3.pt Ea_s3`.
Results in `own/marks/`. New runs: `same_world/out/` (`E_s4`, `E_s5`, `Em_s3`, `Dplus_s2`, `A_s4`) and `changed_world/out/` (`A_s11`, `Em_s12`; world made by `build.py`). `train.py` there can stop and go on with bit-identical results.
