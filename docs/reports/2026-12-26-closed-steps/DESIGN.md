# Two closed steps on the ARC model: the final design, and why its long run should wait

Limits fixed 2026-12-26 11:30 KST. **[m]** measured, **[c]** counted, **[r]** read in the other reports, **[w]** worked out, **[g]** guessed.

**In plain words.** A program is two steps. Step 1 reads one code and marks things on the picture. Step 2 reads a second code, sees only the picture and the marks, and paints the whole new picture at once. If this works, "the largest thing" and "erase it" are two codes that other tasks can use too.

I trained this for 18 minutes on the real network. One half works. The network gave the task "erase the things without a hole" the second code 193. I put 193 into another task, "paint the largest thing 3", on other grids, and drew the right marks in by hand:

```
picture    marks (drawn by us)    answer with code 193 (right: the largest thing is erased)
7777.      .....                  7777.
.....      .....                  .....
.7..7      .#...                  ....7
.7.7.      .#...                  ...7.
777..      ###..                  .....
```
Where a task's own second code is right, the code of another task with the same deed is right in 83%, the code of another deed in 0% [m]. In NEO so far such exchanges worked in 0 to 1.5% [r]. **So "what is done" is a shared code at ARC size, once the marks are right.**

The other half does not work. On new tasks whose choice has a simple name, step 1 marks the right things in 15%; always marking the largest thing would give 36% [m]. The 29 hand-made tasks about "the largest" have 24 different first codes [m]. So hardly any whole program with a borrowed code is right yet.

**My advice: do not start the 3.5-hour ARC run now.** First spend about 1 h 50 min of a shared card on step 1 alone. The script is ready (section 5) and says go or stop by limits already fixed. My guess for "go" is 25%.

## 1. The three designs

| | 1: branch from MANY | 2: twin, long training | 3: halves read apart |
|---|---|---|---|
| tests the cause (steps on a finished state) | yes, but step 2 could ignore the marks | yes, strongest pressure to use them | partly: a fixed function makes the middle state |
| small world: *which* / *do* moved [r] | 48 / 55, 43 / 62 (two worst seeds): open | 63 / 82, 44 / 69 (two seeds): partly | failed in 3 of 3 seeds |
| NEO; what is told | yes; a hint which things changed | the same | the same, and the pair is cut for the reader |
| risk for the score | small: today's path stays | larger: lists are the first attempt | small |
| card, new lines [their figures] | 3.4 h, 700 | 8.5–13 h, 750 | 0.75 + 7 h, about 600 |
| first clear failure | 32 min | epoch 50 of 330 | 45 min |

**Taken: design 1.** From 2: an unmarked copy (the twin) of a marked thing is pasted between the steps; the guess of the marks starts at the fixed rule; step 1 only marks, step 2 only changes, with one *do* code. From 3: a list must also repeat a left-out demonstration; and, as second arm of the gate, *which* is read from "picture → marked things alone".

## 2. The attack on the card

Two arms, 598 and 596 updates from epoch 150 of MANY, examined on 400 held BARC tasks. They differ only in the pasting. Limits written first (`MARKS.md`).

| % exactly right [m] | pasting | none | limit | verdict |
|---|---|---|---|---|
| step 2 over the rule's marks / nothing marked | 25.8 / 0.5 | 25.2 / 1.5 | 10, and 3 times | **uses the marks** |
| twin in / same questions without twin | 27.3 / 29.0 | 20.5 / 29.5 | "nothing marked" halved | pasting helps a little (2 against 6 questions) |
| step 1's marks | 5.7 | 4.0 | 10 | **open, poor** |
| one code moved, whole program, *which* / *do* | 3.1 / 1.2 | 4.2 / 2.7 | 10 | none: short training |
| second code moved over right marks: same deed / other deed | 82.7 / 0.0 | 75.4 / 0.8 | 70 / 10 | ***do* is shared** |

Design 1's own trial had 5.0% with and without marks [r]. Both my arms are cured of that, so the cure is probably mostly the guess that starts at the rule.

**Why does step 1 fail? Four explanations tried [m].**
- *Its code holds the deed, not the choice:* true. Tasks with the same deed and another choice share it in 14.5%, with the same choice and another deed in 1.5%, with nothing in common in 1.0%. Reading it from "picture → marked things alone" (177 more updates) took the deed out, but the choice did not come in: 14.3 against 11.6%, only 33 codes left, right marks down to 2.0%. "Open" by my limits, no cure in substance.
- *The wrong code is picked:* partly. The best of all 256 codes, chosen on the shown pairs, lifts right marks from 6.9 to 11.3%.
- *Only the threshold is wrong* (nothing is marked in 48.5%): no. Always marking at least one whole thing gives 15.5%, always the largest 14.8%. This passed my limit of 12, but I had set that limit without a chance level, so I do not count it.
- *Step 1 ignores its code:* no, it uses it weakly. A marked cell stands above an unmarked one in 58.0% with the own code, in 51.4% with another task's; 50 is chance.

**Not told apart:** too little training (about 6% of the full run's list questions [w]), or too few common choices. A library of 70 simple choices names the marks in only 28.5% of the 8,618 training tasks; in the small world every choice is common. Still, 23 choices other than colours have 50 tasks or more [c].

**Search as second attempt [m]:** 1.4 s a task. For 11 of 160 held tasks a list repeats all shown pairs, and 9 of the 11 are then right. The check filters well; little passes.

## 3. The attack on paper: ARC training tasks

| task | step 1 / step 2 | verdict by the rule's marks [c] |
|---|---|---|
| `b2862040` | has a hole / paint 8 | fits |
| `810b9b61` | closed loop / paint 3 | fits, same choice as above |
| `a5313dff` | has a hole / fill with 1 | fits, but a dot inside the hole is marked too |
| `3631a71a`, **30 × 30** | the 123 cells of colour 9 / complete by symmetry | fits; a hard deed |
| `05f2a901` | one colour / move until it touches | fits |
| `484b58aa`, **29 × 29** | repair a pattern | **misfit**: 3 of 586 things marked, without sense |
| `1e0a9b12` | all things / fall | **wrong choice**: marked is only what can fall |
| `06df4c85`, 20 × 20 | join equal cells | choice without a simple name |
| `1f85a75f`, 30 × 30 | cut one thing out | size changes: six codes |

Some but not all things are marked on every pair in 125 training tasks; 62 of them have a choice the library names. For the evaluation tasks (demonstrations only) it is 168 and 72 [c]. So lists can speak about **at most about 72 of 400** with a simple choice.

**History [r]:** parts that were told and practised came apart; parts left to be found did not, also not with 100,149 tasks (MANY, epoch 150: 1.5%). In all four small-world runs above *which* came out behind *do*, as in my trial.

## 4. What to build after a "go"

**Mechanism.** Today's six codes and losses stay. For a list question:
1. *Read:* each demonstration alone, as today; two new places read the mean end state (384 → 32 → nearest of 256 own codes): *which*, *do*.
2. *Step 1:* START, the *which* code in the end tokens, the asked picture; the 28 layer applications once; one number a cell, above 0 = marked.
3. *Step 2:* the same tokens, a learned vector added on marked cells, the *do* code in the end tokens; ten numbers a cell = the new picture. No step sees a demonstration.
4. *Training only:* the guess of the marks = ±5 from the fixed rule `changed` plus a learned correction from the asked pair with its answer. Twin in 85%, a thing of another task in 50%, in picture and answer, unmarked.

Loss = answer over the guess on the pasted picture + answer over step 1's marks + step 1 foretells the guess (pull back 0.1) + guess stays at the rule (1 → 0.2 at 60%) + 0.25 × code distance. At every second update six codes of other questions are tried at each place; one is taken if it costs under 4 nats, plus a price of 2 × −log of its share. All this runs in `arc/trial.py`, `arc/steps.py`.

**Files** in a copy of MANY's tree (`many_tasks/final/tree`), about 450 lines [g]:

| file | change |
|---|---|
| `list_steps.py`, `changed.py`, `paste.py` (new) | from `arc/steps.py`, `rule.py`, `paste.py` |
| `list_tasks.py` (new) | questions as a function of (seed, epoch, update), like `more_tasks.py`; same-size tasks, some but not all marked; 20 pool + 4 ARC training tasks an update |
| `list_start.py` (new) | weights, optimizer, learning rate, data order of MANY epoch 200, like `argument_start.py` |
| `tinytransformer.py`, `build.py` | module made last, only when on, under `fork_rng`; AdamW group, 1e-3 |
| `train.py` | `lists.update(...)` beside `more.update(...)`, own backward: peak stays near 56 GiB [w] |
| `evaluate.py` | search over 256 + 256 codes; a list counts only if it repeats every demonstration, also each one left out; **second attempt only** |

**Switches:** `MDLARC_NEO_LISTS=<questions an epoch>` (0 = off, here 4000), `_LISTS_START`, `_LISTS_PASTE=1|0`, `_LISTS_HALF=0|1` (the arm that won the gate), `_LISTS_WEIGHT=0.6`.

**Tests first:** (a) off: two short epochs give MANY's weights bit for bit; (b) on with weight 0: the same (tries and noise need their own random generator); (c) `arc/check.py`: cells, marks, answers, twins in one order; (d) stop and go on = same questions; (e) the search accepts a right list for `b2862040` and refuses a wrong code; (f) no test answer of an evaluation task is read; (g) memory and time of 50 updates.

**Launcher:** `mdlarc_neo_lists_run.sh <name> <card>`, after `mdlarc_neo_many_run.sh`; run `neo_on_arc_base_spliced_off_bank_all6_many_lists_from200_s42`. MANY's `tiny.epoch200.pt` exists since 11:22 KST. **Time [w]:** 1.45 × MANY's update, 96 s an epoch alone on a card, 130 epochs = **3.5 h**, evaluation +10 min.

## 5. Gate, limits, controls

**Gate, before any building:** `arc/go_gate.sh <minutes a turn> 3000`, repeated until both arms say 3000 of 3000. From epoch 200 of MANY, 5 times my trial's updates; the arms differ only in what *which* is read from. About 1 h 50 min beside a training [w], which it slows (mine: 105 → 299 s an epoch). Allowed up to 10.4 GiB for both; under a 9 GiB rule run one after the other (`ARMS=whole`, then `ARMS=half`).
Exam: 402 held tasks whose choice the library names. There a fitting library choice is right in 86.5%, "the colours marked in the shown pairs" in 49.3%, always the largest in 30.8% [c].

| all four in one arm | now | **go** | **stop** (both arms) |
|---|---|---|---|
| marks exactly right | 15.0 (100 tasks) | ≥ 50 | < 31 |
| with another task's first code | 9.7 | ≥ 20 lower | |
| same first code: same choice, other deed / nothing in common | 1.5 / 1.0 | ≥ 10 and ≥ 3 times | < 1.5 times |
| second code over right marks: same deed / other deed | 82.7 / 0.0 | ≥ 70 / ≤ 10 | |

At 1,500 updates: stop if right marks are under 15 in both arms. Between go and stop: no ARC run.

**ARC run** (one code moved: 260 *which*, 260 *do*, all counted):

| when | go on / pass | stop / fail |
|---|---|---|
| epoch 220, 32 min | nothing marked ≤ a third of over the rule's marks; twin left alone ≥ 80 | either missed, or today's loss > 5% above MANY's |
| **epoch 250, 80 min** | marks right ≥ 40, first code ≥ 2 times | marks right < 31, or < 1.5 times |
| end, sharing | *which* **and** *do* ≥ 10, ≥ 5 above the wrong part (clear: 25, 15) | either ≤ 5 |
| end, score | MANY's own + 3.5 or more = up | MANY's own − 3.5 or less = down |

**Controls, one difference each:** MANY seed 42 (lists off). After a pass `_LISTS_PASTE=0`; both codes at once with no state between (this one shows that the *closed state* does it); seed 43.

**After a pass may be said:** in one run, a choice code and a deed code learned in some tasks work in others on ARC-size pictures. **Not:** that NEO finds primitives by itself (told: first choose, then do; marks lie on things; a choice is what changes; the 22 practised kinds); that sharing raises the score; anything on other sizes or longer lists. BARC is outside data, the squares are hand-made.

| outcome | then |
|---|---|
| gate: go | build, run when card 2 is free (MANY's training ends about 13:50 KST [w]) |
| gate: stop or between | no ARC run. Small world, arm H (`small/H_args.txt`, not trained), 24 min of card [w]: as it is, and with 70% of the rules given a private choice. Only the second fails: the pool is the cause, use more tasks with common choices. Both fail: the recipe is. Then give step 1 design 3's form, *which* as six codes from the first half: on finished ARC runs it moved to other tasks in 71 / 61% against 31 / 29% (35 / 31 squares) [r] |
| run: shared, score level or up | the controls, then two rounds for longer programs |
| run: shared, score down | first aim met; read the score again with lists off at test |
| run: only *do* shared | say exactly that; *which* goes back to the small world; no second seed |
| run: nothing shared | end this line |

## 6. Would I spend the hours?

**3.5 h on the ARC run now: no.** The half that decides sharing is below a constant guess, and none of four explanations led to a cure. **1 h 50 min on the gate: yes.** *Do* passed at ARC size, common choices exist in the pool, and the gate separates "too short" from "does not work". Guesses [g]: gate go 25%; both codes then shared 35%, so about 9% from today; score up 3%, down 10%.

## 7. Failed or not checked

- This exact mixture was not run in the small world: 6–8 h on the processor, and my card time (28.8 of 30 minutes) was gone. **No small-world evidence covers it.**
- The trial left out today's loss, and the six-code path fell from 19.0 to 0.0%. Living together is untested. One seed each; 0.5% is 2 tasks.
- *Do* is shared only over marks we drew, and not for rays (0% with any code, also its own).
- The rule finds the truly chosen cells in 68% (paint), 96% (erase) and 24–27% (rays) of hand-made pairs [c]. For rays step 1 is taught wrong marks.
- The *half* arm had only 177 updates and no control of equal length. The loss weight and the left-out check are untested.
- `gate.py` ran on the processor only (4 updates, with stop and go on). Nothing is written in MANY's tree.
- My runs slowed the training on card 3. One helper script failed at its first start and was repaired.

In this folder: `arc/` trial, gate, exams, logs; `paper/` counts; `small/` arm H; `MARKS.md` limits with times.
