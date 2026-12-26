# Design 1: two closed steps on the picture's own tokens, begun from the running MANY training

Closed 2026-12-26 10:36 KST. **[m]** measured, **[c]** counted, **[r]** read in the other reports, **[w]** worked out, **[g]** guessed. Limits were written first (`MARKS.md`, 09:25 KST).

**In short: build it, after about one more card hour of small-world runs.** Step 1 reads one code and marks things on the asked picture. Step 2 reads two other codes and gives the new picture in one go. Both run on today's network. New is only where the middle state comes from: in training, the asked pair itself says which things changed, by one fixed rule for all tasks, and step 1 must foretell that from the picture and its code. In the small world this brought back both seeds in which the best recipe had fallen: a code put into another task's program now does its work in 85 to 95% of real choices, against 8 to 26% [m, r]. By my own mark, set before, the result is still "open" (section 3). On ARC I trained the steps for 4 minutes only: they begin to answer, but do not use the marks yet (section 6).

## 1. The mechanism

Today's path stays as it is: six codes handed over at once, the answer written token by token. Beside it stands a list of two steps for questions whose answer has the size of the asked picture. Width 384, the same 8 blocks (28 layer applications) for every step; B questions with N picture cells in all.

| | goes in | comes out |
|---|---|---|
| Read | each demonstration alone, as today; mean of the end states (B, 384) | (B, 3, 32) by three new read matrices; nearest of 256 codes for each place: **which**, **what**, **what with** |
| Step 1 | START, end-token rows holding *which* only, the asked picture, SEP | (N): one number a cell, above 0 = marked. The picture stays |
| Step 2 | the same tokens, one learned vector added on marked cells, end-token rows holding *what* + *what with*; never *which* | (N, 10): the new picture |
| Guess, training only | the asked pair **with** its answer, read alone like a demonstration | (N): what may have been marked |

No step sees a demonstration. The state is a finished picture and one bit a cell. Longer programs are more rounds of the same three places on the new picture; the first training has one round, so that a failure has one cause.

**Loss of a list question**, added to today's: the answer over the guessed marks + the answer over step 1's own marks + step 1 foretells the guess (weight 1, pull back 0.1) + **the guess says what changed** (weight 1, falling to 0.2 at 60%). "What changed" (`arc/rule.py`): the things (cells of one colour joined by a side) that hold a changed cell; if only ground changed, the touching things of the colour that came in, or else those touched most.

## 2. Two ARC training tasks worked through

`b2862040`: things with a hole become 8. `a5313dff`: the hole of things with a hole is filled with 1. Names of codes are what we hope for; marks are what the rule gives [c].

```
b2862040, pair 1, rows 3-6    after step 1             after step 2
9 1 1 1 9 9 9 1 9 9 9     . # # # . . . . . . .    9 8 8 8 9 9 9 1 9 9 9     which     = "has a hole"
9 1 9 1 9 9 9 1 9 9 9     . # . # . . . . . . .    9 8 9 8 9 9 9 1 9 9 9     what      = "paint what is marked"
9 1 9 1 9 9 1 1 1 1 9     . # . # . . . . . . .    9 8 9 8 9 9 1 1 1 1 9     what with = "8"
9 1 1 1 9 9 9 1 9 9 9     . # # # . . . . . . .    9 8 8 8 9 9 9 1 9 9 9
a5313dff, pair 1, rows 2-6
. 2 2 2 2 2 . .           . # # # # # . .          . 2 2 2 2 2 . .           which     = the same code
. 2 . . . 2 . .           . # . . . # . .          . 2 1 1 1 2 . .           what      = "fill what the marks enclose"
. 2 . 2 . 2 . .           . # . # . # . .          . 2 1 2 1 2 . .           what with = "1"
. 2 . . . 2 . .           . # . . . # . .          . 2 1 1 1 2 . .
. 2 2 2 2 2 . .           . # # # # # . .          . 2 2 2 2 2 . .
```
**Test of sharing:** `b2862040` gets the *what* and *what with* of `a5313dff`. Now its hole must become 1 and the cross on the right must stay.

## 3. Why a private name for each rule no longer pays

- Step 1 is judged on marks, and marks do not say what is done. For it "has a hole, paint" and "has a hole, fill" are one and the same.
- At every second update the codes of 6 other questions are tried at each place. The cheapest wins: its error, if under 4 nats, plus twice minus the log of its share. A code used once in 1,300 costs 14 nats, one used in 5% costs 6 [w]. A second name for the same marks is given up.
- Late in training, programs put together from different tasks must be read back (weight 0.1). Partners come from MANY's 100,149 tasks; with few partners parts did not come apart (128 rules 90%, 32 rules 66%) [r].
- Step 2 **can** still find the things by itself and ignore the marks; see section 8.

**Small test** [m]: recipe E of `../world` plus the pull to "what changed", nothing else; the two seeds in which E fell lowest; 6,000 updates against E's 9,000.

| | trained rules right | which / what, count of `../world` (wrong part) | checker's count: one place, real choices only |
|---|---|---|---|
| seed 2 without [r] → with | 73.2 → 63.0 | 0.9 / 0.5 → **48.0** / **55.0** (12.5 / 4.4) | 8 / 10 → **86 / 95** |
| seed 5 without [r] → with | 71.3 → 69.4 | 12.4 / 13.0 → **42.9** / **61.5** (10.6 / 5.1) | 22 / 26 → **85 / 91** |

After 6,000 updates E itself had 62.8 and 59.6 on trained rules [r], so sharing cost nothing by then. In seed 5 "those of colour 4" has one code in all nine of its rules, whether they paint, extend or copy; "the topmost" one code in all seven. **Missing:** "touching the border", "the most frequent shape" and "the solid rectangles" are right in 10 to 17% and sit on one common code that only means "not understood". My mark for good was 50 for both on the first count: missed by "which" in both seeds, so **open**.

## 4. What is told

Told: one choosing step, then one doing step; marks lie on things; **a choice is what changes** (the fixed rule); own codes a place; today's 22 practised kinds. Not told: any rule, any truly chosen cell, any name, which tasks share something. The rule is a hint, not the truth: in the small world it gives exactly the chosen things on 72% of pairs [c]. A strict reader may still say that it tells step 1 its job. I think it is the price of a dependable first step.

## 5. How the list is found, and what if none explains the task

**Training:** read once, then the tries of section 3. **Test:** read, then search place by place on the demonstrations: the first codes against the pair's own guess, then the two others over these marks. As the state can be seen, that is at most 256 + 2 × 256 passes a demonstration and not 256³. The list counts only if it repeats every demonstration exactly. **Otherwise** today's six codes answer: always when the size changes, and for all that two steps cannot say. The first attempt always stays with the six codes; the list may take the second. The score is reported with and without the list.

| tasks where the rule marks some things, not all [c] | on every pair | on some pairs | everything or nothing | other size |
|---|---|---|---|---|
| 400 training tasks | **125** | 30 | 107 | 138 |
| 400 evaluation tasks, demonstrations only | **168** | 23 | 79 | 130 |
| 30,000 tasks of MANY | **29%** | 25% | 31% | 16% |

## 6. The state between steps, and its cost

Written token by token, a state would take one pass a cell, 157 for the mean same-size training picture [c], and gradients would stop there. Here a step gives all cells in **one** pass. Whole-grid recipes of this size reach 64 to 68% [r], so one pass is no weakness by itself.

| rows through the layers, a question of MANY that keeps its size (640 drawn, up to 196 cells) [c] | rows | against today |
|---|---|---|
| today: demonstrations 533, picture and answer 215 | 748 | 1 |
| new, with gradients: asked pair read alone 212, three passes of a step of 109 each | 539 | +0.72 |
| new, forward only: 14 passes of tries at every second update | 763 | +0.34 by rows, **+0.49** from the times below [w] |

Measured on card 3 beside another training, 32 questions, no compiler, layers computed again to save memory [m]: today's update 540 ms; the list with the demonstrations read again 787 ms, with tries 1,318 ms; forward only, one step 33 ms. Without the second reading that is +0.74, and the tries add +0.49 [w]. So a list on every question would make an update 2.2 times as long; my limit is 1.6. **At most 30% of a batch carries a list**, drawn among questions with a real choice: with the put-together programs **about 1.4 times**, 68 → 95 s an epoch, 56 → about 68 GiB [w].

**Do the steps learn on ARC?** [m] 4 minutes (170 updates of 32 questions) from the finished run bank42, on the list alone, examined on 400 tasks not trained in it, whole grids right: in two steps 0 → **5.0%**, over the rule's marks 6.5%, **with nothing marked 5.0%**; step 1's marks 0.0%. So step 2 learns before there are marks and starts to do without them, which is failure 1 below. Hence one change: **step 2 is trained only from the moment the guess is right on half of the pairs** (not tested). And without its own loss today's path fell from 14.0% to 0.0% in these 170 updates: that loss must stay in every batch.

## 7. Files, start, marks

About 700 lines [g] in a copy of MANY's tree: `steps.py` 150 and `changed.py` 60 (both exist in `arc/` and run), `tinytransformer.py` 40, `train.py` 90, `common.py` + `more_tasks.py` 80, `evaluate.py` 120, marks 100, start file 60 after `argument_start.py`.

**Start:** MANY seed 42 at epoch 200 (there at about 11:20 KST [w]) with optimizer state, learning rate and data order; MANY itself goes on as the control. 130 epochs are 3.4 hours of a card, under 5 up to a factor of 2.0. If MANY is stopped: the finished `bank_all6_s42` at epoch 150, with fewer partners.

| when | pass | fail, then stop |
|---|---|---|
| **Before ARC** | small world, 9,000 updates: 4 of 5 seeds with which and what 50 or more, 40 above the wrong part | fewer |
| **20 epochs in, about 32 minutes** | (a) marks right on 50% of new pairs with a real choice; (b) answers over own marks 20 points above answers with nothing marked; (c) exchange at one place 10 or more, 5 above the wrong part; (d) today's loss within 2% of MANY's | (b) under 5, (c) under 3, or (d) worse by 5% |
| **End, sharing** | exchange at one place, real choices only: 10 or more, 5 above the wrong part; same things 10 or more | 5 or less, or not 5 above the wrong part |
| **End, score** (now 56.1 / 56.9) | 60.5 or more is up; between is level | 52.5 or less |

MANY's squares do not fit as they are: of 1,200 that exchange the deed, 591 hold a deed that changes the size and only 11 have a real choice on every pair [c]. New ones are part of the 700 lines; MANY is measured on them too.

## 8. Likeliest failures, my chances, what it can show

1. Step 2 ignores the marks and names the whole rule, as it began to do in my 4 minutes: seen in (b), in the first hour. 2. *Which* splits by deed ("to paint", "to fill"): seen in (c), same hour. 3. Hard choices pile up on one "not understood" code, as in the small world: seen in (a). 4. The list weakens today's path: seen in (d).

**Guesses:** small-world gate 65%; sharing on ARC once it is passed 25%, so about 16% from today; score up 4%, level 78%, down 18%.

**It can show** whether "which" and "what" become shared codes on ARC pictures with one new idea and a running control. **It cannot show** that sharing lifts the score, since the list only gets the second attempt; and nothing about cutting out, other sizes, longer lists, or choices that are not whole things.

## 9. Failed or not checked

- One start crashed on a number type; the first ARC trial ran out of its 9 GiB. Both were repaired and run again; 21 card minutes in all.
- The ARC trial met its mark for a sign of life (3%) and missed its mark for the marks being used (twice as often right over the rule's marks as with nothing marked). It says nothing on sharing.
- Two seeds, 6,000 updates, chosen because E fell there. The seed in which E did well was not repeated. Expect less with more seeds.
- Over all squares, also those of rules never learned, the small-world runs reach only 27 to 32%.
- Not shown: that step 1 can foretell marks on ARC at all. Not tested: the search, the second attempt, new parts at the learning rate of epoch 200, a list and today's loss in one batch.
- Rings joined only by corners fall into pieces under the rule (`00d62c1b`); a thing of several colours is several things.
- To learn when the card would be free I read three log lines and some file names of another design; nothing else of it.
