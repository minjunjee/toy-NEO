# Why every place chose "none", and whether the running network comes back

Work from 16:46 to 18:05 KST on 25 December 2026 (planned: 45 minutes; overrun). One seed (42). Everything is measured on training sequences; no evaluation answer was used.
Marks: **[m]** measured by me, **[r]** read in a log or in code, **[c]** counted, **[g]** a guess.

## Answer first

1. **Does the running network come back by itself? No.** (For the training as it was set, seen up to its end in epoch 43. What a very long training without a price would do is open.) At epoch 40 it is deeper in "none" than at epoch 30, and at epoch 30 deeper than at epoch 20. 120 further updates from epoch 30 *without* a price did not free a single place.
2. **Cause shown.** Three things in a row. Removing the first one is what made the place work from epoch 50 on; from epoch 1 removing it was not enough, so early in the training something more is missing (section 4):
   - *A place cannot tell one demonstration pair from another.* All pairs' end states share one large common part (0.98 of their length). The codes subtract that common part before they choose (the running mean of each step). The colour place does not. So every place asks almost the same thing for every pair and names one fixed colour for nearly all pairs, right about one time in ten, which is chance.
   - *A colour that says nothing brings no steady gain, so the small price decides.* Its gradient is tiny but always points the same way; the optimizer divides by the size of the gradient, so it becomes steady full-sized steps. This is your first guess, confirmed.
   - *Then the way back closes.* The place ends exactly in line with "none" and exactly opposite to all ten colours; there the slope is zero.
3. **Your second guess in its first form is refuted.** The part that writes the answer can read a named colour at epoch 20 although it saw colours only in the first four epochs.
4. **Repairs.** None of (a) to (d) removes the root. My measurements favour **(a), starting from the finished run (epoch 50 or 100), together with one further small change: subtract the running mean of the end states before a place asks for its colour.** In my trial that made place 6 name the colour the rule paints in 72 to 81% of the pairs during updates 91 to 150 (chance 10%), with the price still on. Without that change (a) went back to "none", with the price within 40 updates, and without it at five of six places within 60. The change without (a), from epoch 1, failed too.

**One example.** Task 00d62c1b: "fill the holes with yellow". The question's yellow may be called 3 in this pair's recolouring, so the place has to read "3" from the pair. By hand, naming yellow at place 6 lowers the loss on the yellow cells in every one of 93 such tasks at epoch 20. But the place asked the same thing for this pair as for a pair that paints red, so it could only name one and the same colour for both.

## 1. What the answer asks for, against the price

433 sequences of 159 training tasks whose hand-written rule names a colour [c]. "Right" is that colour in the question's naming. Check of "right": where the rule names one colour and one colour is new in every output, they are the same in 208 of 208 sequences [m].

**Does the answer's loss push towards the right colour?** Tasks (of 159) in which a little weight on the right colour lowers the loss more than the same weight on the other colours, places 1 to 6 [m]:

| network | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| running, epoch 20 | 74 | 78 | 102 | 136 | 142 | 138 |
| running, epoch 30 | 74 | 74 | 95 | 120 | 139 | 133 |
| rearc_s42, epoch 50 | 72 | 80 | 101 | 127 | 138 | 141 |
| rearc_s42, epoch 100 | 82 | 77 | 89 | 114 | 142 | 147 |

Two-sided sign test: places 1 and 2 are chance (p 0.27 to 0.9), place 3 is weak (p 4e-4 to 0.1), places 4 to 6 are far beyond chance (p between 4e-8 and 1e-30). So yes, at places 4 to 6.

**How strong is it against the price?** Median over pairs of what that weight saves, counted in prices of the same weight [m]:

| network | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| epoch 20 | -0.1 | 0.5 | 3.0 | 8.4 | 17.7 | 44 |
| epoch 30 | -0.3 | -0.1 | 1.4 | 6.5 | 19.3 | 54 |
| rearc_s42, 50 | -1.0 | -0.6 | 3.5 | 15.8 | 55 | 197 |
| rearc_s42, 100 | -1.2 | -1.3 | 0.7 | 7.3 | 32 | 121 |

At places 5 and 6 the answer would pay the price many times over, *if the place could name the right colour for the right pair*. It cannot, as the next table shows.

**Can a place tell the pairs apart?** 303 pairs [m]. First column: length of the mean end state against the length of an end state (1 = all alike). Second: cosine of what a pair asks for to the mean of its place (1 = every pair asks the same). Third: the same after the mean end state is taken off.

| network | common part | asks alike | after taking it off |
|---|---|---|---|
| my repeat without price, epoch 1 | 0.853 | 0.89 to 0.92 | 0.06 to 0.09 |
| my repeat without price, epochs 2 to 4 | 0.983 to 0.994 | 0.995 to 0.999 | 0.04 to 0.41 |
| running, epochs 20, 30 and 40 | 0.975 to 0.977 | 1.000 | 0.02 to 0.07 |
| rearc_s42 epoch 50, new place (20 draws) | 0.965 | 0.960 to 0.966 | 0.02 |
| rearc_s42 epoch 100, new place (20 draws) | 0.978 | 0.976 to 0.980 | 0.02 |

In my repeat without a price, from epoch 2 on every place names one fixed colour for 82 to 100% of all pairs (epoch 4: colours 7, 5, 9, 6, 0, 4) and hits the right one in 4 to 16% of the pairs. The "agreement of 0.86 to 0.98" in the run's own log at epoch 3 was therefore a constant, not understanding.

## 2. By hand: can the network read a named colour?

Rules that name one colour. How much the next-token loss **falls** against "none" everywhere; in brackets the tasks where it falls [m]. Epoch 30 was run on fewer pieces.

Whole answer:

| what is named | epoch 20 (100 tasks) | epoch 30 (45) | rearc_s42, 50 (81) | rearc_s42, 100 (81) |
|---|---|---|---|---|
| right at 1, 2 or 3 | -0.001 to +0.003 | -0.003 to +0.001 | -0.005 to 0.000 | -0.009 to 0.000 |
| right at 4 | +0.005 (81) | +0.005 (33) | +0.006 (58) | +0.006 (52) |
| right at 5 | +0.007 (83) | +0.009 (38) | +0.020 (70) | +0.017 (68) |
| right at 6 | 0.000 (52) | -0.002 (15) | +0.031 (62) | +0.038 (67) |
| right at all six | -0.035 (24) | -0.086 (3) | -0.045 (34) | -0.028 (44) |
| wrong at 6 | -0.013 (10) | -0.021 (4) | -0.029 (3) | -0.013 (16) |
| wrong at all six | -0.074 (1) | -0.118 (2) | -0.115 (2) | -0.074 (14) |

Only the cells of the named colour (loss with "none": 0.87 at epoch 20, 0.73 at 50, 0.72 at 100):

| what is named | epoch 20 (93 tasks) | epoch 30 (42) | 50 (75) | 100 (75) |
|---|---|---|---|---|
| right at 5 | +0.120 (83) | +0.113 (36) | +0.222 (64) | +0.175 (62) |
| right at 6 | **+0.346 (93)** | +0.372 (42) | +0.504 (75) | +0.473 (72) |
| right at all six | +0.406 (90) | +0.375 (38) | +0.365 (62) | +0.188 (52) |
| wrong at 6 | -0.082 (9) | -0.099 (3) | -0.173 (3) | -0.079 (15) |

- The executor reads a named colour well at epoch 20. The gain on the painted cells is large; over the whole answer it is about zero, so the other cells lose as much as these gain: the named colour spills onto cells that should keep theirs. Naming it six times is worse for the whole answer. One place is enough.
- A **new, untrained** colour place at epochs 50 and 100 is already readable. The reason [r, neo_program.py]: a named colour is put in as the colour's own input vector, which the network knows.
- At epochs 50 and 100 the codes themselves still carry the colour. Reading the demonstrations in the question's own naming instead of another one lowers the loss by 0.041 and 0.043 (74 of 80 and 75 of 81 tasks), about what the right colour at place 6 gives back (0.031 and 0.038). At epoch 20 of the running network this difference is 0.000: its codes carry no colour, as wanted, and nothing carries it instead.

## 3. The optimizer, and whether the price alone explains it

ask, key and none are in the group `adamw_no_decay` [r, train.py]: AdamW, step size 7.2e-4 (reached after 1.65 epochs), betas 0.9 and 0.95, eps 1e-10, no weight decay, the whole gradient clipped at 1. Not NorMuon, which has the network's matrices. Entries of ask and key start at about 0.05, so a full step changes them by about 1.4% an update: 120 updates an epoch are enough to turn them round.

**The first epochs again in my own copy.** Same seed, same sequences in the same updates, same optimizer, price 0. Match with the real run at epoch 1: loss 1.4870 against 1.4828, right colours 61.50 against 61.49%, share of "none" .05/.19/.00/.03/.04/.05 against .05/.18/.00/.03/.04/.05.

Share of "none" at places 1 to 6:

| epoch | price 0 (my repeat) [m] | price 0.001 (real run) [r] |
|---|---|---|
| 2 | 0 / 0 / 0 / 0 / .02 / 0 | 0 / 0 / 0 / .23 / .48 / .22 |
| 3 | 0 / 0 / 0 / .01 / .12 / 0 | .37 / 0 / .14 / 1 / 1 / 1 |
| 4 | 0 / 0 / 0 / .07 / .01 / 0 | 1 / .88 / 1 / 1 / 1 / 1 |

Price given back after epoch 2 of my repeat: place 5 all "none" at update 261, place 4 at about 290, place 6 at about 315, places 1 and 2 by 375; place 3 still names at 410, where I stopped [m]. **The price explains the change in epochs 2 to 5, shown in both directions.**

How: I split every step of the optimizer into the part from the price and the part from the answer (the two parts add up to the real step within 0.4%). The answer's gradient is 3 to 300 times larger, but changes its sign from update to update (mean over rms about 0.1 to 0.17, which is noise). The price's does not (0.95 to 0.99). Change of the log odds of "none" in one update at places 4 to 6: price +0.05 to +0.15, always up; answer up and down.

But the price is only the push. Without it the places do keep naming, and what they name is a constant colour.

**Why it does not come back** [m]:

| running network | epoch 20 | epoch 30 | epoch 40 |
|---|---|---|---|
| least alike two colour keys (1 = all ten the same) | 0.9916 | 0.9974 | 0.9989 |
| mean cosine between colour keys | 0.9979 | 0.9992 | 0.9997 |
| cosine of a colour's key with "none" | -0.995 to -1.000 | -0.998 to -1.000 | -0.9996 to -1.000 |
| one step, answer's part on the log odds of "none" | -0.0003 to -0.0017 | -0.0001 to -0.0020 | not measured |
| one step, price's part | +0.0021 to +0.0036 | +0.0010 to +0.0018 | not measured |

- Chance of "none" is 0.99954 everywhere; with this softmax it cannot be higher (0.99955). To name a colour again, log odds of 7.7 have to be undone; the answer moves them by at most 0.002 an update and the price outweighs that in 11 of 12 cases (six places at epochs 20 and 30).
- The gradient that reaches a place is 1e-8, a million times smaller than for a new place at epoch 50 (0.005 to 0.07). The entries are as small as the optimizer's eps.
- The ten colour keys have become one and the same direction. Even a place that left "none" could not say which colour.
- 120 updates from epoch 30 with price 0: "none" stays 1.00 at all six places. It does begin to loosen (colour keys least alike 0.911 instead of 0.997), hence "open" for a long training without price.
- The run's log says none = 1.00 six times in every epoch from 5 to 42 [r]. The run ended at 18:02:46 KST in its 43rd epoch, stopped on purpose to make room for the repair trials (note `READ_FIRST_GPU.txt` in this folder). I did not stop it. So "does not come back" is seen up to epoch 42.

## 4. The finished run at epochs 50 and 100 with a new colour place

The probes are in the tables above. Against epoch 20: the wish at place 6 is 3 to 4 times stronger (197 and 121 prices against 44); the gain by hand at place 6 is there over the whole answer too; a step of the optimizer changes the right colour against the others by 0.045 (epoch 50) and 0.039 (epoch 100) instead of 0.00003. So the finished run is the far better start, and epoch 50 is a little better than 100.

But a new place does **not** hold by itself. Short trainings from epoch 50 (one draw of the new place, real batches, the old optimizer memory) [m]:

| trial | length | result |
|---|---|---|
| place as it is, price 0.001 | 38 updates | all six at "none" after 36 to 38 updates |
| place as it is, price 0 | 60 updates | five of six at "none" (1/1/1/1/.59/1), pushed there by the answer itself (+0.04 to +0.21 an update in the first ten) |
| **mean end state taken off first**, price 0.001 | 150 updates | names, and names the right colour, see below |

With the mean taken off; pairs whose rule names one colour (chance 0.10 a place):

| updates | right at 4 | right at 5 | right at 6 | right at any place | "none", places 1 to 6 (all pairs) |
|---|---|---|---|---|---|
| 1 to 15 | .06 | .13 | .26 | .49 | .27 .34 .12 .17 .21 .15 |
| 31 to 45 | .06 | .19 | .54 | .63 | .72 .66 .38 .61 .59 .27 |
| 61 to 75 | .03 | .32 | .66 | .74 | .64 .69 .52 .72 .54 .46 |
| 91 to 105 | .02 | .45 | .72 | .76 | .74 .70 .63 .61 .56 .57 |
| 121 to 135 | .03 | .48 | .81 | .85 | .77 .74 .59 .72 .56 .52 |
| 136 to 150 | .06 | .40 | .74 | .80 | .83 .77 .69 .76 .61 .57 |

What pairs ask for now has a cosine of 0.36 to 0.54 to the mean of the place instead of nearly 1. Places 1 to 4 go towards "none", places 5 and 6 name: that is what the price was meant to do. "None" is still creeping up at the end (price +0.013 to +0.022 an update); 150 updates do not show where it stops.

From scratch with the mean taken off (from epoch 1 of my repeat, price 0.001): **the change does not help there.** Updates 121 to 300 [m]:

| updates | right at 4 | right at 5 | right at 6 | right at any place | "none", places 1 to 6 |
|---|---|---|---|---|---|
| 121 to 180 | .10 | .12 | .12 | .50 | .12 .01 .15 .02 .03 .19 |
| 181 to 240 | .05 | .03 | .03 | .33 | .08 .00 .20 .47 .76 .75 |
| 241 to 300 | .00 | .00 | .01 | .18 | .51 .10 .27 .97 .99 .96 |

The right colour never rises above chance, and the price wins as in the real run. So early in the training the network has no use yet for the right colour (loss still 0.5 to 1.0), or the end states do not carry it yet; I did not separate the two. This is why the change needs the finished run as its start (or, not tried, no price during the first epochs).

**Another part's trials** (folder `colour_repair/tree` and `runs`, read, not mine; all start at epoch 100, at "none") [r]: with price, without price, and drawing a colour with chance 0.1 are all at none .96 to 1.00 in the third epoch. "None" barred names 4.7 colours a program, but one fixed colour a place (agreement .86 to .91). A version that also takes off the mean end state (and the mean of the colours) names more each epoch at place 6: none .84, .72, .71, and at place 5 .98, .88, .82. That agrees with my trial, found independently.

## The repairs, by these measurements

| repair | verdict |
|---|---|
| (a) start from the finished run | needed: from epoch 1 the new change alone fails. Not enough alone: back at "none" in 40 updates |
| (b) bar "none" | alone gives a fixed colour a place (read in the other part's trial; I did not run it) |
| (c) no price at first | from scratch: keeps naming, at chance. With (a): "none" anyway |
| (d) draw the choice | alone: "none" in the other part's trial (read) |
| **new: take the running mean end state off before a place asks** | together with (a) the only one that made the named colour the right one; one buffer of 384 numbers, one subtraction, the same as the codes already do |

Recommended: (a) at epoch 50 plus the new change; keep the price at first as it is. If "none" goes on rising at places 5 and 6 over whole epochs, set the price to 0 for the first epochs (c). (b) and (d) are not needed by what I saw.

Tested form: `usual` = mean of the end states of all pairs of a batch, faded by 0.97 an update; `pick(states - usual, colours)`.
It must be stored with the checkpoint and used unchanged at test time.

## Failures, and what I did not check

- **Memory rule broken for about six minutes (17:18 to 17:24):** I stopped a trial by its main process and its three loader processes lived on with 5.3 GiB on GPU 3. In all I held about 20 GiB instead of 14. I then stopped them by their numbers. No other training was hit. At other times 14 to 15 GiB over GPUs 2 and 3.
- The 45 minutes were overrun by about 35.
- The first trial from epoch 50 split its steps wrongly (stale step size); stopped, repaired, run again. The repeat ended at update 38 on my own memory cap instead of 60.
- I stopped the price-0 repeat after epoch 4 (planned: 6) and the trial with the price given back at update 410 (planned: 480), as their answers were clear.
- I did not repeat the first 600 updates with price 0.001 from the start; the real run serves for that.
- No gain in the answer's loss is shown by the trial with the mean taken off. Its loss is lower than in the other two, but already in the first ten updates, and the trials leave out different long sequences, so they cannot be compared.
- Not measured: whether it raises the ARC score, whether it lasts over many epochs, whether it stays when the codes lose their colour, a second seed or second draw, a start at epoch 100 of my own, unseen tasks.
- "Right" exists only where a rule names one colour. For rules with several colours I only know that the right ones by hand are better than wrong ones (57 of 59 tasks at epoch 20).
- The probes run without dropout.
- Your small worlds, in which naming worked, were not run again. Guess: their pairs' end states differ more, so a place could depend on the pair.

## Files

All in `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/why`: `arm.py` (first epochs again), `again.py` (going on from a checkpoint; CENTRE=1 takes the mean off), `probe.py` (tables of 1, 2 and 4), `spread.py` (can pairs be told apart), `keys.py` (the closed way back), results in `out/`.
