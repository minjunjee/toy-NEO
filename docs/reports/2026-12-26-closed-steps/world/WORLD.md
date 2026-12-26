# The small world: what makes parts become shared codes

26 December 2026, 07:22 KST. Everything here was measured on a made-up world, never on ARC. **[m]** measured, **[c]** counted, **[r]** read, **[g]** guessed. All numbers are % of whole answers with every cell right, on
grids no run was trained on. The marks and limits were written before the first training (`MARKS.md`, 03:15 KST).

## Answer

**Closed steps alone share nothing.** Steps that read one code and hand on a finished grid, with or without a layer of marks, came out like NEO's present form: exchange "which
things" or "what is done" and the answer is right in 0 to 1% of the cases (arms A to D). In D the second code names the whole rule and the first step does nothing. Carrying out is not the obstacle: with codes given from outside, parts moved in 97% (one run, in the first, richer world) [m].

**Three additions made most parts shared, without telling the model steps, marked cells or which tasks share a part**: (1) during training the asked pair with its answer *guesses* what could have been marked, and the first
step must foretell that from the picture and its code; (2) codes of other tasks are tried place by place and taken over if they do the job, popular codes being cheaper; (3) programs put together from two tasks are carried out
and the reader must read them back. Best seed: "which things" moves in 84%, "what is done" in 74%, never-met combinations are built in 65 / 59% and found by search in 66%, and trained rules stay at 81.5 against 83.2 and 85.0 for arm A. 
Trying, prices and dreams without a state between the steps (A+) moved 6 and 13% only. That is one seed, and E itself falls in some seeds, so it is a hint that the state is needed, not a proof.

**It is not steady yet.** The same recipe passed the limits in 2 of 3 seeds, but one of these two was picked among about 25 trials; of the two fair seeds one passed. The other (73.2 on trained rules) fell back to nothing shared: its first place kept one common code for most tasks. A variant with a harder merging phase
shared in both of its seeds but lost 6 and 19 points on trained rules. So: possible, with a price in reliability, not solved.

## The one table

"Moved" = in the program of one task only the places where two programs of *other* tasks on *other* grids differ are exchanged; right / right with a wrong part (squares counted). Limits: which and do ≥ 50 and ≥ 40 above the
wrong part, trained rules not more than 5 under A (mean of its two seeds, 84.1; I chose the mean after seeing them. Against A s2 alone E s1 would miss by 0.4); never met ≥ 50. A–D and E are the same network (1.15 M numbers, 2 codes a program, 9,000 updates of 112 tasks).

| Arm, seed | Trained rules | Private rules | "Which" moved | "Do" moved | Colour | Direction | Never met: built (which, do) | Never met: read | Never met: searched | Passes "parts are shared" |
|---|---|---|---|---|---|---|---|---|---|---|
| A codes all at once, s1 | 83.2 | 96.0 | 0.3 / 1.0 (298) | 0.3 / 2.6 (308) | 14.6 | 1.7 | 0, 0 | 13.8 | 14.8 | no |
| A, s2 | 85.0 | 96.5 | 0 / 0.6 (318) | 0 / 2.8 (327) | 6.7 | 29.4 | 0, 0.3 | 13.3 | 14.1 | no |
| B one after another, hidden state, s1 | 83.9 | 97.5 | 1.0 / 0.7 (307) | 0.3 / 1.9 (310) | 29.5 | 32.8 | 0.3, 0.3 | 14.2 | – | no |
| C closed steps, grid only, s1 | 77.4 | 87.6 | 0 / 0.7 (289) | 0 / 3.1 (293) | 0 | 0 | 0, 0 | 13.3 | – | no |
| D closed steps, grid + marks, s1 | 78.6 | 96.8 | 0 / 1.1 (272) | 0 / 1.8 (276) | 0 | 0 | 0, 0 | 12.9 | 12.8 | no |
| A+ = A with trying, price, dreams; no states, s1 | 70.5 | 95.5 | 6.1 / 2.0 (148) | 13.4 / 2.0 (149) | 29.5 | 0 | 0.5, 0.5 | 13.8 | – | no |
| **E** = D + guessed states + trying + dreams, s1 (picked) | 79.6 | 95.3 | **64.4** / 11.6 (275) | **59.3** / 4.2 (285) | 95.1 | 6.2 | 39.6, 38.4 | 35.4 | 47.7 | yes |
| **E**, s2 | 73.2 | 95.0 | 0.9 / 0.9 (212) | 0.5 / 1.0 (209) | 30.0 | 2.6 | 3.2, 1.9 | 18.6 | 28.2 | **no** |
| **E**, s3 | 81.5 | 96.6 | **83.9** / 20.1 (348) | **74.3** / 3.9 (358) | 95.0 | 93.5 | **65.3, 59.3** | 42.4 | **65.8** | **yes**, never met too |
| Em = E with a merging phase, s1 | 65.0 | 88.4 | 79.8 / 30.3 (109) | 74.1 / 6.0 (116) | 100 | 100 | 52.3, 42.0 | 30.9 | 42.3 | partly: trained rules −19 |
| Em, s2 | 77.8 | 94.3 | 86.5 / 24.0 (192) | 64.0 / 4.5 (200) | 98.7 | 99.3 | 60.9, 52.6 | 36.1 | 47.7 | partly: trained rules −6 |

Seeds 2 and 3 of E are the fair test: seed 1 was picked among about 25 trials. B, C and D have one seed at this size; smaller copies (0.65 M numbers, 6,000 updates) gave which / do 1.3 / 0 for B, 0 / 0 for C, 0 / 0 for D and 7.7 / 0 for
A, and an earlier D of another length 0 / 0 [m]. "Moved" counts only squares whose four rules the arm knows; over all 700 squares E s3 has 61.7 (which) and 47.3 (do), A 1.6 and 1.3 [m].

## One worked example [m]

Square of four rules. The task shows "put colour 8 into the box of the things of colour 1". Two other tasks on other grids show "stretch the things of colour 1 upwards" and "stretch the topmost thing upwards". Their
difference is the part "colour 1" → "the topmost". Put into the first program it should give a rule the model reads nowhere here: "put colour 8 into the box of the topmost thing".

```
 asked grid          wanted               E s3, marks after     E s3, marks after     E s3, answer         A, answer
                                          its own code 198      the borrowed code 247                      (wrong)
 . . 4 . . . . .     . . 4 8 . . . .      . . . . . . . .       . . # . . . . .       . . 4 8 . . . .      . . 4 4 . . . .
 . . 4 4 . . . .     . . 4 4 . . . .      . . . . . . . .       . . # # . . . .       . . 4 4 . . . .      . . 4 4 . . . .
 . . . . . . 1 .     . . . . . . 1 .      . . . . . . # .       . . . . . . . .       . . . . . . 1 .      . . . . . . 1 .
 . . 4 . . . 1 1     . . 4 . . . 1 1      . . . . . . # #       . . . . . . . .       . . 4 . . . 1 1      . . 4 . . . 1 1
 . 4 4 4 . . . .     . 4 4 4 . . . .      . . . . . . . .       . . . . . . . .       . 4 4 4 . . . .      . 4 4 4 . . . .
 . . 4 . . 4 . .     . . 4 . . 4 . .      . . . . . . . .       . . . . . . . .       . . 4 . . 4 . .      . . 4 . . 4 . .
 . . 4 . . 4 4 .     . . 4 . . 4 4 .      . . . . . . . .       . . . . . . . .       . . 4 . . 4 4 .      . . 4 . . 4 4 .
 . . . . . . . .     . . . . . . . .      . . . . . . . .       . . . . . . . .       . . . . . . . .      . . . . . . . .
```

E s3 read [198, 345] for the task and [198, 292], [247, 292] for the two others: 198 = "those of colour 1", 247 = "the topmost", 345 = "colour 8 into the box", 292 = "stretch upwards". The exchange gives [247, 345]. Arm A read
[67, 335] and [42, 320], [148, 384]: the two other programs differ in both places, so the exchange carries over their whole rule and A stretches the topmost thing. This is the ARC model's failure in small.
A picked success: one of 12 squares, among the first 240 of the main kind, where both arms know all four rules, E is right and A is not (`python -B example.py Ea_s3 FA_s1 which 3`).

## Where it breaks [m]

- **Not in carrying out.** With codes given (first world, 1 seed) 92% of trained rules are right, which / do move in 97 / 97%. In E s3 the "do" code that was read gives the right answer in 97% once it gets the truly chosen cells (E s1 97, Em 95 and 97).
- (Counts with chosen cells leave out the "keep only" rules, see the surprise below.)
- **In the choice of codes for "which".** Words with a code of their own (marks exactly right on ≥ 90% of shown grids): 14 of 18 in E s3, 11 in E s1, 7 and 9 in Em. Without a code in all five E and Em runs: "touching the border", "not touching the
  border", "the most frequent shape". The whole loss against A sits in rules with such words: 32 against 52 in E s3 (55 / 69 in E s1, 41 / 76 and 55 / 71 in Em). In rules whose word has a code E is not worse than A: 93 against 91 (95 / 92, 94 / 92, 96 / 94). The words are sorted by E's own result, which favours E in this comparison.
- **Then in reading.** Never-met rules whose word has a code: read right 52% in E s3, but 80% if the word's best code is put in. The reader names a combination it never saw less well than the codes could express it. Search on the three shown
  pairs closes part of the gap (46 → 66 over all never-met rules). Arm A: 13 → 15 and 13 → 14, there is nothing to find.
- **Plain D**: after step 1 the picture is unchanged and no cell is marked, in 100% of the grids. All 78.6% come from the second code.

**The state.** Marks and truly chosen cells overlap 81% in E s3 (limit 90: missed), 70 in E s1, 69 and 52 in Em. Marks drawn new by our own code (true cells): E s3 81.5 → 90.5, so the answers get better, not worse; of the answers that were right 94.5% stay right.
Hidden information: as planned, two words that choose the same things on a grid had their states exchanged: 82% of the answers stay right in E s3 (E s1 76, Em 79 and 76). The rest are wrong marks, not hidden messages, as a split added after the first results shows: where the state left by *another* word marks exactly the right things, exchanging it changes 0.0% of 760 answers (E s1 0.0% of 605, Em 0.0% of 598 and 0.2% of 425; the fallen seed 5.1% of 234). So the marks are honest, if sometimes wrong.
One surprise: "keep only X" is written as "erase the others": in E s3 all 192 tasks of erase and keep have the same second code, and for keep the marks lie on the others (exactly so in 48%, on the chosen things in 2%).

## What E is told, and what not

Told: a program has two codes, so at most two steps; every place has its own half of the codebook (256 codes); between the steps there is a finished grid and one yes/no layer that can lie on coloured cells only; three shown pairs share one
rule, and pairs of one task belong together; how strongly to prefer popular codes, and when a code "does the job" (4 nats lost on two pairs). The asked pair's answer is used for the guess in training only, never in the test.
Not told: which rules exist, which cells are chosen, what a step is, which tasks share a part, which rules have no parts (the 73 private ones, e.g. turns and swaps, are kept at 95 to 97%).

| Part of E, taken away or changed (seed 1 unless said) | Trained | Which | Do |
|---|---|---|---|
| all three (= D) | 78.6 | 0 | 0 |
| guessed states only (E3, 5,000 updates) | 50.7 | 3.0 | 0 |
| without dreams, other pull on the guess, new codes to the end; 374 codes in use (E15) | 92.0 | 16.9 | 15.1 |
| all three (E) | 79.6 | 64.4 | 59.3 |
| trying, price, dreams, but no states (A+) | 70.5 | 6.1 | 13.4 |
| 8,000 more updates on Em, new codes, merged again (X, s1 / s2) | 76.3 / 83.3 | 5.7 / 35.2 | 2.4 / 35.6 |

More codes give more trained rules and less sharing in these runs; that trade is the main open point. With one seed each and a recipe that sometimes falls, the rows show what happened, not what each part is worth. All 56 runs with settings, the stopped ones included: `TRIALS.txt`.

## Cost

- Training: E 1,052 s, A 516 s for the same number of updates, two runs side by side on one card [m]. The extra time is the trying (6 other codes a place, every second update) and the second pass over guessed states; I did not time them apart.
- Use: each step is a pass of 4 × 2 layers over all cells. Time grows in proportion to the number of steps, and with the grid 2, 4, 7, 17 ms a step for 10×10, 15×15, 20×20, 30×30 (processor, 8 at once) [m]. Attention itself grows with the square of the
  number of cells, 81 times from 10×10 to 30×30 [c]. Six steps on 30×30 are about 50 times the executor work of one step on 10×10 [c from these times].
- Search over codes: at most 0.15 s a task with about 60 codes in use, at most 0.4 s with 390 (arm A) [m]; it grows with codes × places × rounds, not with codes to the power of places [c].

## What depends on this small world

Sharing in E needs the state to be nameable: here one layer of marks is truly enough for all 18 "which". Every shared rule has exactly two parts; every "which" has 3 to 9 partners; there are 200 tasks a rule; grids are at most 10×10; the answer is
written all cells at once. I changed the world once: in the first (274 trained pairs, about 15 partners a part) A learned too slowly and already moved 28 / 14 [m], so partners matter. The findings that do not
rest on such choices: closed steps leave the model free to do everything in one step, and marks were nearly always honest once they carried anything [g].

## For the ARC model [g]

1. Do not expect closed steps by themselves to share or to raise the score: here C and D were 6 to 7 points under A and shared nothing (one seed each at this size).
2. What should be carried over is the pressure on the middle state (the neighbour's reading, `../recipes/RECIPES.md`, says the same of published systems [r]): guess the middle state from the pair, try other tasks' codes *place by place* and take them only where they do the job, read back put-together programs.
3. To keep the score, leave every task the way out to a code of its own. Losses came only where a task was pushed onto a common code that does not do its job. Judging on two pairs is probably too little: two rules often agree on two grids.
4. Watch the share of the commonest code at each place. In the fallen seed one code held 1,427 of 2,088 tasks at place 1 (E s3: 909, of which 718 private rules, which need no first step). After a third of its training the exchange test already read 0 (E s3: 18), so such a run can be stopped early.
5. First test on ARC: a copy of the trained model with one added state layer, on tasks with known parts, same exchange test, score watched. Not before the fall of seed 2 is understood.

## Failures, departures, not checked

- E fails in 1 of 3 seeds. No recipe passed in every seed, so by my own limits **no arm is a success**; E is "possible".
- A second training stage on Em (X) was added in the middle, to win back trained rules; it won 6 to 11 points and destroyed the sharing.
- Recipe history: I first fixed Em for the final test, saw its loss on trained rules, and went back to the earlier trial's recipe (E) for seeds 2 and 3, noted before they ran. Em's third seed was stopped after 1,250 updates and not measured.
- Two seeds at full size only for A and Em, three for E; B, C, D one, with a smaller copy as second evidence; A+ one. The table of parts taken away is one seed each.
- E s1 has "direction" 6: for many stretches up and down its first code (136) stands for the stretching and not for the things chosen. The likeness limit (90) was missed in every seed.
- Not done: programs of three and more steps, a skip code, small values beside the marks, reading the next code after seeing the state, a cure for the fallen seed, anything on ARC. Tasks with two "which" words were not built.
- Time: from 03:10 to about 07:25 KST, about a quarter of an hour over the four hours. Card 1 (and 3 until it was closed): 248 min in all (limit 300). Nothing in the repository or in /data was changed.

## Run it

In this folder, `PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python`; the world is stored (`data/`), or `$PY -B world.py && $PY -B squares.py` builds it again.

    ./gpu.sh 1 "$(./arms.sh A 1 myA)"          # one command per arm: A B C D, A+ B+ C+ D+, E, Em; seed; name. Waits for the lock of card 1, 9 to 18 min
    ./gpu.sh 1 "$(./arms.sh E 4 myE)" "$(./arms.sh E 5 myE5)"      # two side by side
    ./gpu.sh 1 "full.py myE" "where.py myE cuda"        # all marks; where it breaks (arms with marks only)
    $PY -B codes.py myE;  $PY -B look.py myE 40,61;  $PY -B example.py myE myA which 0;  $PY -B versus.py myE myA      # processor

Files: `net.py` (arms, guess, trying), `train.py`, `measure.py` and `full.py` (marks), `world.py`, `squares.py`, `MARKS.md`, `TRIALS.txt`, weights and numbers in `out/`: A–D `FA_s1` … `FD_s1`, `FA_s2`; E `E16` (s1), `Ea_s2`, `Ea_s3`; Em `W_s1`, `W_s2`; X `X_s1`, `X_s2`; `FAplus_s1`.
