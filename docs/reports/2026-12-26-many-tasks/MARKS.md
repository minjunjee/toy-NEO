# Do different tasks share codes? The marks for MANY and FEW

Work from 01:00 KST, 26 December 2026; the last measurement ended at 01:43. Nothing of MANY or FEW was trained or seen when this was written.
**[m]** measured with a network by me, **[c]** counted by me without one, **[r]** read in somebody's file, **[g]** guess. Square brackets: 95% over questions, tasks or operations, never over training seeds.

Words used here. **Rule**: what a task does to a grid. **Part of a rule**: the colour it paints, which things it takes, where it paints, what it does with them. **bank42, bank43**: `neo_on_arc_base_spliced_off_bank_all6_s42` and `_s43`. **Real task**: a BARC task no run was trained on. **Hand-made task**: one operation of our own library on the grids of a real task.

## 1. What to know first

1. **The 4% of NEXT.md is counted rightly and says the wrong thing.** My own count gives 4.2 and 4.6% [m]. But two tasks with the same concept word need the same operation in only 6% of the cases [c]. Programs made of the tasks' own library calls would get 3.5 to 7.6%, programs that only say how large and how coloured the grids are 6.0% [c]. **The planned limit of 6% must not be used.**
2. **NEO does not give every task a private name.** Two different tasks with the same rule have about 60% as much in common as two demonstrations of one task. Two tasks on the same grids with different rules have 0% [m].
3. **What is missing is sharing of parts.** A part taken from another task's program works in 12 and 16 of 100 cases, nearly always the colour. "Which things" and "what is done with them" work in 0 to 1.5 [m]. The programs are mostly names of whole rules.
4. NEXT.md gives as the reason for more tasks: "A task that comes back 330 times with few pairs can get a name of its own." For rules the finished runs can read, that is not what they do: they name the rule, not the task. The question that stays is whether many different rules make the **parts** come apart. The marks below ask that.

> **Example, real tasks, bank42 [m].** `barc00440`: "draw lines of the same color emanating from the pixel in all four diagonal directions". `barc09665`: "expand this pixel into diagonal lines that extend to the corners of the grid". They have no concept word in common, so the 4% counts them as strangers (they do share two of the ARC tasks they were made from). Demonstrations 2, 3 and 4 of the first and all four of the second have the very same program: 441 25 476 229 358 306.
>
> **A part that can be exchanged.** `barc06911` draws a grey cross round every green cell: 239 325 188 42 302 307. `barc09387` paints green shapes red, 140 369 434 63 82 448; shown in blue it is **239 381** 434 63 **179 288**. Four places differ. The first program with these four codes, 239 381 188 42 179 288, draws blue crosses. Right in both seeds, as only 15 of the exchanges on real tasks are.
>
> **A part that cannot.** "Erase the smallest thing" is 272 56 383 331 149 46, "paint the smallest thing maroon" 455 381 290 65 259 166. No code says "the smallest". The second program was also written for "paint the smallest thing blue", where it is right in 4 of 21 tasks (maroon 16 of 17).
>
> *Words mislead here too.* `barc04240` says "the largest object should change its color to green". In its grids the whole black background turns green, in all 8 pairs I looked at. What the examples do was therefore taken from their grids.

## 2. The marks

One command for all of them: 2.2 to 2.5 minutes on the card in the runs measured without `places`, 4.3 to 4.4 with it, 5 GiB. A run that reads more may need 3 [g]. It takes GPU 1 or 2 only.

```
cd /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_tasks/measure
./marks.sh <run> <1 or 2>                              # writes out/marks-<run>.json
CKPT=tiny.epoch150.pt ./marks.sh <run> <1 or 2>        # the look in the middle, out/marks-<run>-epoch150.json
PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python
$PY -B compare.py <FEW run> <MANY run>                 # seconds, CPU: the distance, on the squares both runs count
```

**Mark 1, PART EXCHANGE (the main one, by doing).** Take four rules: two values of one part, two of the rest, for example {paint the smallest, paint every thing} x {red, blue}. The host is shown (smallest, red). A donor on other grids is shown (every thing, red) and (every thing, blue). Where the donor's two programs differ, the host gets the donor's second code. The answer must then be (smallest, blue), known from our own code. Counted only if the run answers all four tasks when they are shown, and if neither the host's nor the donor's whole program already gives the wanted answer. The mark is the mean over four parts: colour; which things and where; which things; what is done (paint, erase, keep, cut out). 2,400 squares, 27 ways to choose cells, 10 selections, no operation that the 22 practised or 5 held-out kinds hold.

**Mark 2, PART SHARE (by likeness, same squares).** Codes in common at the same place. Take away what tasks with nothing in common have. Then: (one part the same + the other part the same) / (two demonstrations of one task). It needs no right answers, so it can be read on any run.

**Mark 3, RULE SHARE ON REAL TASKS (a check, no pass mark).** 549 of the 2,721 real tasks are explained by one operation of our library on up to 8 pairs [c]. Two of them with the same operation, near copies left out, every operation the same weight, 284 tasks of kinds never practised.

### What they give for programs whose sharing is known [c]

| programs | rule share, hand-made | 1 exchange | 2 part share | 3 rule share, real | old share |
|---|---|---|---|---|---|
| private name for each task | 0 | 0 | 0 | 0 | 0 |
| only the look of the grids | 0 | no square counts (a) | 0 | **30** | 6.0 |
| a name for each whole rule | 100 | 0 (b) | 0 | 39 | not made |
| a code for every part | 100 | 100 | 100 | 65 | not made |
| its concept words | - | - | - | 5 | 37.3 |
| its library calls | - | - | - | 6 | 7.6 |

(a) The host's own program already gives the wanted answer, and such squares are left out. (b) 1.0 before such squares are left out.

Mark 3 has a narrow range and is partly fooled by the look, so it only guards against a hand-made result that real tasks contradict. In practice mark 1 can hardly reach 100: the whole program of the wanted rule, read on another task's grids, is right in 72 to 83% [m].

### Values of the finished runs [m]

| run | 1 PART EXCHANGE | colour / which and where / which / what is done | squares counted | 2 PART SHARE | rule share, hand-made | same grids, other rule | 3 real tasks |
|---|---|---|---|---|---|---|---|
| **bank42** | **12.1** [10.6, 13.7] | 42 / 6 / 0 / 1 | 850 | **31.7** [30.6, 32.9] | 61.9 | 0.0 | 45 [38, 55] |
| **bank43** | **15.8** [13.8, 17.7] | 47 / 14 / 2 / 1 | 852 | **32.1** [30.9, 33.3] | 62.2 | 0.1 | 39 [31, 47] |
| bank42, epoch 150 | 6.0 [4.2, 7.7] | 17 / 6 / 1 / 0 | 558 | 29.3 | 59.3 | 0.0 | 46 |
| bank43, epoch 150 | 9.8 [8.0, 11.6] | 30 / 8 / 0 / 1 | 607 | 28.0 [26.8, 29.0] | 63.3 | 0.0 | 42 |
| no practice, seed 42 (`base_all6_s42`) | 11.6 [4.7, 19.6] | few squares | 57 | 32.6 | 59.2 | 0.7 | 40 |
| no practice, seed 43 | 13.6 [5.5, 22.1] | few squares | 97 | 29.0 | 57.1 | 0.9 | 40 |
| replaced sequences only (`base_spliced_off_all6_s42`) | 5.2 [2.8, 8.0] | few squares | 85 | 27.0 | 52.6 | 0.8 | 50 |

- **Seeds.** Mark 1: 3.7 apart, on the squares both count +3.5 [0.9, 6.0]. Mark 2: 0.4 apart with practice, 3.6 without. At epoch 150 they are 3.8 and 1.3 apart. Two pairs of seeds only.
- **Controls of mark 1** (bank42, bank43): nothing exchanged 0, 0 and the donor's whole program 0, 0, both by the rule of counting; another value of the part put in 2.4, 3.4; the wanted answer's own program handed over 99 to 100 for every part.
- **Colour on real tasks** (host and donor both real, no seed task in common): 21.1 [15.7, 26.5] and 29.8 [23.5, 35.7]; another colour's codes 0.0 and 0.8. More than half of the hosts are of practised kinds (121 of 223, 126 of 242), and some 30 only repaint the background. Without both it is 21 of 72 and 22 of 87 right (29 and 25%), so the number is not made by practice. But hosts that one never practised operation explains give 1 of 15 in both seeds. A weak check (`real_colour_split.py`).
- **Beside it, no marks.** Vectors added and taken away in place of codes: 41.5 and 44.2. With the best fixed places, chosen on the other half: colour 63 and 54 (places 1 and 6 in three of four halves), which and where 59 and 55 (places 2 to 5). So colour already has places of its own to a good part, and codes at other places spoil the exchange. Which things alone 6 and 19, what is done 13 and 15.

### Limits, fixed now

| | fails | pass needs all of these |
|---|---|---|
| 1 PART EXCHANGE | MANY 20 or less, **or** less than 5 above FEW on common squares | MANY 30 or more; 10 or more above FEW on common squares, interval above 0; "which" and "what is done" together 10 or more on average (now 0.3 and 1.4) |
| 2 PART SHARE | MANY 37 or less, **or** less than 4 above FEW | MANY 45 or more, and 7 or more above FEW |

- The experiment **passes** if both pass and **fails** if mark 1 fails. All else is undecided and needs the second seed of both runs.
- Where the limits come from: the lines for failing lie just over what seeds and recipes did here (5 to 16 and 27 to 33). 30 is a quarter of the way from today's 14 to the 77 that whole programs reach. 45 is a fifth of the way from 32 to 100. How large a success has to be is my choice, not a measurement.
- Only "colour" and "which and where" rise: say "the places became cleaner", not "steps are shared".
- MANY and FEW rise alike: the BARC tasks did it, not their number.
- Rule share rises and part share does not: more rules are learned as more names.
- Mark 3 under 35, or colour on real tasks under 20, while mark 1 passes: do not claim it for real tasks.
- **Look at epoch 150**: bank42 had 6.0 and 29.3 there, bank43 9.8 and 28.0. Do not stop a run on mark 1 at that point: it rose by 6 afterwards in both.
- My expectation [g]: MANY 15 to 22 and 33 to 38; a pass 15 to 20% likely.

## 3. The old number, taken apart [m, from saved codes and from my own reading of two runs]

My reading of bank42 and bank43 gave the same codes at 99.5% of the places and the same answers in every task.

| bank42, bank43 | share |
|---|---|
| as defined | 4.2, 4.6 |
| same place only | 4.2, 4.6 |
| rare codes weigh more / only codes in under 2% of tasks | 4.1, 4.5 / 3.4, 4.1 |
| only tasks answered right / wrong | 6.1, 7.4 / 4.6, 5.0 |
| without near copies | 3.8, 4.2 |
| only pairs of tasks whose grids look alike | 5.8, 5.9 |

It does not hang on places or frequent codes, little on copies, somewhat on easy tasks and looks. Over all 14 saved readings it is 2.2 to 4.6. K-means books in place of the learned one give 1.6 to 2.9. The largest value a reference reached is 37 to 39: the concept words themselves as codes, read exactly and with NEO's noise.

What decides is the label. Among the 549 explained tasks, codes in common of 6 at the first demonstration:

| | bank42 | bank43 |
|---|---|---|
| same operation, no word in common | 1.97 | 1.71 |
| same word, another operation | 0.22 | 0.26 |
| neither | 0.09 | 0.09 |

**This does not reach longer rules.** For the 2,172 tasks no single operation explains, the runs answer 5.8 and 6.2%. Even tasks with nearly the same program text have 0.80 and 0.84 codes in common there, against 2.4 within one task (44 pairs). For these the old sentence may still be right.

## 4. Marks that exist already

`L=/home/minjun_dev/toy-NEO/scripts/arc/lists`; always add `--out <own folder>`, or the results go into the repository.

| mark | command | bank42 | bank43 | minutes | if tasks become many |
|---|---|---|---|---|---|
| 22 practised kinds, one fixed program | `$L/run.sh <run> <GPU> measure_operations.py 40` | 82.5 | 84.3 | 2 to 8 [r] | cannot show sharing: practised in all runs. A guard: under 75 the practice was damaged |
| exchanges of colours / turns 2, 4, 5 / the other turns | the same | 100 / 99.2 / 48.3 | 100 / 99.4 / 20.8 | the same | the first two are full; the last moves with the seed |
| new combinations of practised parts, fixed / read fresh | the same | 2.8 / 3.3 | 0.8 / 2.0 | the same | **could move**, but also rises when BARC simply holds the combination |
| five held-out kinds | the same | 18.0 | 17.0 | the same | could move, for the same poor reason |
| never-trained tasks right, all 2,721 | `marks.sh` | 15.1 | 15.1 | in the 3 | **will move** if the tasks are learned at all. Most held tasks have their rule in MANY [r, `data/DATA.md`], so this shows more rules met, not sharing |
| of these, 2,172 no single operation explains | `by_place.py <run>` after `marks.sh` | 5.8 | 6.2 | seconds | the better guard of the two |
| training tasks written as lists: accepted / of these also right on new grids / two steps or more, strict | `$L/run.sh <run> <GPU> library_bank.py`, then `write_lists.py all 400` (as its head says, not tried) | 43 / 35 / 9 | 46 / 38 / 9 | 65 to 70, worked out from 9.8 and 10.3 s a task [r] | hardly: needs practised operations and ARC training tasks |
| a rule and one more step shown as one pair, read straight | `$L/run.sh <run> <GPU> one_new_step.py` | 6.8 | 3.2 | not measured; its head says 8 to 31 s a question for some 200 | could move |
| exam on practised kinds, 6,231 questions; here the short form: 22 kinds / three in a row, told / three, found | `$L/exam.sh <run> <GPU>` (with `OUT=<own folder>` before it) | 86.8 / 82.0 / 58.3 | 87.9 / 80.0 / 53.3 | 90 to 120 [r] | cannot |

All values in this table but the two rows of never-trained tasks are read from files. Bank42's operations come from `scratchpad/no_codebook/again/operations-neo_on_arc_base_spliced_off_bank_all6_s42.json`. The file of the same name in the repository (`docs/reports/2026-12-25-practice-best-setting/own/`) holds another measurement.

## 5. What the training must leave out

All marks stand on the 2,721 tasks of `cause/lists.pkl` (list `held_old.txt` of the pool). In the pool as packed at 01:28, 428 of the 100,149 tasks of MANY and 2 of the 1,000 of FEW (`h052733`, `h079128`) come from rows that hold a pair the marks show or ask, exactly equal [c]. The cause: BARC's generators ran with the same random seeds, so different rows often have the same grids. The 428 are in `keep_out_of_many.json`; best drop them. If not, the effect is small [g]. There were 8,282 raw rows of that sort; the pool as packed had already lost the others. I did not check how many of the 428 share only a trivial pair.

## 6. Failures, departures, not checked

- **The squares were drawn twice, the second time after an exchange had been seen.** The first drawing gave 15.5 and 25.9. Its control showed a fault: for "what is done" the donor's whole program gave the wanted answer in 38 and 31%. In 9 of 21 and 10 of 29 of these squares a shown pair of the donor did not tell the two rules apart; there it was right in 67 and 60%, elsewhere in 17 and 16%. So this explains most of it, not all. The second drawing demands that every shown pair does, and leaves out squares a whole program already answers. Together the changes lowered the number; I did not measure them one by one. Two more things changed: a kind is let in when it was read rightly in a third of the cases, not in 40% as `PLAN.md` says, and there are 2,000 task families, not 400. The way of exchanging was not touched. The first files are in `v1/`.
- With the best fixed places the finished runs look much better (section 2). I kept the way fixed in `PLAN.md` at 01:11 as the mark and report the other beside it.
- Operations were chosen from kinds that bank42 and bank43 can read (a third or more right). This favours no kind of exchange, but runs without practice count only 57 to 97 squares, so mark 1 says little about them.
- Mark 1 counts what a run can read. If MANY reads more, harder squares enter. Therefore compare on common squares.
- An answer is right if every token is the likeliest given the true ones before it. I did not write the answers out token by token.
- No exchange of a part other than colour was tried on real tasks, because the wanted answer would not be known. Longer rules are outside all three marks.
- The marks were measured on five finished runs that read all six codes at once, and on two of them at epoch 150. `marks.sh` as a whole was run once, on bank43 at epoch 150; the other six by its two parts. Not tried on runs with one code an iteration, another size of codebook, or a colour beside every code.
- The limits for success are a choice.
- My first real example of an exchange was wrong: I had believed the words of `barc04240`. Found and replaced in the last check. I did not check the words of other tasks against their grids.
- `flaw.py`, which shows the fault of the first drawing, gave false numbers when run again, because it took the new families. Mended; the numbers above come from the right ones.
- Two GPU jobs failed through a fault of mine (4.5 minutes). In all 35 minutes on GPU 1 and 2, at most 5 GiB, always under the locks. I stopped one waiting job, my own, by its pid.
- No answer of an evaluation task was used. The list file I loaded also holds such questions; they were filtered out by their label and not looked at. Nothing was written to /data or the repository.

Files here: `PLAN.md`, `squares.json`, `families.*` (hand-made tasks), `marks.py`, `compare.py`, `likeness_known.py`, `real_known.py`, `references.py` (known answers), `recount.py`, `words_against_steps.py`, `near_rules.py`, `easy_hard.py`, `by_place.py`, `real_colour_split.py`, `example4.py`, `code_means.py`, `quotes.py` (the examples), `flaw.py`, `in_pool.py`; results in `out/`.
