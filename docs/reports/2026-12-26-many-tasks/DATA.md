# BARC tasks for the trainings MANY and FEW

Work from 01:00 to 01:33 KST, 26 December 2026. No GPU was used, no downloaded program was run or imported (`ast.parse` only), nothing in the repository was changed.
Marks: [measured] a program compared or computed it, [counted] a plain count over all rows, [read] I judged a random sample by eye, [guessed].

## What you need

- Data: `/data/minjun_dev/toy-NEO/arc/barc/packed/` (702 MB). Loading code and file table: `README.md` there. 172,829 tasks, 1,691,457 pairs, 5 to 10 pairs a task.
- Train on `many.txt` (100,149 tasks) or `few.txt` (1,000 of these). Every other list stays out of training.
- **The build folder still holds an outdated copy.** `many_tasks/build/pool` has 100,627 ids in many.txt, the final list has 100,149; few.txt differs as well [measured, just before this was written]. Copy again. The old copy does not touch the held sets, but up to 510 of its tasks are duplicates or near copies.
- The held-out tasks are new tasks, but mostly **not new rules**. In samples of 24, MANY still held a task with the same rule for 17 (held_old, 71%, range 51 to 85) and 14 (held_seeds, 58%, 39 to 76); the nearest task of FEW had the same rule for 6 and 2 [read]. So a better held-out score of MANY does not alone show that it learned to infer rules. It has simply met more of the rules. Split the score with `held_nearness.tsv`.

Example: the held task h009417 says "fill the enclosed shapes with the same color as the outline". It is no near copy of anything in MANY (highest likeness 0.33, the limit is 0.45). Yet MANY contains s011866, which fills outlined shapes too and also swaps two colours. The nearest task of FEW, s065210, is about something else: fill a green square with yellow if a blue square touches it.

```
held h009417 (one pair)            s011866 in MANY (part of one pair)
.1111..  ->  .1111..               7777.  ->  6666.
.1..1..      .1111..               7..7.      6666.
.1111..      .1111..               7..7.      6666.
                                   7777.      6666.
```

These counts rest on the descriptions of the three nearest tasks. That errs both ways: more matches may lie further away, and some matches are false because the grids do not do what the text says. s043985 also promises to fill outlines, but the six pairs I looked at only paint everything red.

## Download

Both files have the size and the sha256 of the Hugging Face listing: 2,798,072,950 and 3,389,250,697 bytes [measured]. Every line parses: 95,273 + 104,455 = 199,728 rows [counted]. The piece downloaded earlier is a byte-for-byte beginning of the first file, so old row numbers still mean the same tasks. An id is `h` (data_100k) or `s` (data_suggestfunction_100k) and the row number from 0.

**Pairs kept:** the first 10 pairs of a row, in file order, that have different inputs and two proper grids (at most 30 by 30, colours 0 to 9). This needs no draw and gives the same pairs every time. That the pairs of a row come in no special order is my assumption, not checked.

## Thrown out [counted]

| reason | rows |
|---|---|
| fewer than 5 usable pairs: too few different ones | 3,575 |
| fewer than 5 usable pairs: grids over 30 by 30 or broken | 691 |
| output always equal to the input | 0 |
| same input with different outputs | 0 |
| too long for the loader of the base run (it takes any number of tokens; the longest pair has 1,860) | 0 |
| the same output in every pair (my addition: such a rule does not read its input) | 1,884 |
| holds a pair of an ARC-AGI-1 training task | 651 |
| holds a pair of an ARC-AGI-1 evaluation task | 88 |
| duplicate, same pairs | 19,746 |
| duplicate, same program | 339 |

A row counts under the first reason that hits it. 26,899 rows are not packed (`thrown_out.tsv`). 75 more flawed rows belong to the old held-out tasks; they stay there and carry `flaw` in `meta.jsonl`.

- Pairs are compared up to turns, mirrors and any renaming of colours. 300 of 300 random changes of that kind left the key unchanged [measured].
- Duplicate means: same program text, or at least 3 equal pairs that are half of the smaller task, or more than half of the larger one. Of 10 such duplicates I looked at, all 10 act alike [read].
- A pair counts as an ARC pair only if neither grid has one colour only and both together have at least 20 cells. 60 MANY tasks share only such simple pairs with ARC-AGI-1 (48 training, 11 evaluation, 1 both) and stay. Example of a real hit: h000273, "tile the pattern in all four quadrants", equals the evaluation task ccd554ac.
- 12 MANY tasks hold a pair of one of the base run's other training tasks (for instance 3cd86f4f) and stay.

## Lists [counted]

| list | tasks | what |
|---|---|---|
| many | 100,149 | the pool |
| few | 1,000 | drawn from many, seats per seed in proportion, seed 1 |
| held_old | 2,721 | the never-trained tasks of the earlier reports; same set and same first five pairs as in `cause/lists.pkl` [measured] |
| held_seeds | 9,278 | every task whose first-named seed is one of 16 drawn seeds |
| near_held_old | 20,672 | near copies of held_old, unused |
| near_held_seeds | 14,525 | near copies of held_seeds, unused |
| names_held_seed | 25,484 | a held seed was among the four seeds shown to the writing model, unused |

- 16 of 160 seeds, `default_rng(0).choice`: `held_seed_names.txt`. Three of them (db93a21d 2,594, af902bf9 1,353, 776ffc46 1,254) make up over half of held_seeds, so give the score per seed as well. I had looked at the sizes of eight draws before settling, and took draw 0.
- That the first of the four seeds is the nearest is my reading, not documented. 6,201 MANY tasks have no seed named; whether a held seed stands behind some of them is unknown.
- Checks on the final version, all passed [measured]: lists do not overlap; no MANY task keeps a non-simple ARC-AGI-1 pair, names a held seed, or shares 3 or more such pairs with a held task (1 or 2 shared: 1,070 tasks for held_old, 1,279 for held_seeds). Of 3,000 random packed tasks, the 1,365 from the h file equal their raw rows. The s rows were not compared with the raw file.

## Near copies: the limit and how good it is

Likeness is the mean of two cosines: rare words and word pairs of the description, and short token runs of the rule's program. Colours and directions are made equal first. **Near copy: likeness of at least 0.45, or at least 3 pairs in common.**

The limit was picked with the wanted size in view: on text alone 0.40 leaves 89,842 tasks, 0.45 leaves 102,268, 0.50 leaves 111,158. It separates poorly. Of 48 pairs judged without seeing the number, the rule was the same in 14 of 24 below 0.45 and in 17 of 24 above [read]. No other text measure I tried was clearly better.

| pair | likeness | what I read |
|---|---|---|
| h034398 / h008056 | 0.47 | taken out, rightly: a spiral from one pixel |
| s073506 / h005189 | 0.50 | taken out, rightly: repair a mirrored object under a rectangle |
| s009971 / h005080 | 0.49 | taken out, wrongly: colour by number of colours / by number of cells |
| s004413 / h000663 | 0.42 | left in, rightly: another rule |
| h041444 / h010098 | 0.41 | left in, wrongly: both mirror over the middle |
| h053772 / h009189 | 0.40 | left in, wrongly: both shift every colour by one |

Likeness of the held tasks to their nearest training task, 5 / 50 / 95 percent points [measured]: held_old to MANY .26 .40 .45, to FEW .12 .22 .38; held_seeds to MANY .23 .36 .45, to FEW .12 .20 .35. Below 0.30 to MANY: 366 of held_old and 2,402 of held_seeds. This does not mean "new rule": of 8 such tasks I read, 4 still had their rule in MANY.

A cleaner split: 23.1% of held_old and 14.2% of held_seeds are answered by one plain whole-grid operation (a turn, a mirror, a fixed renaming of colours and so on), found from the grids alone. All of those in held_old and 99.9% in held_seeds have that same operation in MANY; 79.5% and 92.5% have it in FEW [measured].

## The pool

| | MANY | FEW |
|---|---|---|
| tasks / pairs | 100,149 / 979,886 | 1,000 / 9,758 |
| tokens of a pair, mean | 342 (median 270, 95% 840) | 345 |
| question with 2 to 4 demonstrations, mean | 1,369 (99% 4,873, longest 9,301) | 1,398 |
| output as large as the input | 84% | 85% |
| from the s file / the h file | 53,781 / 46,368 | 530 / 470 |
| answered by one plain operation | 14.5% | 14.1% |

[measured] The base run's longest question has 9,661 tokens, so nothing here is longer. Some tasks show little variety: 1,643 of MANY have fewer than 3 different pairs up to turns and colours.

**How many different rules: about 20,000 to 50,000, not 100,000 [guessed from a read sample].** For 40 random MANY tasks I read the 8 nearest others and counted those with the same rule (colour, side, turn, size or number may differ). 11 of 40 had none. The mean of 1/(1 + count) gives 49,000 rules by description (39,000 to 60,000). Counting only rules that the grids really follow, with all pure recolourings as one rule and all cut-outs as one, gives 19,000 (11,000 to 28,000). Only 8 neighbours were read, so common rules are counted too often and the numbers lean high. Pure recolouring is the largest class: 7,974 MANY tasks.

**Words** (2.63 a task; 6,244 different, half of them used once): color transformation 15.9%, object detection 11.7, rotation 6.6, symmetry 6.0, color mapping 5.8, filling 5.7, translation 5.7, scaling 5.1, reflection 4.7, color change 4.6.

**Library calls in the rule:** find_connected_components 50.3%, blit_sprite 24.2, crop 20.8, bounding_box 19.7, object_position 18.9, object_colors 17.7, detect_objects 13.6, blit_object 9.8, draw_line 6.3, translate 5.6; none 21.2%. FEW looks alike. Full lists: `describe.txt`.

**Noise [read], 40 random MANY tasks as pictures:** the grids follow a rule one can say in 25 (62%, range 47 to 76). Three demonstrations fix the answer in 23 (58%, 42 to 71). The description says what the grids do in 21 (52%, 37 to 67). So roughly four in ten questions have no answer a solver could find. The training loss on BARC has a floor from this, and FEW can only memorise these.

**Visits [worked out]:** with 4,000 BARC questions an epoch for 330 epochs, a MANY task comes about 13 times and a FEW task 1,320 times. These questions add about 5.5 million tokens to the 7.1 million of an epoch of ordinary questions (+77%).

## Five tasks

Taken by me from the 40 above because their grids are small, so this is not a random draw. Black is a dot; two or three pairs each. In the first three, text and grids agree. In s060852 the text asks to fill enclosed areas, but the grids only rename colours. In s001046 I could not find a rule that a solver could infer.

**h040060** (rotation, scaling, translation). In the input, you will see a colored pattern on a black background. To make the output, rotate the pattern 180 degrees and scale it up by a factor of 2.
```
.66.  ->  ..6666..      |      .2...  ->  ..77666666
6666      ..6666..      |      223..      ..77666666
.11.      66666666      |      22.4.      1177..9966
6666      66666666      |      69.71      1177..9966
.66.      ..1111..      |      6667.      ..44..2222
          ..1111..      |                 ..44..2222
          66666666      |                 ....332222
          66666666      |                 ....332222
          ..6666..      |                 ......22..
          ..6666..      |                 ......22..
```

**s092373** (contact detection, cropping, object extraction). In the input, you will see a grid with several blue and yellow objects. One of these objects will be touching a green pixel. The goal is to identify the blue or yellow object that touches the green pixel and crop it from the grid to form the output.
```
...444....  ->  11      |      ..........  ->  44
..1134....      11      |      ....44....      44
..11......              |      ....44....
..........              |      ....3..44.
..........              |      11.....44.
..........              |      111.......
..44......              |      .11.......
..44......              |      ..........
..........              |      ..........
..........              |      ..........
```

**h024631** (pixel manipulation, color shifting). In the input you will see a grid with one yellow pixel. To make the output, you should change the color of the pixel to the left of the yellow pixel to green and the pixel above the yellow pixel to orange.
```
......  ->  ......      |      ......  ->  ......      |      ....  ->  ....
......      ......      |      ......      ......      |      ....      .3..
......      ......      |      ......      ...3..      |      .4..      74..
......      ......      |      ...4..      ..74..      |      ....      ....
......      ..3...      |      ......      ......
..4...      .74...      |      ......      ......
```

**s060852** (flood fill, region identification). In the input, you will see a black grid with groups of two or more surrounding pixels in red, blue, or green, enclosing areas of black pixels. To make the output, fill the black areas surrounded by red pixels with yellow, areas surrounded by blue pixels with teal, and areas surrounded by green pixels with red.
```
............  ->  ............      |      ..............  ->  ..............
........222.      ........444.      |      ..............      ..............
..2222..222.      ..4444..444.      |      ......1111....      ......8888....
..2222......      ..4444......      |      .222..1111....      .444..8888....
............      ............      |      .2.2..........      .4.4..........
............      ............      |      .2.2..........      .4.4..........
...111.2222.      ...888.4444.      |      .222......111.      .444......888.
...1.1.2..2.      ...8.8.4..4.      |      ..........1.1.      ..........8.8.
...1.1.2222.      ...8.8.4444.      |      ......333.111.      ......222.888.
22.111......      44.888......      |      ......3.3.....      ......2.2.....
22..........      44..........      |      ......3.3.....      ......2.2.....
22..........      44..........      |      ......333.....      ......222.....
```

**s001046** (color blending, central symmetry, color matching). In the input, you will see a grid with a pattern of colored pixels forming a symmetrical shape around the center. To make the output, you should blend the colors of the pixels in a way that each pixel's color becomes the average of its own color and the color of the pixel diametrically opposite to it, thereby creating a central symmetry effect.
```
................  ->  ................      |      ..............  ->  ..............
................      ................      |      ..............      ..............
................      ................      |      ..............      ..............
................      ................      |      ..............      ..............
................      ................      |      ..............      ..............
.......292......      .......472......      |      ..............      ..............
.......686......      .......746......      |      ......797.....      ......567.....
.......292......      .......292......      |      ......141.....      ......651.....
................      ................      |      ......797.....      ......797.....
................      ................      |      ..............      ..............
................      ................      |      ..............      ..............
................      ................      |      ..............      ..............
                                            |      ..............      ..............
                                            |      ..............      ..............
```

## Not done, and departures

- No program was run, so "same rule" rests on text and grids. One judge (me), samples of 24 to 48, all drawn from the first version of the pool. All 40 noise tasks are still in the final one.
- Synthetic tasks with the same rule as an ARC-AGI-1 evaluation task but other grids were not searched for. Only equal pairs were removed.
- A first version stood in `packed/` from 01:22 to 01:27 KST. It missed duplicates among tasks that show only one or two different pairs.
- `packed_small/` (39 MB, 10,852 tasks) was built before that fix. Use it for tests of code only.
- Written on /data: `barc/packed` 702 MB and `barc/packed_small` 39 MB; 47 GB were left. 9.2 GB of working files lie in `data/work` in the scratchpad on `/`; they can go once nobody wants to run the scripts again.
- Order of the scripts: `scan.py`, `feat.py`, `ops.py`, `plan.py`, `near2.py`, `final.py`, `check_final.py`, `check_held.py`, `nearness.py`, `describe.py`, `more.py`. My judgements: `judged/judged.py`.
