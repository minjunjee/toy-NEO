# Do ARC tasks with different rules share act codes? (25 December 2026, 06:10 KST)

Marks were written at 04:59 KST (MARKS.md); what was added after looking is dated there. Work on the 400 training tasks only. One seed a run. Nothing here is a claim before a second seed.
Runs: "practice" = neo_on_arc_rearc_spliced_off_s42, "no practice" = neo_on_arc_rearc_s42, "base" = neo_on_arc_base_spliced_off_s42 (base setting with practice), and for colours also neo_on_arc_base_s42 (base setting, no practice).
"Solves" = at least 4 of 8 new grids wholly right with the program handed over by one pair of single cells (every token the most likely one; not decoded token by token).

## In short
1. **Tasks with the same first codes are alike, far beyond chance** (measured). They do the same kind of thing: 9 9 9 9 = paint black squares in noise, 118 118 118 118 = two panels, paint where both are empty, 394 394 394 394 = put a ring around.
2. **But such a code is the name of a kind of act, not an act that is carried out as said** (measured). Asked on B's grids, the program of A does A's rule in 1 of 65 ordered pairs that share codes 1-4 or 1-5 and have another rule. It does B's rule, in A's colour. Two tasks with different rules can
   even have the same six codes and both be solved (38 tasks): what the grid looks like decides which rule is done.
3. **The colour is a real shared primitive, in every run looked at, also without practice** (measured). Section 18 says otherwise and has to be corrected.
4. **One number: 1.8% of the 400 tasks (7), interval 0.5 to 3.2, are written in shared primitives with practice; 6.0% (24), 3.8 to 8.8, without practice.** In nearly all of them the two parts are "kind of act" + "colour". No task was found that is written as one act and another act.
5. By my own marks the answer to "are act codes shared between tasks with different rules" is **no**: two of three conditions hold, the third fails (24.3% of the pairs, but random pairs reach 10.4% where at most 5% was allowed).

## A fault in earlier figures, to be corrected
`runs_mdlarc/lists/lists.json`, which `scripts/arc/practice/ex.py` reads for every run, holds the base runs' list. 6,398 of its 6,400 "unseen" grids are in the training data of the RE-ARC runs (counted). So the "unseen RE-ARC grids" of section 18 and of every `practice/` script on a RE-ARC run were grids the
run had trained on. (`mdl_primitives.py` makes its own list and is not affected; which figures of section 14 came through `ex.py` I did not trace.) All figures here use `lists-new.json`: 16 new grids a task, 0 of 6,400 in the training data.

## 1. Groups (counted)
| run | program works | groups with codes 1-5 the same | tasks | groups with codes 1-4 the same | tasks | tasks whose whole program another task has too |
|---|---|---|---|---|---|---|
| practice | 266 | 28 | 66 | 58 | 152 | 84 |
| no practice | 283 | 21 | 50 | 60 | 143 | 60 |
| base | 47 | 18 | 43 | 48 | 126 | 60 |

Codes dealt anew at every place give 0 groups. That says little: codes 1-4 are mostly one code said four times. All groups with plain words stand at the end.

Likeness of the tasks of a group, only pairs whose rules are different, against random groups of the same size and the same kind of answer size (measured; interval over groups):
| run | same codes | groups, pairs | text of the solutions: real, random, more by | my blind label the same: real, random, more by |
|---|---|---|---|---|
| practice | 1-5 | 21, 31 | 0.211, 0.092, 0.119 [0.067, 0.180] | 0.733, 0.131, 0.603 [0.411, 0.774] |
| practice | 1-4 | 47, 97 | 0.155, 0.092, 0.063 [0.040, 0.087] | 0.705, 0.135, 0.570 [0.455, 0.683] |
| no practice | 1-5 | 19, 28 | 0.211, 0.090, 0.121 [0.066, 0.189] | 0.789, 0.134, 0.655 [0.492, 0.815] |
| no practice | 1-4 | 51, 76 | 0.164, 0.091, 0.073 [0.043, 0.105] | 0.676, 0.131, 0.545 [0.413, 0.663] |
| base | 1-5 | 18, 24 | 0.148, 0.087, 0.060 [0.008, 0.120] | 0.667, 0.128, 0.539 [0.311, 0.761] |
| base | 1-4 | 47, 108 | 0.162, 0.089, 0.073 [0.041, 0.110] | 0.594, 0.130, 0.463 [0.330, 0.593] |

By text a real group beats a random one in 65 to 82% of the draws. The labels were given to all 400 tasks in shuffled order from pictures, before a group was opened; I had seen the programs of 17 tasks before. A language model gave them, not a person.

## 2. What the shared codes do (measured)
A's whole program on B's new grids. "Pairs" are ordered pairs, both programs work; share of pairs with half of the grids or more right.
| run | A and B | pairs | B's own answer | A's rule | B's act in A's colour (both paint one new colour) |
|---|---|---|---|---|---|
| practice | same codes 1-4 or 1-5, different rules | 104 | 72 | 1 of 65 | 17 of 18 |
| practice | the same, same act in another colour | 38 | 0 | 27 of 38 | 18 of 18 |
| practice | the same six codes, different rules | 32 | 32 | 0 of 25 | - |
| practice | random, different rules | 600 | 15 | 43 of 427 | 2 of 32 |
| no practice | same codes 1-4 or 1-5, different rules | 76 | 46 | 2 of 51 | 16 of 16 |
| no practice | the same six codes, different rules | 32 | 32 | 0 of 28 | - |
| no practice | random, different rules | 600 | 12 | 43 of 441 | 1 of 26 |

Example, no practice: 241 241 241 241 264 208 is the program of three tasks: cells go to the line of their colour, to the grey bar, to the wall of their colour. The program does not say which; the grid shows it.
Random pairs do A's rule more often than pairs with shared codes because some rules act on the whole grid (turn, tile) and are carried out on any grid. On grids of unrelated tasks a program does its rule in 14.5% [11.4, 17.8] of the grids (254 programs; 27 in half or more); without practice 13.3%.
Not all "different" pairs are far apart: two mosaic tasks with another mask colour count as different because neither solution runs on the other's grids. So the share of truly different rules with one program is smaller than 38 tasks. I did not sort them by hand.

## 3. Exchange: codes 1..k of A + the rest of B, on B's grids (measured, every ordered pair with a working B)
If A and B have the same codes 1..k this is B's own program and tests nothing. That holds for the example 3aa6fb7a / 60b61512 as reported (40 40 40 40 289); such pairs are left out. Success: B is solved, and A's whole program does not solve B.
| run, k | A and B | ordered pairs | work |
|---|---|---|---|
| practice, 5 | same act in another colour, codes shared in part | 39 | 32 = 82.1% [66.7, 93.3] |
| practice, 5 | same act in another colour, no code shared | 205 | 3 = 1.5% [0.0, 3.9] |
| practice, 5 | different rules, codes shared in part | 984 | 81 = 8.2% [5.5, 11.4] |
| practice, 5 | different rules, no code shared (random pairs) | 104,550 | 406 = 0.4% [0.3, 0.5] |
| practice, 4 | different rules, no code shared | 105,240 | 1,242 = 1.2% [1.0, 1.4] |
| no practice, 4 | same act in another colour, codes shared in part | 14 | 13 = 92.9% [72.7, 100] |
| no practice, 4 | different rules, codes shared in part | 173 | 40 = 23.1% [15.6, 32.0] |
| no practice, 4 | different rules, no code shared | 111,656 | 624 = 0.6% [0.4, 0.7] |

Pairs with different rules that work both ways round: 44 (practice, k = 5), 67 (practice, k = 4), 31 (no practice, k = 4). Twins with the same rule: A's whole program already solves B in 105 of 206 ordered pairs, so nothing can be shown by exchange there.
Among tasks that both paint one new colour (practice, k = 5): different rules with the same codes 1-3: 14 of 14 work; different rules with other codes: 119 of 3,412 = 3.5%.

## 4. The one number
Definition (MARKS.md, before looking): the program works; it can be cut in two parts, each of which another task with another rule has at the same places; neither of the two solves the task with its whole program; and neither part can be replaced by that of a random task (at most 1 of 10 draws solves it).
| run | strict: both have another rule | loose: the front may come from the same act in another colour | only "each code stands at the same place in a task of another rule", and works | the same with codes dealt anew |
|---|---|---|---|---|
| practice | 7 = 1.8% [0.5, 3.2] | 14 = 3.5% [1.8, 5.2] | 113 | 36 on average |
| no practice | 24 = 6.0% [3.8, 8.8] | 29 = 7.2% [5.0, 10.0] | 118 | 35 |
| base | 4 = 1.0% [0.2, 2.0] | 5 = 1.2% [0.2, 2.5] | 19 | 11 |

Before the last two conditions it was 58, 76 and 12 tasks. The usual reason for falling out: the other task's whole program solves this one as well (46, 46, 7), that is, the two programs are not told apart.
Found after looking, so weaker: a colour has two or three codes with one meaning, and taking them as one raises the number. Tasks whose colour code can come from other tasks and whose codes 1-4 a task of another rule has: 26 = 6.5% (practice), 28 = 7.0% (no practice).

The strict ones, practice: b27ca6d3 (ring around + green), 543a7ed5, 83302e8f (enclosed or open + its two colours), 90f3ed37, a8d7556c and 3eda0437 (black squares in noise + red, + pink), a699fb00 (join in a row + red).
The strict ones, no practice: d4a91cb9 bdad9b1f 44d8ac46 6cf79266 ce9e57f2 af902bf9 a8d7556c 67a423a3 a5313dff e73095fd 44f52bb0 d6ad076f 4258a5f9 68b16354 253bf280 36fdfd69 b27ca6d3 00d62c1b a699fb00 a5f85a15 4612dd53 90f3ed37 b2862040 508bd3b6.

## 5. The colour, without using the exchanges (measured)
89 tasks paint in one colour no input holds. Only that colour of the answer was changed in their own pairs, and the pairs read again. Then the task's own codes 1-4 were put before the codes that OTHER tasks write for the new colour; wanted: the task's answer in the new colour, on new grids. Only questions right as written:
| run | codes 1-6 that stay when only the colour changes | codes 5-6 from other tasks | code 6 alone | a third colour's codes | questions, tasks |
|---|---|---|---|---|---|
| practice | 90 90 88 84 50 1% | 92.1% [87.3, 96.2] | 94.8% [90.7, 98.3] | 0.0% | 445, 64 |
| no practice | 94 95 92 82 5 0% | 98.3% [97.0, 99.3] | 90.2% [84.9, 95.0] | 0.0% | 459, 63 |
| base, practice | 81 61 46 31 5 0% | 100% | 98.2% [93.9, 100] | 0.0% | 54, 10 |
| base, no practice | 43 19 11 7 2 2% | 96.5% [88.9, 100] | 48.3% [28.6, 67.9] | 0.0% | 29, 5 |

So section 18 has to be changed in three points. (a) The colour code is in 57 to 59 of the 64 painting tasks that work, not in 28 of 89: the tasks mostly use a second set of codes (1 = 205, 2 = 478, 3 = 168, 4 = 55, 6 = 322, 7 = 132, 8 = 403, 9 = 325) that the exchanges do not use, so a search through exchanges misses it.
(b) Practice is not what makes it: without practice it is there and cleaner (yellow = 427 448, red = 318 290, blue = 507 381, green = 417 464, light blue = 429 212, orange = 505 365). (c) The base setting has colour codes in painting tasks too. What the many pairs a task bring is that the ACT codes stay the same when the colour changes.
All of this was seen in training with other colours (colours are changed at random there), so it is sharing, not something new.

## 6. Which acts (counted, by blind label; practice / no practice)
Share of tasks whose codes 1-4 a task with another rule has too: put a ring around 78 / 61%, change the colour of shapes 56 / 52%, draw lines 55 / 45%, fill what is enclosed 54 / 39%, cut out 52 / 45%, scale 45 / 55%. Rules that stay whole: tile or mirror 4 / 12%, change every colour 12 / 12%, move 30 / 23%, copy 29 / 29%.
Tasks that count under 4 are nearly all fillings, rings, lines and recolourings: 7 of 7 and 23 of 24 have an answer as large as the input. Of 138 tasks with an answer of another size 0 and 1 count.

## 7. "Push + left" (measured)
Own pairs turned by a quarter, half, three quarters. Where the rule changes with the turn (85 task-turns; 68 solved from turned pairs) only 40 to 42% of codes 1-4 and 33 to 34% of codes 5-6 stay: the whole program is renamed, there is no direction code. Without practice the same (114 task-turns, 38 to 42%).
Codes 5-6 of a task under another turn do as well as those of the same turn (90% of 5 cases, 84% of 7), so they carry no direction. Too few cases for more.

## 8. What failed, what is not checked
- One run of mine ran out of memory at 05:21 KST because others filled GPU 3 at the same moment; repeated. The training there ended by itself at 05:23 KST, 330 epochs, checkpoint written.
- The first comparison of the hand-written solutions hung for 8 minutes and was started again. A solution that takes longer than 0.3 s on a grid counts as not solving it (1,272 cases on new grids).
- One limit in my marks was badly chosen: random pairs do A's rule in 10%, because whole-grid rules run anywhere. I did not change the limit of 5%.
- Not checked: a second seed; checkpoints in the middle; several demonstration pairs at once instead of one program (real use reads all pairs); decoding token by token; cuts other than front and back; whether other programs of a task than the one chosen share more.
- The program of a task here is that of the pair that agrees most with the others. For 3aa6fb7a it is 40 40 40 40 476 205, not ..289 64 as in section 18: its pairs write different codes for fill and for blue.

## Files
MARKS.md; lists-new.json (grids); out/*.log and *.json (all answers); programs.py, relation.py, relation_own.py, labels.py, alike.py, recolour.py, meaning.py, look.py, exchange.py, pairs.py, pairs2.py, number.py, final.py, synonyms.py, acts_kinds.py, direction.py, listing.py; run.sh <run> <script>.

# All groups of tasks that share their first four (or five) codes but not the whole program

Colours: 1 blue, 2 red, 3 green, 4 yellow, 5 grey, 6 pink, 7 orange, 8 light blue, 9 maroon. `works`: right counting grids of 8 with the program handed over by one pair of single cells.
Relation by running the hand-written solutions on each other's grids. Words and labels are mine, the labels given blind (MARKS.md).

## Best setting with practice: neo_on_arc_rearc_spliced_off_s42

**118 118 118 118** (8 same act, 2 same rule; one label: combine-panels)

- 1b2d62fb, then 118 403: two panels; light blue where both are empty (works 8)
- 6430c8c4, then 207 168: two panels; green where both are empty (works 8)
- f2829549, then 207 168: two panels; green where both are empty (grey bar) (works 8)
- 94f9d214, then 207 478: two panels; red where both are empty (other panel size) (works 8)
- fafffa47, then 207 478: two panels; red where both are empty (works 8)

**17 17 17 17** (10 different; one label: draw-line)

- 6e19193c, then 17 329: corner pieces shoot a diagonal (works 4)
- 5c0a986e, then 17 406: diagonals from the corners of red and blue squares (works 0)
- b8cdaf2b, then 212 329: diagonals from the base of the tower (works 8)
- ec883f72, then 212 329: diagonals from the corners of an opening (works 8)
- 7ddcd7ec, then 212 406: diagonal tails go on (works 8)

**469 469 469 469** (3 different, 2 same act, 1 same rule; one label: fill-enclosed)

- 44d8ac46, then 314 478: the insides of grey frames become red if square (works 8)
- a5313dff, then 469 64: what a red frame encloses becomes blue (works 8)
- e73095fd, then 476 55: enclosed areas become yellow (works 6)
- 00d62c1b, then 476 393: what is enclosed becomes yellow (works 7)

**84 84 84 84** (6 different; labels: answer-by-count-or-property, cut-out)

- 5bd6f4ac, then 75 231: the densest 3x3 piece cut out (works 2)
- 88a62173, then 75 231: the odd quadrant, cut out (works 7)
- d10ecb37, then 84 298: the four corner colours of the pattern (works 0)
- 1c786137, then 286 45: what stands inside the frame cut out (works 8)

**224 224 224 224** (6 different; one label: draw-line)

- d037b0a7, then 320 43: coloured cells shoot down (works 5)
- 22eb0ac0, then 320 343: row ends of the same colour are joined (works 4)
- 6d58a25d, then 320 343: cells inside the arrow's width shoot to its tip (works 7)
- 8d510a79, then 320 343: coloured cells shoot to the grey bar (works 3)

**9 9 9 9** (1 same act, 5 different; labels: draw-line, fill-enclosed)

- fcc82909, then 314 168: green columns below squares, as long as the number of colours (works 2)
- 6cf79266, then 314 205: 3x3 black squares in noise become blue (works 8)
- 3eda0437, then 314 322: the largest black rectangle in noise becomes pink (works 5)
- a8d7556c, then 314 478: 2x2 black squares in noise become red (works 4)

**386 386 386 386** (3 different; labels: draw-line, surround)

- ecdecbb3, then 110 343: cells shoot to a line and get a ring there (works 8)
- 0ca9ddb6, then 452 393: red cells get yellow corners, blue ones orange sides (works 2)
- 67a423a3, then 466 55: the crossing of two lines gets a yellow ring (works 8)

**160 160 160 160** (3 different; one label: move-objects)

- d687bc17, then 63 273: cells are pulled to the wall of their colour, others removed (works 8)
- 1a07d186, then 63 424: cells are pulled to the line of their colour, others removed (works 6)
- 4093f84a, then 302 424: loose cells pile up on the grey bar (works 5)

**296 296 296 296** (3 different; one label: copy-objects)

- 1e32b0e9, then 188 43: every panel gets the pattern of the full one (works 8)
- 39e1d7f9, then 283 43: the arms of a flower are copied to single centres (works 7)
- 447fd412, then 283 257: a pattern of two colours is completed at scaled marks (works 5)

**42 42 42 42** (2 different, 1 same rule; one label: cut-out)

- be94b721, then 102 45: the larger shape cut out (works 1)
- 48d8fb45, then 102 408: the shape with the marked cell cut out, without the mark (works 2)
- 1f85a75f, then 147 45: the one shape among noise cut out (works 8)

**53 53 53 53** (3 different; one label: draw-line)

- f1cefba8, then 53 343: bars go on through the frame to the edge (works 7)
- 41e4d17e, then 124 322: pink rows and columns through the centres of frames (works 8)
- 23581191, then 444 478: a light-blue and an orange cell become crossing lines (works 1)

**225 225 225 225** (1 same act, 2 different; one label: answer-by-count-or-property)

- b9b7f026, then 488 45: one cell: the colour of the rectangle with a hole (works 8)
- 27a28665, then 488 205: one colour that names the shape (works 3)
- 44f52bb0, then 488 205: one cell: symmetric or not (works 3)

**423 423 423 423** (3 different; one label: draw-line)

- 5c2c9af4, then 353 257: nested frames around three cells (works 1)
- 28e73c20, then 423 222: a green spiral is drawn (works 0)
- d22278a0, then 423 329: nested corner lines around each coloured corner (works 3)

**432 432 432 432** (3 different; one label: draw-line)

- 40853293, then 294 346: coloured cells in line are joined (works 5)
- ded97339, then 294 346: light-blue cells in one row or column are joined (works 8)
- 2c608aff, then 320 343: coloured cells shoot to the big square (works 8)

**474 474 474 474** (3 different; labels: draw-line, fill-enclosed)

- 3bd67248, then 86 393: a red diagonal and a yellow bottom row (works 2)
- 508bd3b6, then 314 168: a light-blue diagonal goes on and bounces off a wall, in green (works 7)
- aba27056, then 474 55: a cup is filled yellow and spills out in rays (works 8)

**87 87 87 87** (3 different; labels: combine-panels, cut-out)

- 7c008303, then 177 142: a mask panel painted in the four key colours (works 7)
- 3de23699, then 177 448: the shape between marks cut out in the marks' colour (works 8)
- 77fdfe62, then 177 448: the inside cut out and painted in the four corner colours (works 7)

**387 387 387 387** (1 same act, 2 different; one label: surround)

- 4258a5f9, then 64 64: grey cells get a blue ring (works 8)
- 913fb3ed, then 64 64: cells get a ring in a fixed colour of their own (works 0)
- 543a7ed5, then 222 393: frames get a green ring and a yellow inside (works 6)

**328 328 328 328** (3 same act; labels: fill-enclosed, remove)

- bb43febb, then 314 478: the inside of grey rectangles becomes red (works 8)
- 4347f46a, then 320 420: rectangles are hollowed out (works 8)
- 50cb2852, then 328 403: the inside of rectangles becomes light blue (works 8)

**44 44 44 44** (2 different, 1 same rule; one label: answer-by-count-or-property)

- 4be741c5, then 440 45: the colours of the stripes, in order (works 8)
- f8b3ba0a, then 440 231: the colours by how often they occur (works 7)
- f8ff0b80, then 440 231: the colours of the shapes, sorted by size (works 1)

**173 173 173 173** (3 different; labels: answer-by-count-or-property, cut-out, scale)

- 7837ac64, then 75 491: 3x3 summary of the marked crossings of a lattice (works 6)
- 5ad4f10b, then 286 45: a big blob pattern is shrunk to 3x3 in the noise colour (works 7)
- d0f5fe59, then 440 231: as many diagonal cells as there are shapes (works 0)

**180 180 180 180** (3 different; labels: fill-enclosed, recolour-objects)

- 776ffc46, then 283 43: shapes like the framed one take its colour (works 6)
- e5062a87, then 283 43: a red shape's empty twins become red (works 0)
- 63613498, then 473 43: the shape that equals the framed one becomes grey (works 5)

**68 68 68 68** (2 different, 1 same act; one label: recolour-objects)

- 67385a82, then 68 403: shapes of exactly three cells become light blue (works 3)
- b2862040, then 68 403: shapes with holes become light blue (works 8)
- 810b9b61, then 463 222: closed shapes become green (works 8)

**34 34 34 34** (3 different; one label: fill-enclosed)

- c0f76784, then 407 407: insides of frames painted by size (works 0)
- 694f12f3, then 502 64: the insides of rectangles become blue (small) or red (large) (works 3)
- 868de0fa, then 502 502: insides of frames become red (even side) or orange (odd) (works 2)

**38 38 38 38** (3 different; labels: rearrange, scale)

- 9aec4887, then 38 298: a shape is put into a frame and painted by its nearest side (works 7)
- 6b9890af, then 38 372: a shape is enlarged to fit into the red frame (works 8)
- 846bdb03, then 139 481: two shapes put between two coloured ends (works 8)

**155 155 155 155** (3 different; labels: complete-shape-or-pattern, copy-objects)

- 8eb1be9a, then 32 218: a row pattern repeated down the grid (works 2)
- c444b776, then 32 218: one panel's pattern copied to all panels (works 8)
- d8c310e9, then 188 43: a row pattern is completed to the right (works 5)

**495 495 495 495** (3 different; labels: recolour-objects, surround)

- 95990924, then 86 64: each grey square gets four fixed colours at its corners (works 0)
- b6afb2da, then 86 393: grey rectangles in three colours: corners, border, inside (works 0)
- a9f96cdd, then 407 407: the cell gives four fixed colours to its corners (works 0)

**352 352 352 352** (3 different; one label: draw-line)

- 97999447, then 352 468: cells shoot right, their colour and grey in turn (works 8)
- ef135b50, then 460 325: the space between two rectangles in a row becomes maroon (works 7)
- a699fb00, then 460 478: two cells in one row are joined in red (works 8)

**392 392 392 392** (3 different; one label: draw-line)

- a2fd1cf0, then 392 403: red and green are joined by a light-blue corner line (works 5)
- dbc1a6ce, then 392 403: blue cells in one row or column are joined in light blue (works 8)
- d4a91cb9, then 460 55: red and light blue are joined by a yellow corner line (works 7)

**219 219 219 219** (1 different; labels: copy-objects, draw-line)

- 3ac3eb23, then 32 329: a column of chequered cells below each mark (works 6)
- 045e512c, then 288 329: the big shape is repeated in the direction of its marks (works 5)

**3 3 3 3** (1 different; one label: surround)

- 93b581b8, then 3 329: a 2x2 square's colours are repeated beyond the opposite corners (works 8)
- 0962bcdd, then 3 406: every small flower grows outward (works 8)

**253 253 253 253** (1 different; labels: answer-by-count-or-property, recolour-everything)

- 0d3d703e, then 253 393: every colour replaced by a fixed other one (works 0)
- 54d9e175, then 407 407: every small panel filled with the colour its dot stands for (works 1)

**31 31 31 31** (1 different; one label: move-objects)

- 1caeab9d, then 28 305: shapes are lifted to the row of the blue one (works 0)
- 1e0a9b12, then 31 305: coloured cells fall to the bottom (works 0)

**344 344 344 344** (1 different; one label: draw-line)

- 2281f1f4, then 460 478: red cells where marked rows and columns cross (works 8)
- 90f3ed37, then 476 205: short tails are lengthened in blue to match a pattern (works 8)

**146 146 146 146** (1 different; one label: answer-by-count-or-property)

- a85d4709, then 86 393: row colours that name the column of the grey cell (works 0)
- 25d8a9c8, then 240 468: rows of one colour become grey, others black (works 4)

**444 444 444 444** (1 different; one label: draw-line)

- 29c11459, then 354 509: two cells are joined, each with its colour, grey in the middle (works 8)
- 8403a5d5, then 444 468: stripes from a cell to the edge, every other column, grey caps between (works 7)

**311 311 311 311** (1 different; labels: draw-line, surround)

- 2dd70a9a, then 388 238: red and green are joined by a green path around obstacles (works 4)
- 928ad970, then 388 257: a frame in the shape's colour just inside the grey marks (works 8)

**289 289 289 289** (1 same act; labels: complete-shape-or-pattern, recolour-objects)

- 36fdfd69, then 460 55: the rectangle around red marks is filled in yellow (works 7)
- 32597951, then 460 168: the cells missing in a rectangle become green (works 8)

**208 208 208 208** (1 same rule; one label: copy-objects)

- 363442ee, then 32 257: the small pattern is stamped at each blue cell (works 8)
- 88a10436, then 280 257: the pattern is copied to the grey cell (works 8)

**42 42 126 126** (1 same rule; one label: cut-out)

- 5117e062, then 102 45: the shape with a marked cell cut out (works 3)
- 39a8645d, then 147 45: the most frequent small shape cut out (works 8)

**40 40 40 40** (1 same act; one label: complete-shape-or-pattern)

- 60b61512, then 289 132: the cells missing in yellow squares become orange (works 8)
- 3aa6fb7a, then 476 205: the corner missing in every L becomes blue (works 8)

**10 10 10 10** (1 different; one label: surround)

- b60334d2, then 10 64: grey cells become a small ring pattern (works 8)
- 3befdf3e, then 396 329: a square with a core grows a cross of its colours (works 8)

**49 49 49 49** (1 different; labels: draw-line, fill-enclosed)

- f35d900a, then 49 468: corners get rings in the other colour, grey dots between (works 5)
- 444801d8, then 111 257: insides filled in the dot's colour, spilling out of the opening (works 8)

**201 201 201 201** (1 different; labels: remove, scale)

- f25fbde4, then 201 408: the shape cut out and doubled (works 7)
- 46f33fce, then 201 447: the sparse grid is condensed and enlarged (works 8)

**192 213 213 213** (1 same rule; one label: draw-line)

- ea786f4a, then 32 329: diagonals from the black centre (works 7)
- 623ea044, then 213 406: two diagonals through a cell (works 2)

**342 342 342 342** (1 different; labels: answer-by-count-or-property, combine-panels)

- 6773b310, then 286 64: blue where a panel holds two dots (works 0)
- ff28f65a, then 342 205: as many blue cells as there are red squares (works 1)

**293 293 293 293** (1 different; one label: move-objects)

- 6855a6e4, then 158 217: grey shapes outside slide into the gap between red brackets (works 8)
- f8a8fe49, then 293 217: grey shapes inside slide out of the red brackets (works 8)

**308 308 308 308** (1 different; one label: recolour-objects)

- d90796e8, then 90 90: green and red neighbours: one becomes light blue, one goes (works 0)
- 6c434453, then 314 478: 3x3 rings among shapes become red (works 8)

**175 175 175 175** (1 same rule; one label: tile-or-mirror)

- c9e6f938, then 175 127: the grid and its mirror image side by side (works 8)
- 6d0aefbc, then 175 426: the grid and its mirror image side by side (works 8)

**349 349 349 349** (1 same rule; one label: tile-or-mirror)

- 8be77c9e, then 349 218: the grid above its mirror image (works 8)
- 6fa7a44f, then 349 349: the grid above its mirror image (works 8)

**137 137 137 137** (1 different; one label: fill-enclosed)

- 7b6016b9, then 86 478: enclosed areas red, open ones green (works 0)
- 83302e8f, then 222 393: the closed cells of a lattice yellow, those with a gap green (works 5)

**499 499 499 499** (1 different; one label: draw-line)

- b527c5c6, then 111 343: red rays leave the T shapes (works 7)
- 855e0971, then 288 343: black cells become lines within their stripe (works 7)

**277 277 277 277** (1 different; labels: cut-out, draw-line)

- fcb5c309, then 102 408: the frame cut out, painted in the noise colour (works 7)
- 8731374e, then 277 408: lines through the dots inside a clean rectangle (works 8)

**366 366 366 366** (1 same rule; one label: tile-or-mirror)

- a416b8f3, then 366 45: the pattern twice side by side (works 3)
- 963e52fc, then 366 182: the pattern goes on to double width (works 8)

**356 356 356 356** (1 different; one label: move-objects)

- a48eeaf7, then 356 284: loose cells are pulled to the square (works 8)
- ae3edfdc, then 356 287: scattered cells are pulled to the centre of their colour (works 5)

**394 394 394 394** (1 different; one label: surround)

- dc1df850, then 483 64: red cells get a blue ring (works 8)
- b27ca6d3, then 483 168: two touching red cells get a green ring (works 8)

**48 48 48 48** (1 different; one label: recolour-objects)

- c9f8e694, then 280 43: grey cells take the colour at the start of their row (works 8)
- ddf7fa4f, then 280 257: grey rectangles take the colour of the dot inside or above (works 7)

**363 363 363 363** (1 same act; one label: combine-panels)

- ce4f8723, then 74 168: two panels; green where one or both are filled (works 8)
- dae9d2b5, then 74 322: two panels; pink where one or both are filled (works 7)

**496 496 496 496** (1 different; one label: draw-line)

- e8dc4411, then 212 329: the marked cell shoots a diagonal staircase (works 5)
- f15e1fac, then 389 329: light-blue columns shift one step at every red mark (works 0)

## Best setting without practice: neo_on_arc_rearc_s42

**198 198 198 198** (7 different, 2 same act, 1 same rule; one label: fill-enclosed)

- 44d8ac46, then 318 290: the insides of grey frames become red if square (works 8)
- 00d62c1b, then 427 448: what is enclosed becomes yellow (works 8)
- 7447852a, then 427 448: triangles between a zigzag, every third one yellow (works 0)
- e73095fd, then 427 448: enclosed areas become yellow (works 7)
- a5313dff, then 507 381: what a red frame encloses becomes blue (works 8)

**67 67 67 67** (6 different; labels: answer-by-count-or-property, combine-panels, cut-out, scale)

- 1190e5a7, then 24 44: as many cells as the lines cut fields (works 0)
- 5ad4f10b, then 24 44: a big blob pattern is shrunk to 3x3 in the noise colour (works 7)
- 7837ac64, then 24 44: 3x3 summary of the marked crossings of a lattice (works 5)
- 6ecd11f4, then 24 256: a big shape painted in the colours of the small key (works 8)

**226 226 226 226** (1 same act, 4 different, 1 same rule; one label: answer-by-count-or-property)

- b9b7f026, then 435 41: one cell: the colour of the rectangle with a hole (works 8)
- de1cd16c, then 435 41: one cell in the colour of the region with most dots (works 8)
- 44f52bb0, then 435 365: one cell: symmetric or not (works 5)
- 27a28665, then 435 381: one colour that names the shape (works 3)

**182 444 444 444** (4 same act, 2 same rule; one label: combine-panels)

- 6430c8c4, then 280 280: two panels; green where both are empty (works 8)
- f2829549, then 280 464: two panels; green where both are empty (grey bar) (works 8)
- 94f9d214, then 402 402: two panels; red where both are empty (other panel size) (works 8)
- fafffa47, then 402 402: two panels; red where both are empty (works 8)

**308 308 308 308** (2 same rule, 1 different; one label: tile-or-mirror)

- 007bbfb7, then 123 394: the pattern copied where the pattern is filled (works 5)
- cce03e0d, then 123 394: the pattern copied where the pattern has red (works 6)
- c3e719e8, then 490 394: the pattern copied where it has its commonest colour (works 7)

**151 151 151 151** (3 different; one label: copy-objects)

- 1e32b0e9, then 489 185: every panel gets the pattern of the full one (works 8)
- 6aa20dc0, then 489 185: the small pattern is rebuilt at enlarged marks (works 8)
- 36d67576, then 489 335: the decoration of one shape is copied to its likes (works 3)

**46 46 46 46** (1 same rule, 2 different; one label: draw-line)

- d43fd935, then 54 162: cells in line with the green square shoot to it (works 8)
- ded97339, then 54 334: light-blue cells in one row or column are joined (works 8)
- 2c608aff, then 54 379: coloured cells shoot to the big square (works 8)

**347 347 347 347** (1 same act, 2 different; labels: complete-shape-or-pattern, recolour-objects)

- 4612dd53, then 318 290: broken blue rectangles are completed in red (works 7)
- 32597951, then 417 464: the cells missing in a rectangle become green (works 8)
- 36fdfd69, then 427 448: the rectangle around red marks is filled in yellow (works 7)

**92 92 92 92** (1 same act, 2 different; one label: fill-enclosed)

- 3eda0437, then 207 298: the largest black rectangle in noise becomes pink (works 3)
- a8d7556c, then 318 290: 2x2 black squares in noise become red (works 6)
- 6cf79266, then 507 381: 3x3 black squares in noise become blue (works 8)

**159 159 159 159** (1 same act, 2 different; one label: surround)

- 913fb3ed, then 399 399: cells get a ring in a fixed colour of their own (works 1)
- 543a7ed5, then 474 280: frames get a green ring and a yellow inside (works 8)
- 4258a5f9, then 507 381: grey cells get a blue ring (works 8)

**320 320 320 320** (3 different; one label: cut-out)

- 72ca375d, then 24 44: the symmetric shape cut out (works 4)
- 48d8fb45, then 78 256: the shape with the marked cell cut out, without the mark (works 4)
- be94b721, then 314 44: the larger shape cut out (works 3)

**158 158 158 158** (1 same rule, 2 different; labels: answer-by-count-or-property, scale)

- 4be741c5, then 338 44: the colours of the stripes, in order (works 8)
- 780d0b14, then 338 44: each panel becomes one cell of its colour (works 8)
- 746b3537, then 338 256: repeated rows and columns taken together (works 8)

**70 70 70 70** (3 different; one label: draw-line)

- 5c0a986e, then 3 81: diagonals from the corners of red and blue squares (works 0)
- b8cdaf2b, then 3 185: diagonals from the base of the tower (works 8)
- ec883f72, then 3 390: diagonals from the corners of an opening (works 8)

**428 428 428 428** (3 different; one label: draw-line)

- 6d58a25d, then 54 334: cells inside the arrow's width shoot to its tip (works 8)
- 8d510a79, then 385 81: coloured cells shoot to the grey bar (works 3)
- d037b0a7, then 385 379: coloured cells shoot down (works 7)

**274 274 274 274** (2 different, 1 same act; one label: recolour-objects)

- 810b9b61, then 417 464: closed shapes become green (works 8)
- b2862040, then 429 212: shapes with holes become light blue (works 8)
- aedd82e4, then 507 381: the small shapes become blue (works 0)

**235 235 235 235** (3 different; labels: complete-shape-or-pattern, copy-objects, tile-or-mirror)

- 8eb1be9a, then 431 335: a row pattern repeated down the grid (works 2)
- c444b776, then 440 335: one panel's pattern copied to all panels (works 7)
- f25ffba3, then 440 335: a bottom pattern is mirrored to the top (works 1)

**139 139 139 139** (2 different, 1 same act; one label: recolour-objects)

- d406998b, then 417 464: every other grey cell becomes green (works 0)
- a5f85a15, then 427 448: every other diagonal line's cells become yellow (works 7)
- ce9e57f2, then 429 212: the lower half of red bars becomes light blue (works 8)

**178 178 178 178** (3 different; one label: combine-panels)

- cf98881b, then 285 335: three panels laid over one another (works 7)
- a68b268e, then 285 434: four panels laid over one another (works 2)
- e98196ab, then 489 335: two halves laid over one another (works 8)

**248 248 248 248** (1 different; one label: complete-shape-or-pattern)

- caa06a1f, then 248 434: the pattern goes on over the border colour (works 1)
- 05269061, then 431 335: a diagonal pattern is continued over the grid (works 2)

**122 122 122 122** (1 different; labels: answer-by-count-or-property, recolour-everything)

- 0d3d703e, then 148 403: every colour replaced by a fixed other one (works 0)
- a85d4709, then 238 238: row colours that name the column of the grey cell (works 0)

**441 441 441 441** (1 same rule; one label: complete-shape-or-pattern)

- 11852cab, then 254 81: a flower gets its missing outer cells (works 6)
- e40b9e2f, then 489 185: a pattern is completed to four-fold symmetry (works 6)

**84 84 84 84** (1 different; labels: rearrange, scale)

- 137eaa0f, then 24 256: pieces attached to grey centres joined in 3x3 (works 7)
- 2dc579da, then 50 286: the odd quadrant, cut out (works 8)

**284 284 284 284** (1 different; one label: draw-line)

- 178fcbfb, then 284 57: red cells become columns, green and blue ones rows (works 6)
- 1bfc4729, then 284 284: frames of two colours at two cells (works 8)

**19 19 19 19** (1 different; labels: complete-shape-or-pattern, draw-line)

- 1f876c06, then 3 379: cells of the same colour are joined by diagonals (works 7)
- d13f3404, then 94 19: marked cells continue along the diagonal (works 1)

**2 2 2 2** (1 different; one label: cut-out)

- 5bd6f4ac, then 2 430: the densest 3x3 piece cut out (works 4)
- 2013d3e2, then 338 256: one quarter of a symmetric pattern (works 0)

**304 304 304 304** (1 different; one label: draw-line)

- 23581191, then 470 290: a light-blue and an orange cell become crossing lines (works 0)
- bdad9b1f, then 470 448: two bars go on to the edges, yellow at the crossing (works 8)

**414 414 414 414** (1 different; one label: draw-line)

- 253bf280, then 417 464: light-blue cells are joined in green (works 8)
- d4a91cb9, then 427 448: red and light blue are joined by a yellow corner line (works 7)

**316 316 316 316** (1 different; one label: draw-line)

- 25d487eb, then 54 162: a line shoots from the tip through the shape (works 8)
- b527c5c6, then 54 379: red rays leave the T shapes (works 7)

**462 462 462 462** (1 different; one label: draw-line)

- d22278a0, then 332 335: nested corner lines around each coloured corner (works 5)
- 28e73c20, then 417 464: a green spiral is drawn (works 0)

**501 501 501 501** (1 different; labels: draw-line, surround)

- 2dd70a9a, then 469 238: red and green are joined by a green path around obstacles (works 7)
- 928ad970, then 469 379: a frame in the shape's colour just inside the grey marks (works 8)

**419 419 419 419** (1 different; one label: complete-shape-or-pattern)

- 73251a56, then 461 81: hidden patches of a mosaic are restored (works 4)
- 3345333e, then 461 390: a covering patch is removed and the shape completed by symmetry (works 8)

**460 460 460 460** (1 same rule; one label: copy-objects)

- 363442ee, then 431 185: the small pattern is stamped at each blue cell (works 8)
- 88a10436, then 489 185: the pattern is copied to the grey cell (works 8)

**263 263 263 263** (1 same act; one label: complete-shape-or-pattern)

- 60b61512, then 505 365: the cells missing in yellow squares become orange (works 8)
- 3aa6fb7a, then 507 381: the corner missing in every L becomes blue (works 8)

**116 116 116 116** (1 different; one label: surround)

- 3befdf3e, then 233 185: a square with a core grows a cross of its colours (works 8)
- b60334d2, then 452 371: grey cells become a small ring pattern (works 8)

**124 124 124 124** (1 different; one label: turn-whole)

- 3c9b0459, then 6 471: half turn (works 0)
- 67a3c6ac, then 124 124: mirrored left to right (works 8)

**481 481 481 481** (1 different; labels: remove, scale)

- 46f33fce, then 37 152: the sparse grid is condensed and enlarged (works 8)
- 469497ad, then 481 402: the grid is enlarged and red diagonals leave the square (works 4)

**186 186 186 186** (1 different; one label: complete-shape-or-pattern)

- 4c5c2cf0, then 440 81: a shape is mirrored around a marked centre (works 8)
- 4938f0c2, then 440 185: a corner pattern is mirrored around a centre (works 8)

**372 372 372 372** (1 different; labels: draw-line, fill-enclosed)

- aba27056, then 42 42: a cup is filled yellow and spills out in rays (works 8)
- 508bd3b6, then 417 464: a light-blue diagonal goes on and bounces off a wall, in green (works 8)

**411 411 411 411** (1 same act; one label: fill-enclosed)

- bb43febb, then 318 290: the inside of grey rectangles becomes red (works 8)
- 50cb2852, then 429 212: the inside of rectangles becomes light blue (works 8)

**68 68 68 68** (1 different; labels: complete-shape-or-pattern, copy-objects)

- b775ac94, then 261 379: a shape's missing mirror images are added (works 8)
- 57aa92db, then 261 390: the shape next to a key colour is copied at each key cell (works 2)

**82 82 82 82** (1 different; labels: move-objects, rearrange)

- 5daaa586, then 275 256: cells between coloured lines grow to the wall of their colour (works 7)
- a61ba2ce, then 351 340: four corner pieces put together as a ring (works 8)

**194 194 194 194** (1 different; one label: recolour-objects)

- 776ffc46, then 224 390: shapes like the framed one take its colour (works 7)
- 63613498, then 254 81: the shape that equals the framed one becomes grey (works 3)

**163 163 163 163** (1 different; one label: cut-out)

- a87f7484, then 78 44: the symmetric one of several tiles (works 7)
- 662c240a, then 78 256: the panel that is not symmetric (works 4)

**451 451 451 451** (1 different; labels: draw-line, surround)

- ecdecbb3, then 336 379: cells shoot to a line and get a ring there (works 8)
- 67a423a3, then 427 448: the crossing of two lines gets a yellow ring (works 8)

**38 38 38 38** (1 different; one label: recolour-objects)

- 6c434453, then 318 290: 3x3 rings among shapes become red (works 8)
- d90796e8, then 429 212: green and red neighbours: one becomes light blue, one goes (works 0)

**40 40 40 40** (1 different; labels: draw-line, move-objects)

- e48d4e1a, then 12 425: two crossing lines move by the number of grey cells (works 2)
- 6cdd2623, then 459 184: lines through the cells of the border colour, noise removed (works 8)

**449 449 449 402** (1 different; one label: recolour-objects)

- b230c067, then 402 402: bars become blue or red by whether their size is the common one (works 2)
- 6e82a1ae, then 452 238: grey shapes become green, red or blue by size (works 1)

**225 225 225 225** (1 different; labels: combine-panels, cut-out)

- 7c008303, then 396 430: a mask panel painted in the four key colours (works 8)
- 77fdfe62, then 502 340: the inside cut out and painted in the four corner colours (works 8)

**317 317 317 317** (1 different; one label: rearrange)

- 846bdb03, then 275 256: two shapes put between two coloured ends (works 8)
- 9aec4887, then 275 340: a shape is put into a frame and painted by its nearest side (works 8)

**95 95 95 95** (1 different; one label: scale)

- 90c28cc7, then 338 44: coloured regions, each one cell (works 7)
- 9f236235, then 338 256: each cell of a lattice becomes one cell (works 4)

**493 493 493 493** (1 different; one label: draw-line)

- 97999447, then 493 247: cells shoot right, their colour and grey in turn (works 2)
- 90f3ed37, then 507 381: short tails are lengthened in blue to match a pattern (works 7)

**167 167 167 167** (1 same act; one label: recolour-everything)

- 9565186b, then 247 247: the commonest colour stays, the rest becomes grey (works 8)
- b1948b0a, then 473 473: pink becomes red everywhere (works 0)

**262 262 262 262** (1 same rule; one label: tile-or-mirror)

- 963e52fc, then 262 262: the pattern goes on to double width (works 8)
- a416b8f3, then 387 422: the pattern twice side by side (works 7)

**1 1 1 1** (1 different; one label: draw-line)

- a699fb00, then 318 290: two cells in one row are joined in red (works 8)
- ef135b50, then 453 96: the space between two rectangles in a row becomes maroon (works 8)

**367 367 367 367** (1 different; labels: draw-line, fill-enclosed)

- af902bf9, then 318 290: the square between yellow corners becomes red (works 8)
- d6ad076f, then 429 212: two rectangles are joined by a light-blue bridge (works 8)

**276 276 276 276** (1 different; one label: surround)

- b27ca6d3, then 417 464: two touching red cells get a green ring (works 8)
- dc1df850, then 507 381: red cells get a blue ring (works 7)

**341 341 341 341** (1 different; labels: fill-enclosed, recolour-objects)

- c9f8e694, then 261 185: grey cells take the colour at the start of their row (works 8)
- b782dc8a, then 431 185: a maze filled with two alternating colours (works 5)

**413 413 413 413** (1 different; labels: complete-shape-or-pattern, draw-line)

- e179c5f4, then 431 257: two alternating columns, zigzag (works 1)
- bd4472b8, then 431 335: the row of colours is repeated downward as stripes (works 2)

**118 118 118 118** (1 different; one label: draw-line)

- e8dc4411, then 261 390: the marked cell shoots a diagonal staircase (works 5)
- f15e1fac, then 469 81: light-blue columns shift one step at every red mark (works 1)

**17 17 17 17** (1 same rule; one label: answer-by-count-or-property)

- f8ff0b80, then 338 44: the colours of the shapes, sorted by size (works 2)
- f8b3ba0a, then 338 256: the colours by how often they occur (works 5)

## Base setting with practice: neo_on_arc_base_spliced_off_s42

**46 46 46 46** (14 different, 1 same rule; one label: cut-out)

- 72ca375d, then 42 61: the symmetric shape cut out (works 0)
- a87f7484, then 42 439: the symmetric one of several tiles (works 1)
- be94b721, then 42 439: the larger shape cut out (works 1)
- 48d8fb45, then 135 439: the shape with the marked cell cut out, without the mark (works 0)
- 662c240a, then 135 439: the panel that is not symmetric (works 0)
- 5117e062, then 267 61: the shape with a marked cell cut out (works 0)

**208 208 208 208** (10 different; labels: complete-shape-or-pattern, draw-line)

- bd4472b8, then 202 510: the row of colours is repeated downward as stripes (works 2)
- f8c80d96, then 208 249: nested corners go on, black becomes grey (works 1)
- 539a4f51, then 208 460: nested corners go on in a bigger grid (works 0)
- 28e73c20, then 483 483: a green spiral is drawn (works 0)
- 5c2c9af4, then 503 510: nested frames around three cells (works 0)

**181 181 181 181** (10 different; one label: scale)

- 8a004b2b, then 181 488: the corner region cut out with the pattern enlarged in it (works 0)
- 49d1d64f, then 282 403: a border of copied edge cells (works 0)
- c59eb873, then 324 171: the grid enlarged by its number of colours (works 0)
- 6b9890af, then 442 439: a shape is enlarged to fit into the red frame (works 3)
- f25fbde4, then 478 488: the shape cut out and doubled (works 0)

**243 243 243 243** (8 different, 2 same rule; labels: answer-by-count-or-property, scale)

- 4be741c5, then 23 171: the colours of the stripes, in order (works 5)
- 5614dbcf, then 23 171: 3x3 blocks, each one cell; noise removed (works 1)
- 780d0b14, then 23 171: each panel becomes one cell of its colour (works 2)
- 90c28cc7, then 23 171: coloured regions, each one cell (works 0)
- 746b3537, then 23 486: repeated rows and columns taken together (works 3)

**464 464 464 464** (6 different; one label: move-objects)

- 3618c87e, then 269 494: blue cells and the grey ones under them change places (works 0)
- d687bc17, then 285 171: cells are pulled to the wall of their colour, others removed (works 0)
- 1a07d186, then 285 494: cells are pulled to the line of their colour, others removed (works 2)
- 4093f84a, then 394 461: loose cells pile up on the grey bar (works 0)

**86 86 86 86** (6 different; one label: copy-objects)

- 72322fa7, then 258 439: incomplete patterns are completed after the full one (works 0)
- 36d67576, then 310 439: the decoration of one shape is copied to its likes (works 0)
- 1e32b0e9, then 489 230: every panel gets the pattern of the full one (works 0)
- 3e980e27, then 489 439: the full pattern is completed at its fragments (works 0)

**29 29 29 29** (5 different, 1 same rule; one label: tile-or-mirror)

- 963e52fc, then 29 29: the pattern goes on to double width (works 1)
- 3af2c5a8, then 213 77: the pattern is mirrored around its centre (works 0)
- 6d0aefbc, then 231 77: the grid and its mirror image side by side (works 2)
- c9e6f938, then 231 77: the grid and its mirror image side by side (works 0)

**74 74 74 74** (3 different; one label: surround)

- 0ca9ddb6, then 47 333: red cells get yellow corners, blue ones orange sides (works 0)
- b60334d2, then 163 163: grey cells become a small ring pattern (works 0)
- 0962bcdd, then 289 439: every small flower grows outward (works 0)

**13 13 13 13** (3 different; labels: answer-by-count-or-property, cut-out)

- 2013d3e2, then 13 76: one quarter of a symmetric pattern (works 1)
- d10ecb37, then 13 439: the four corner colours of the pattern (works 0)
- 88a62173, then 135 439: the odd quadrant, cut out (works 0)

**106 106 106 106** (3 different; labels: combine-panels, cut-out)

- 3de23699, then 26 439: the shape between marks cut out in the marks' colour (works 3)
- 7c008303, then 26 439: a mask panel painted in the four key colours (works 0)
- 77fdfe62, then 135 439: the inside cut out and painted in the four corner colours (works 0)

**45 45 45 45** (3 different; one label: copy-objects)

- 57aa92db, then 182 77: the shape next to a key colour is copied at each key cell (works 0)
- 447fd412, then 182 488: a pattern of two colours is completed at scaled marks (works 0)
- 6aa20dc0, then 182 488: the small pattern is rebuilt at enlarged marks (works 0)

**360 360 360 360** (2 different, 1 same rule; labels: remove, scale)

- ac0a08a4, then 324 171: every cell doubled in size (works 0)
- b91ae062, then 324 171: the grid enlarged by its number of colours (works 0)
- 46f33fce, then 324 486: the sparse grid is condensed and enlarged (works 0)

**70 70 70 70** (2 different, 1 same rule; labels: complete-shape-or-pattern, tile-or-mirror)

- 8be77c9e, then 70 77: the grid above its mirror image (works 0)
- 53b68214, then 70 224: the pattern goes on to the bottom of a square (works 0)
- 6fa7a44f, then 431 77: the grid above its mirror image (works 0)

**121 121 121 121** (3 different; labels: combine-panels, cut-out, scale)

- 5ad4f10b, then 121 61: a big blob pattern is shrunk to 3x3 in the noise colour (works 0)
- 6ecd11f4, then 121 76: a big shape painted in the colours of the small key (works 0)
- 7837ac64, then 121 488: 3x3 summary of the marked crossings of a lattice (works 0)

**213 213 213 213** (3 different; labels: copy-objects, tile-or-mirror)

- 890034e9, then 182 77: a second place with the framed pattern gets a frame (works 1)
- 760b3cac, then 182 420: the light-blue pattern is copied to left or right (works 1)
- 67e8384a, then 213 250: the pattern and its mirror images, 2x2 (works 0)

**25 25 25 25** (3 different; one label: remove)

- 7e0986d6, then 394 171: noise cells are removed (works 6)
- 7f4411dc, then 394 171: lone cells are removed, blocks stay (works 4)
- e26a3af2, then 410 171: noise in stripes is removed (works 0)

**370 370 370 370** (3 different; one label: combine-panels)

- e98196ab, then 231 488: two halves laid over one another (works 2)
- a68b268e, then 370 228: four panels laid over one another (works 0)
- cf98881b, then 370 262: three panels laid over one another (works 0)

**164 164 164 164** (3 different; labels: draw-line, fill-enclosed)

- e179c5f4, then 132 117: two alternating columns, zigzag (works 0)
- db3e9e38, then 151 151: an orange line grows into a striped triangle (works 0)
- b782dc8a, then 202 510: a maze filled with two alternating colours (works 1)

**477 477 309 309** (1 different; labels: fill-enclosed, recolour-objects)

- 36fdfd69, then 309 97: the rectangle around red marks is filled in yellow (works 3)
- 00d62c1b, then 309 319: what is enclosed becomes yellow (works 3)

**85 85 85 85** (1 different; labels: complete-shape-or-pattern, copy-objects)

- 045e512c, then 455 510: the big shape is repeated in the direction of its marks (works 0)
- b775ac94, then 489 439: a shape's missing mirror images are added (works 0)

**132 132 132 132** (1 different; one label: complete-shape-or-pattern)

- caa06a1f, then 132 439: the pattern goes on over the border colour (works 0)
- 05269061, then 132 510: a diagonal pattern is continued over the grid (works 0)

**162 162 162 162** (1 different; one label: move-objects)

- 98cf29f8, then 162 415: one shape slides along its rod to the other (works 2)
- 05f2a901, then 183 183: the red shape slides to the light-blue one (works 1)

**4 4 4 4** (1 different; one label: answer-by-count-or-property)

- 09629e4f, then 4 368: the panel with fewest cells drawn at the size of the grid (works 0)
- 29623171, then 4 494: the panel with most dots filled, others emptied (works 3)

**92 92 92 92** (1 different; one label: draw-line)

- 8403a5d5, then 92 249: stripes from a cell to the edge, every other column, grey caps between (works 0)
- 0a938d79, then 202 510: two marks go on as stripes, repeated (works 1)

**462 462 462 462** (1 different; one label: tile-or-mirror)

- 10fcaaa3, then 151 187: 2x2 copies with light-blue cells between (works 0)
- f5b8619d, then 297 151: 2x2 copies with light-blue columns between (works 0)

**300 300 300 300** (1 different; labels: cut-out, tile-or-mirror)

- 1cf80156, then 210 439: the shape cut out (works 3)
- 28bf18c6, then 478 510: the shape cut out, twice side by side (works 0)

**267 267 267 267** (1 different; one label: cut-out)

- 23b5c85d, then 42 439: the square cut out (works 1)
- 1f85a75f, then 267 61: the one shape among noise cut out (works 5)

**43 43 43 43** (1 different; one label: draw-line)

- f1cefba8, then 43 96: bars go on through the frame to the edge (works 1)
- 23581191, then 288 257: a light-blue and an orange cell become crossing lines (works 0)

**186 186 186 186** (1 different; labels: move-objects, surround)

- 6a1e5592, then 109 163: grey shapes leave and red bumps are filled with blue (works 0)
- 31aa019c, then 410 257: the one cell of a unique colour stays, with a red frame (works 6)

**291 291 291 291** (1 different; labels: copy-objects, move-objects)

- 321b1fc6, then 62 439: light-blue blocks are replaced by the pattern (works 4)
- d89b689b, then 291 488: the four corner cells are moved into the square (works 5)

**321 321 321 321** (1 different; one label: complete-shape-or-pattern)

- 73251a56, then 166 498: hidden patches of a mosaic are restored (works 0)
- 3345333e, then 321 33: a covering patch is removed and the shape completed by symmetry (works 6)

**354 354 354 354** (1 different; one label: complete-shape-or-pattern)

- 3631a71a, then 310 77: hidden patches of a symmetric mosaic are restored (works 2)
- b8825c91, then 310 439: hidden patches of a symmetric mosaic are restored (works 4)

**278 278 278 278** (1 different; one label: cut-out)

- 3f7978a0, then 210 439: the region between four marks cut out (works 4)
- 7468f01a, then 210 498: the rectangle cut out and mirrored (works 0)

**405 405 405 405** (1 different; one label: draw-line)

- c1d99e64, then 139 288: empty rows and columns become red (works 4)
- 41e4d17e, then 376 502: pink rows and columns through the centres of frames (works 1)

**442 442 442 442** (1 different; one label: rearrange)

- 9aec4887, then 359 439: a shape is put into a frame and painted by its nearest side (works 1)
- 4290ef0e, then 413 439: nested frames of several shapes are put into one another (works 1)

**6 6 6 6** (1 same rule; one label: tile-or-mirror)

- 46442a0e, then 213 420: the pattern and its mirror images, 2x2 (works 0)
- 7fe24cdd, then 310 498: the pattern and its turns, 2x2 (works 0)

**301 301 301 301** (1 different; one label: complete-shape-or-pattern)

- 4c5c2cf0, then 202 439: a shape is mirrored around a marked centre (works 1)
- 4938f0c2, then 310 439: a corner pattern is mirrored around a centre (works 0)

**500 500 500 500** (1 different; labels: complete-shape-or-pattern, tile-or-mirror)

- d8c310e9, then 258 439: a row pattern is completed to the right (works 0)
- 496994bd, then 310 439: the rows at the top are mirrored to the bottom (works 0)

**79 79 79 79** (1 different; labels: draw-line, move-objects)

- 834ec97d, then 228 97: the shape moves down, yellow columns above it (works 1)
- 56dc2b01, then 424 187: the green shape moves to the red line, light-blue line behind it (works 0)

**246 246 246 246** (1 different; labels: move-objects, rearrange)

- 5daaa586, then 210 439: cells between coloured lines grow to the wall of their colour (works 0)
- a61ba2ce, then 210 510: four corner pieces put together as a ring (works 0)

**268 268 268 268** (1 different; labels: other, surround)

- 67a423a3, then 309 319: the crossing of two lines gets a yellow ring (works 1)
- e9614598, then 445 483: a green cross in the middle between two blue cells (works 5)

**238 238 238 238** (1 different; labels: answer-by-count-or-property, draw-line)

- 8731374e, then 42 439: lines through the dots inside a clean rectangle (works 1)
- d4469b4b, then 395 306: a grey sign that names the colour (works 0)

**149 130 130 130** (1 different; one label: draw-line)

- 8d510a79, then 182 488: coloured cells shoot to the grey bar (works 0)
- d037b0a7, then 202 488: coloured cells shoot down (works 1)

**453 453 453 453** (1 different; labels: complete-shape-or-pattern, draw-line)

- 8f2ea7aa, then 289 510: a small pattern is repeated along the diagonal (works 0)
- f15e1fac, then 479 230: light-blue columns shift one step at every red mark (works 0)

**17 387 387 387** (1 different; labels: complete-shape-or-pattern, tile-or-mirror)

- 9d9215db, then 202 439: corner marks are mirrored, blue dots between them (works 0)
- eb281b96, then 310 77: the rows are repeated downward (works 0)

**429 429 429 429** (1 different; one label: scale)

- 9f236235, then 121 420: each cell of a lattice becomes one cell (works 0)
- eb5a1d5d, then 429 171: nested rectangles, every layer one cell wide (works 1)

**189 189 189 189** (1 different; labels: move-objects, surround)

- a9f96cdd, then 138 138: the cell gives four fixed colours to its corners (works 0)
- a79310a0, then 189 257: the light-blue shape moves down and becomes red (works 0)

**313 313 313 313** (1 different; one label: draw-line)

- ecdecbb3, then 182 230: cells shoot to a line and get a ring there (works 0)
- f35d900a, then 249 249: corners get rings in the other colour, grey dots between (works 1)
