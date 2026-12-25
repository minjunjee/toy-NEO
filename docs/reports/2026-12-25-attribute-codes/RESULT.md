# Result: a code for the attribute, beside the code for the act

25 December, 04:23. All 39 runs finished and measured, none void. Marks: `MARKS.md`, fixed before any held out question. Full tables: `runs/verdict.md`. "Measured" unless marked otherwise.

## Answer

**No. A separate attribute code does not make "left" work with an act that never met it.**

- The code itself comes out as wished. In arm C, which is TOLD which known rules share a value or an act, a value has almost always one code, used by all its acts. For known pairs of act and value, both codes can be
  taken from other rules and 100% of the drawings are right.
- For a NEW pair of act and direction the same two codes give 14% (8, 24, 10 by seed). Finding codes from 3 pairs gives 23%, and 19% in B, where nothing presses the codes to be shared.
- Colours look good (83% in C, 84% in E), but because of a wire I built in: a code can point at the colour to write. Without that wire C gets 32%. With separate keys for selection and act (E0) a colour known only
  from a selection gets 0%.
- **What the user already has does it:** the old single code, with known codes tried on the turned, flipped or recoloured grid, gets 94% on new directions and 97% on new colours, with nothing told.

## Table

Whole output grids right on new inputs, %, weights frozen: **mean** (seed 0, 1, 2). Held out pairs of act and value only.
FIND = codes chosen from 3 example pairs, nothing fitted. PUT TOGETHER = the act code and the attribute code picked by name. In views = FIND, where known codes may also be tried on the turned, flipped or recoloured grid.
Swaps of known pairs = both codes from other rules, the changed objects given.

| arm | known rules | directions: FIND | PUT TOGETHER | in views | colours: FIND | PUT TOGETHER | in views | swaps of known pairs, directions |
|---|---|---|---|---|---|---|---|---|
| *Claim 1: value known from another act (8 directions, 4 colours a seed)* | | | | | | | | |
| A, one whole code | **98** (99, 97, 99) | **0** (0, 0, 0) | - | **94** (97, 91, 95) | **0** (0, 0, 0) | - | **97** (97, 98, 96) | - |
| A_told, one whole code, told | **97** (97, 98, 96) | **14** (13, 12, 18) | - | **93** (93, 92, 93) | **24** (25, 0, 48) | - | **94** (92, 96, 94) | - |
| B, act + attribute | **98** (98, 98, 97) | **19** (20, 21, 16) | **0** (0, 0, 0) | **92** (93, 91, 94) | **76** (36, 97, 95) | **56** (0, 97, 70) | **96** (96, 97, 96) | **3** (3, 0, 6) |
| **C, act + attribute, told** | **98** (97, 99, 98) | **23** (18, 25, 24) | **14** (8, 24, 10) | **94** (95, 93, 94) | **83** (55, 99, 96) | **74** (27, 99, 96) | **95** (92, 99, 95) | **100** (100, 100, 100) |
| C_plain, C without the colour wire | **100** (100, 99, 100) | **17** (17, 18, 16) | **11** (5, 14, 15) | **95** (97, 95, 95) | **32** (0, 49, 48) | **32** (0, 49, 48) | **98** (98, 98, 97) | **100** (100, 100, 100) |
| D, searches its partners | **96** (98, 98, 92) | **9** (10, 8, 8) | **0** (0, 0, 0) | **92** (96, 94, 88) | **44** (0, 63, 68) | **44** (0, 63, 68) | **93** (94, 99, 88) | **0** (0, 0, 0) |
| C_valueonly, told the values only | **99** (99, 98, 99) | **10** (16, 2, 13) | **4** (12, 0, 0) | **95** (97, 93, 95) | **66** (0, 98, 98) | **66** (0, 98, 98) | **98** (98, 98, 98) | **22** (21, 22, 24) |
| B_plain, B without the wire | **98** (99, 98, 98) | **16** (10, 14, 23) | **0** (1, 0, 0) | **94** (96, 93, 95) | **0** (0, 0, 0) | **0** (0, 0, 0) | **98** (98, 100, 97) | **3** (4, 4, 0) |
| *Claim 2: value known from a selection only (7 directions, 4 colours a seed)* | | | | | | | | |
| A, one whole code | **99** (98, 99, 99) | **0** (0, 0, 0) | - | **94** (91, 98, 93) | **0** (0, 0, 0) | - | **95** (92, 98, 95) | - |
| **E, attributes shared with the selection, told** | **98** (97, 99, 98) | **3** (8, 1, 2) | **0** (0, 0, 1) | **90** (89, 93, 88) | **84** (68, 95, 89) | **70** (68, 95, 47) | **91** (90, 95, 89) | **100** (100, 100, 100) |
| E0, E with separate keys | **99** (99, 99, 99) | **2** (3, 0, 3) | **0** (0, 0, 0) | **92** (90, 94, 91) | **0** (0, 0, 0) | **0** (0, 0, 0) | **93** (94, 94, 91) | **100** (100, 100, 100) |
| E_alone, E, nothing told | **98** (97, 99, 97) | **7** (2, 19, 2) | **0** (0, 0, 0) | **90** (88, 93, 90) | **21** (0, 49, 15) | **16** (0, 49, 0) | **90** (91, 97, 83) | **3** (0, 7, 0) |
| *Thin table: left and down known from one act each (12 directions, 4 colours a seed; no mark)* | | | | | | | | |
| **C, act + attribute, told** | **98** (98, 98, 98) | **3** (6, 3, 1) | **2** (5, 1, 1) | **95** (95, 96, 94) | **93** (89, 94, 96) | **93** (89, 94, 96) | **92** (86, 94, 96) | **100** (100, 100, 100) |

## By the marks fixed in advance

No arm passed.

| | directions | colours |
|---|---|---|
| Claim 1, value known from another act (C) | **REFUTED** (put together under 20% in two seeds: 8 and 10; the third 24) | PARTIAL, some of it (seed 0: 55%) |
| Claim 2, value known from a selection only (E) | **REFUTED** (0, 0, 1) | PARTIAL, some of it (seed 0 found 68%, seed 2 put together 47%) |
| Without the colour wire (C_plain) | REFUTED (5, 14, 15) | not shown |
| Separate keys (E0) | REFUTED (0, 0, 0) | REFUTED (0, 0, 0) |
| Partners searched, not told (D) | no verdict, the pressure failed in all seeds (known swaps 0%) | PARTIAL, some of it (seed 0 does not count) |
| Told the values only (C_valueonly) | no verdict, the pressure failed in all seeds (22%) | not shown (passes in the two seeds that count) |

B, B_plain and E_alone also come out as "refuted" on directions, but there nothing asks a value to become one code, so that says nothing against the idea.
Even if C had passed on colours, it would have been "works, but": B is 7 points below it, and A with a fitted vector 13 points above.

## What surprised me

1. **Perfect swaps on known pairs, failure on new ones.** For directions in C, 16 of 24 held out pairs (counted by seed) are under 5% and only 3 reach 50%. So "one code per value, and it can be swapped" does not mean
   that the network has learnt what the value means. My reading: it learnt the table of 44 known pairs, not a rule for filling it.
2. **It does not make a near miss, it breaks.** Of C's drawings for new directions 48% are nothing any part of this world makes, 28% are some unrelated part (often the object is erased), 6% are the right act with a wrong
   value, 15% are right (`code/explain.py`, written after the first result, used by no mark).
3. **Fewer acts that know the value make it worse.** Left and down are known from 4 other acts (26% found). With only one such act (thin table) it is 3%. ("Copy up", known from 6 acts, gets 1%, but that is one pair.)
4. Two directions do work in C: move 2 left (93% found) and extend down (64%). Slide, copy, keep and move 3 get 0 to 11%.
5. **Without the wire paint works in two of three seeds and border never.** So even for colours the code alone does not carry over reliably.
6. Telling the single code the same things (A_told, sums of codes) does not help either: 14% and 24%. I had guessed 40 to 60% for directions.
7. The second review's 98.9% for code arithmetic on colours came from known pairs of a half trained model. On held out colours it is 0, 78 and 0%.
8. The hole that DESIGN describes is real: told the values only, the network uses 30 to 32 act codes instead of 18, hides the value in them, and swaps fail (22%).

My guesses before the runs: right on B, D, E0, the thin table and "views are not beaten". Wrong on A_told. "C and E pass for colours" was half right: high means, but one weak seed each.

## What it means for the idea

- As a way to WRITE codes it is sound: about 18 acts + 27 attributes instead of 62 whole codes, known rules as good as before (98% against 98%), and the parts are really shared. That needs the partner lists.
- As a way to REACH new combinations it fails here for directions. Practice in other views does reach them. So I would not expect an attribute code in NEO to add new combinations by itself (a guess).
- If it is tried again: let training contain turned and recoloured copies, and ask whether the separate code then needs fewer known pairs. That was not tested.

## Limits

- **Nothing here predicts ARC accuracy.** A rule has one selection and one act, so "which colour goes where", NEO's main mistake, was not asked. ARC gives no partner lists.
- Views are helped by this world: every direction and colour is a turn or a recolouring of another one.
- Colours have only two acts, and 44 known pairs are a small table. A larger table of acts and values might force a real rule. Not tested.
- One size of network, one schedule, three seeds. The refutation of claim 1 rests on 8 directions a seed; seed 1 (24%) was above the 20% line, but far below the 70% needed to pass.
- C and E are told more than was asked for (shared acts as well). C_valueonly shows that the values alone are not enough.

## How it ran

- Speed: 22 minutes a run of 20,000 updates at first, up to 47 minutes at night, when other jobs shared the card. 12 hours in all, two runs at a time, about 10.4 GiB. Questions took 1.6 to 12 minutes a run.
- Every run started with at least 25 GiB free on GPU 2. During runs other jobs pushed the free memory down to about 23 GiB for a while. None of my processes is left.
- A and C, seed 0, were started before the new marks were written. Only their known rules had been seen then. A seed 0 was asked by hand with the same script, all others by the queue.
- MARKS.md, verdict.py, probe.py, parts.py and train.py still have the hashes of `runs/marks.sha256`, taken before the first held out question.
- Not followed from the reviews, with reasons: DESIGN.md, section 10 (partners from our own copies; two codes a step inside NEO; fewer known rules).
