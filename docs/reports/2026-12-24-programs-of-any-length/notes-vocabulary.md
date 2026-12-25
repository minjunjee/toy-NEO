# Which single operations to practise alone

24 December 2026, 17:05 to 18:45 KST. CPU only, nothing trained, nothing outside this folder touched. [M] measured here, [R] read, [G] guess.
Only the 400 ARC-AGI-1 training tasks. The demonstrations (not the tests) of evaluation tasks were opened once, to check that none is in the bank.
Practice data come from our own operations (`ops.py`) on grids of training tasks. RE-ARC's hand-written programs were used to count, to check, and as stepping stones for the search; no label of a code comes from them.

## Answer

1. **Half of the training tasks are short lists with only a grid handed on.** 116 of 400 (29%) are one operation, 183 (46%) at most two, 208 (52%) at most three. Asked more strictly, that the list is also right on 18 of 20 new RE-ARC grids: 80, 112, 121 (30%). [M] The truth lies between the two; longer lists are mostly luck (section 1).
2. **The original input hardly matters.** Of the 169 tasks without a list, being allowed to read the input again at every step gave 2 more a list of up to three (6 of any length). None of them holds on new grids. [M] What is missing is operations, not memory. [G]
3. **Whole operations are shared little, their parts a lot.** Chosen on half of the solvable tasks, a vocabulary of whole operations writes 22% of the other half. With about as many codes for act, attribute, kind of thing, property and place apart, it writes 63%. [M] This is the strongest reason here for separate codes.
4. **The bank is built and tested:** 19 acts, 7,004 operations made of 209 parts, 0.5 ms a draw. Its operations alone write 159 tasks (40%), 99 of them (25%) also on new grids. [M]
5. **What must not reach the model:** names, which sequences share an operation or a part, and that a sequence is practice. Weakest form: a draw is one more small task, in the same format as every other. The choice of the operations stays a hint we give (section 4).

## 1. How many tasks are lists of 1, 2, 3 .. operations

An operation = act x attribute x selection, a selection = which things x where relative to them. Example, task ce22a75a: "paint the cells around the figure, corners included, blue; then paint the rarest colour's cells blue". `search.py` looks for the shortest list that turns every input of a task into its output, demonstrations and test.

| shortest list | tasks, right on all of the task's own pairs | tasks, also on 18 of 20 new RE-ARC grids | fits the demonstrations -> right on the unseen test pair, share of the lists |
|---|---|---|---|
| 1 | 116 | 80 | 93% |
| 2 | 67 | 32 | 75% |
| 3 | 25 | 9 | 61% |
| 4 | 12 | 1 | 38% (5 tasks) |
| 5, 6 | 11 | 0 | too few |

The last column is a separate run that saw the demonstrations only (`precision.py`). I count lists of up to three and drop the rest. RE-ARC's test is too strict: it also changes what the ARC task keeps fixed, such as the background.

**Curve over the size of the vocabulary** (lists of up to three, chosen greedily; tasks of 400, `curve.txt`) [M]:

| codes in the vocabulary | 10 | 20 | 50 | 100 | 150 | 200 | needed for all 208 |
|---|---|---|---|---|---|---|---|
| whole operations | 30 | 50 | 89 | 141 | 177 | 201 | 219 |
| whole, colours and directions not told apart | 38 | 62 | 117 | 167 | 200 | 208 | 169 |
| act, attribute, selection apart | 21 | 35 | 74 | 127 | 171 | 196 | 231 |
| all parts apart (act, attribute, kind, property, place) | 16 | 26 | 61 | 140 | 190 | 208 | 190 |
| whole operations, lists that also hold on new grids | 21 | 37 | 69 | 108 | 121 | | 129 |

There is no small vocabulary. After the first 50 codes, every further task costs about one more.

**What a grid cannot carry.** The 400 hand-written programs were cut at their own grids and run on with the grid in the place of the input (`written.py`) [M]:

| hand-written program | tasks | list of up to 3 with only a grid | found only with the input | not found |
|---|---|---|---|---|
| no grid in between, one big step | 165 | 97 | 0 | 68 |
| every cut needs the grid alone | 54 | 34 | 0 | 20 |
| something is lost, the input gives it back | 121 | 51 | 1 | 69 |
| something made in between is lost | 60 | 26 | 1 | 33 |

- 181 programs lose something at a cut: a selection in 109, the input itself in 101, a value (colour, number) in 92, a second grid in 57.
- For 77 of the 181 a list with only a grid exists all the same. So what a program carries is often a matter of how it was written.
- The two tasks that did need the input: 321b1fc6, c9f8e694. The class of every task: `tasks.json`.
- The 192 tasks without a believable list are the deep ones: median 28 statements against 10.5. Their programs use numbers and counts in 77% (36% in the others), something worked out for each thing in 68% (33%), two things compared or joined in 27% (9%).

## 2. How much is shared

One list a task, chosen so that the codes are shared as much as the greedy choice manages. All 231 tasks with a list [M]:

| | codes used | used by 3 tasks or more | tasks made only of those, of 400 | chosen on half, writes of the other half |
|---|---|---|---|---|
| whole operations | 300 | 28 | 50 (12.5%) | 22% |
| whole, colours and directions not told apart | 213 | 38 | 89 (22%) | 37% |
| act, attribute, selection apart | 293 | 73 | 77 (19%) | 38% |
| all parts apart | 212 | 118 | 141 (35%) | 63% |

- Most used: the act "paint" (131 tasks), "own colour" (43), "cut out" (22), the things "touching by side or corner" (116).
- Three codes are not enough. The gain comes from splitting the selection into kind, property and place.
- With the strict lists the same order holds: 20, 32, 29, 43%.
- The hand-written steps as they stand are shared far less: 11 of 463 in three tasks, 18 tasks (4.5%) made only of those.

## 3. The bank

`bank.py` (needs `ops.py`, `kinds.py`; `fast.so` is optional, compiled from `fast.c`). `Bank().draw(seed)` gives 1 to 3 shown pairs and an asked pair, on grids of different tasks. `after(grid, seed)` puts an operation behind a given grid, such as a task's answer. `chain(grid, seed, steps)` gives several with every grid in between.

| act | attributes | selections | pairs that tell it |
|---|---|---|---|
| colour a selection | 10 colours, commonest, rarest | things by size, side, rim, box, hole, odd shape; gaps; lines; a colour | 21% |
| colour a place beside, in or around things | colour, own | holes, outline, box, rest of the box, frame, centre | 32% |
| draw a line from or between things | colour, own; way | a colour, all, largest, smallest | 34% |
| take away / keep only a selection | | as the first | 8 / 16% |
| cut out a selection | whole, alone, inside, one of several | as the first | 33% |
| move a selection | 4 ways; 1, 2, own size, till it hits, to the rim | things, a colour, all | 44% |
| pull all to one thing | | the thing | 48% |
| copy a thing | way; once, on and on; onto the markers | thing | 54% |
| turn the grid / turn a thing in place | 7 turns | - / things | 69 / 56% |
| exchange two colours | 45 pairs, commonest with rarest | | 23% |
| make symmetric / continue a pattern | mirror, turn, period; which colour hides it | | 40 / 9% |
| enlarge, repeat, surround / join with a turned copy | how often; side and turn | | 95 / 76% |
| shrink / take one panel / lay panels over each other | what goes; which panel; and, or, not, colour | | 67 / 27 / 57% |

**When a pair counts.** Every other operation of the bank that explains a shown pair must give the same answer on the asked grid. The last column is how often a random draw passes: on average 42% over the acts, so without the rule more than half of the draws would ask what the pair does not tell. The rule knows only the operations of the bank as other explanations.

Tests (`test_bank.py`, `test_dsl.py`) [M]:
- Same seed, same draw, also in a new process. 0.5 ms a draw, 0.9 ms behind a given grid, 3 ms for a chain of four. 0.4 s and 46 MB to open.
- 40 draws worked out again without the table: no shown pair had an explanation with another answer.
- 261 operations also written in RE-ARC's own language: 453,582 comparisons on 1,738 grids, no difference.
- 294 of 300 draws seen turned and recoloured are draws of the bank again. The 6 others hang on the order in which things are copied or pulled, or on a diagonal in grids that are not square.
- Grids of 328 tasks, no evaluation task. 13 of the 1,738 grids happen to equal a demonstration grid of one.

**Kept back for a test.** One kind in eight of those that join a selection with something (1,011 operations) comes only with `draw(seed, kept=True)`. Each part is practised, this joining never. That is the test of whether the parts became codes. Whole kinds are kept back, because training shows every sequence turned and recoloured.

## 4. What of this is supervision

| the bank could tell | needed? | weakest form |
|---|---|---|
| names of act, attribute, selection | no | never leave `record()`, which is for measuring |
| two sequences use the same operation or part | no | no loss, batch or negative built on it |
| this sequence is practice | no | no flag, same format and loss as a task |
| these pairs belong together | yes | an ARC task tells the same |
| this is ONE operation, the cut | it is the point of the bank | only by being a small task; never say how many operations a sequence holds |
| the grid in between (`chain`) | not for the programmer | ask each step as its own question. When a pair shows two operations glued together, show only its first and last grid |
| which operations exist, and how often | yes, this is the real hint | see below |

The choice of operations is the large gift, and no format removes it. Three ways to make it smaller, weakest last [G]:
1. Choose by search on ARC's own pairs, not from hand-written programs. This is nearly so already: for 204 of the 208 tasks a shortest list came out of the search alone [M]. The language is still ours.
2. Practise far more than ARC needs, useless operations too, so that being in the bank says nothing.
3. Use the bank only at the start. Then fill it with operations the model itself found to be shared.

A control is due: the same number of draws from operations that no training task uses. If score and sharing rise as much, it is the practice that helps and not our list. [G, not run]

## Limits and failures

- Beyond length 1 the search is not complete: it tried the 1,500 closest first grids, a median of 13% of all. The counts for 2 and 3 are too low, by how much is unknown.
- The language is mine, and I added operations once after looking at training tasks that were not solved. On new tasks it covers less. The half-and-half count tests the choice from the language, not the language.
- The bank was picked with all 400 training tasks in view, so its 40% is not a forecast for the evaluation tasks.
- Greedy choices are not the best ones; sharing is a lower bound.
- `search.py` counts the background as black or as the commonest colour, one choice a task. The bank knows only the commonest.
- The first run with the input readable crashed after 113 of its jobs; it was repaired and run again in full.
- Whether practising this bank changes codes or score is not tested. No model was trained.
