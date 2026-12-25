# A code for the attribute, beside the code for the act

24 December. Second version, after two reviews (`review_code.md`, `review_argument.md`) and before any trained model was asked for a held out pair. Section 10 says what the reviews changed and what
I did not follow. The version that was reviewed is in `code_as_reviewed/`. Marks: `MARKS.md`. "Measured" = I ran it.
(The text below was not changed after the first held out question, 24 December 16:43 KST. Results: `RESULT.md`.)

## 0. In short

- A "what" becomes an act code plus an attribute code: paint + 7, push + left. Question: does a value known from one act work with an act it never met?
- All arms have one and the same pair of networks. Only the source of the code's two halves differs, and what presses on them. C and E are TOLD which known rules share a value or an act.
- 20 pairs of act and value are held out whose value is known from another act, 19 whose value is known from a selection only (old report: 11 parts, 8 of them such pairs).
- Early checks (a third to half of the length, known rules only): with the pressure of C and E one value has exactly one attribute code, used by all its acts. Without it (B) two rules with the same value and another act share a code in 20%. The search of D does not get there either (35%). No trained model has been asked for a held out pair.
- 39 runs. First A, B, C, E, then the arms that say what a pass means (A_told, C_plain, E0, E_alone), then D, C_valueonly, B_plain and the thin table.

## 1. World and pairs

The world, its 71 whats, 26 wheres and pair generator are the old ones, unchanged. 512 known rules, 2,048 pairs each, 20,000 updates of 512 grids, three seeds: as before. The rules are the first 512 of the old report's own order that contain nothing held out.

The analyst's names (`code/parts.py`): paint and border take a colour; move 1, move 2, move 3, slide, extend, copy, keep and turn take a side (move 1 and 2 also the four diagonals). A turn is named by where the top ends: 90 = right, 180 = down, 270 = left. Only my convention makes "turn" share a value with "push", so it is shown apart. The other 14 whats (knight moves, flips, erase, ...) have no attribute.

| | split "acts" | split "selections" |
|---|---|---|
| question | value known from another act | value known from a selection only |
| old parts, always held out | 11 whats (8 are pairs of act and value), 4 wheres | the same |
| new, a seed | paint a, border b (selecting a and b is held out too), 3 of 6 acts with "down" | paint and border in two colours, 6 acts with "up" |
| pairs judged, a seed | 13 (8 old, 5 new) | 11 (1 old, 10 new) |
| judged apart | 8 directions, 4 colours; turn (1) shown | 7 directions, 4 colours |
| different pairs, 3 seeds | 20 (7 known from acts and selections, 13 from acts only) | 19 |
| arms | A, A_told, B, B_plain, C, C_plain, C_valueonly, D | A, E, E0, E_alone (B, C, D have no code for such a value) |

"Down" is the side for "acts only" because selecting the bottommost was already held out. "Up" is the one for "selection only": all its acts are out, "topmost" stays. The diagonals keep an "up" part ("move up left"), which I cannot avoid.
Each held out pair is asked with 4 known wheres, 3 draws of 3 pairs, 128 new inputs. An input counts only if no other of the 71 whats gives the same output, so luck gives 0. An answerer who knows all parts gets 98.7 to 99.2% from 3 pairs (measured). The old report's 22 rules are asked as they were and shown apart.

**Thin table (C only, shown, no mark).** As "acts", but left and down are each known from ONE act (move 1 and slide; extend and move 3; copy and keep, by seed). 12 pairs of left and down a seed. "Copy"
(two seeds) and "turn" are then known with "right" alone, so nothing can tell their act from their value.

Leaks, checked by running the generator (`check_split.py`, `runs/check_split.txt`):
- No held out part is in any of the 6 x 512 rules. The training files are the generator's output, and the training loop only reads rows of them: no turned, mirrored or recoloured copy is made. If it were, copies would bring in every held out side and colour pair, so views must stay off.
- **Found and fixed:** "turn a two-cell object by 90" IS "turn it by 270", and so is its transpose. The old report's known sets had 1 to 3 such rules. Four rules (cells_2 and smallest, each with rot90 and transpose) are taken out.
- What stays: 3 to 4% of the single training pairs could also be read as a held out part (up 3 and "push up" when the object is 3 from the wall). The most for one rule is 72%. All arms see the same ones, and inputs of this kind are not asked.

## 2. Arms

The networks are the old selector and executor. A code has 64 numbers, 32 for the act and 32 for the attribute, in every arm.

| arm | where code | what code | pressure | parameters |
|---|---|---|---|---|
| A | one | one of 64 numbers | none | 6,385,612 |
| B | one | act + attribute | none | 6,383,564 |
| C | one | act + attribute | lent, partners told | 6,383,564 |
| D | one | act + attribute | lent, partners found | 6,383,564 |
| E | selecting act + attribute | act + attribute from the SAME table | as C, also between acts and selections | 6,382,540 |
| A_told | one | one of 64 numbers | sums of whole codes, told what C is told | as A |
| E_alone | as E | as E | none | as E |
| E0 | as E | as E | as E, but the two networks read the attribute with keys of their own | 6,383,500 |

**How an attribute is read.** The act half sets the layers, as the whole code did. The attribute half is only MATCHED: with the colour, row and column of each cell, and in the executor it can point at the colour to write. Selector and executor match with the same keys.
This is needed for claim 2. With two networks and a shared table alone, the executor never meets the vector of a colour that was only ever selected, so it cannot know what it means. E0 tests exactly that; I expect about 0.
It is a hint about structure (an attribute is a colour or a place; background is not one). All arms get it, A too. For colours this is a wire: a vector made from the colour's key alone, in place of the learnt code, already paints and borders 100% right (measured by the second review on known rules). So C and B also run
without it (`C_plain`, `B_plain`), and colours are judged apart from directions.

**A_told: the same information without a separate code.** In 5/9 of the rows, the share in which C lends anything, the what code of "paint 3" is code(paint 5) + code(border 3) - code(border 5), three
other known rules from the same partner lists. From 3 pairs it may try its known codes and one such sum for every pair of act and value it can add up (about 100 codes in all).
C_plain and B_plain are C and B with the old way of reading; C_valueonly lends the attribute alone.

**Codebook, not free vectors.** For the first 40% every rule has free vectors, as before. Then vectors that lie together become one entry, their mean, and rules read the entry. Two groups stay apart only if they are further apart than the training noise is long. At most 32 acts, 32 attributes, 32 wheres, 64 whats (A). The books are made anew every 250 updates until 80% and then fixed. On the three old models this rule finds 60, 61 and 61 entries for their 60 whats, with 99.7% of the rules on their what's main entry (measured).

## 3. The pressure, and what it tells

**C.** In a third of the rows the attribute code is read from another known rule with the same value and another act.

**A hole in that alone.** The act code can hold the whole "paint 7" and the attribute be ignored; the loss is then zero. So in a third of the rows, drawn apart, the ACT code is read from another rule with the same act and another value. An act code that holds a value is then wrong. This is more than was asked for and tells more. `C_valueonly` leaves it out.

**What C is told:** for 365 to 392 of the 512 rules, which others share their value with another act; for 398 to 415, which others share their act with another value. That amounts to unnamed group labels: 12 or 13 of the 14 to 17 values and all 10 acts that take one. It is not told names, how many there are, that a held out value belongs with the others, or anything about held out pairs. A colour known from one act only is not told at all.
**E** is told this also between acts and selections (14 or 15 values), and which selections are the same act ("of a colour", "outermost").

**D** is told nothing. From the first book on, every 500 updates, each rule tries on 8 of its own training pairs every attribute entry beside its act, and every act entry beside its attribute. The best one from a rule of another act lends as in C. If one explains the pairs better than the rule's own, rarity priced in, the rule keeps it. The cost is no obstacle: about 5 seconds a search, 17 searches.
It is feasible but I do not expect it to work. What happened on known rules:
1. Lending simply the best: 17% of the lenders shared the value, and the batch accuracy, lent rows in it, fell from 87 to 74%.
2. Lending only what is right on half of the pairs: 12%. The hole again: where the act holds everything, any attribute works.
3. Now a lender needs 7 of 8 right while a typical entry has under a quarter. Known rules are kept. But after 10,000 updates the attribute is no more one code than in B (table below), and the search has squeezed it into 11 entries.
The reason, as I read it: 55 whats can be numbered by ANY table of acts times attributes, and a small arbitrary table explains the pairs as well as the true one. Few codes and right answers do not single out the true split. So D runs last, and a failure of D speaks about this search, not about every way to learn without being told.

## 4. Questions and controls

- FIND: 3 pairs, weights frozen, all known codes tried, nothing fitted.
- PUT TOGETHER: the analyst takes the act code and the attribute code by name from OTHER rules. Can the executor do it at all?
- IN VIEWS (every arm, held out pairs only): FIND, and where no known code has the 3 pairs right, the known codes on the grid turned, flipped or with two colours swapped. The old model gets
  97.5% this way on the 8 old pairs, with nothing told (read from its `views.json`). **This, not A's FIND, is what the user already has.**
- Which act entry and which attribute entry FIND chose, draw by draw.
- Controls: every wrong value of the same kind; every wrong act; attribute left out (zeros).
- For A: FIND is near 0 by construction. A new vector fitted to the 3 pairs, and code arithmetic by name (border 7 - border 3 + paint 3), are the stronger comparisons beside views and A_told.
- What a separate code could give that views do not: fewer codes to keep (about 45 entries against 62) and fewer tries (about 500 what codes against 62 x 44 = 2,700). Both are reported.
  It could also serve a value that no turn or colour swap of the grid can stand for. This world has none, so that is not tested.
- E also the other way round: selecting a colour known from acts only. No mark on it.

## 5. Marks

In `MARKS.md`. Directions and colours are judged apart, directions first. A pass needs FIND 70%, three quarters of the pairs at 50%, PUT TOGETHER 50% and the value's own attribute entry in 80% of the
right draws, in all three seeds. It is a plain PASS only if C is not more than 5 points below A in views and at least 20 above a fitted vector, arithmetic, A_told and B, and for colours only if C_plain finds
them too. Refuted: PUT TOGETHER under 20% in two seeds that count. `code/verdict.py` applies the marks and is tested on 31 made-up cases, among them all those the reviews found judged wrongly.

## 6. Early checks

Seed 3, which no verdict uses. The real schedule, stopped early. Known rules only.

| arm | updates | books from | known rules right | entries | same value, other act: same code | swap | wrong attribute | attribute left out |
|---|---|---|---|---|---|---|---|---|
| A | 7,500 | 25% | 95.0 | 62 whats for 55 | | | | |
| B | 7,500 | 25% | 94.0 | 32 acts, 28 attributes | 20 | 30.1 | 1.4 | 2.9 |
| C | 7,500 | 25% | 93.7 | 17, 25 | 100 | 97.9 | 1.0 | 3.7 |
| C | 10,000 | 40% | 95.4 | 19, 26 | 100 | 97.8 | 1.1 | 5.5 |
| D | 10,000 | 25% | 95.2 | 22, 11 | 35 | 22.8 | 2.7 | 5.5 |
| E | 7,500 | 25% | 91.6 | 18, 25 | 100 | 98.2 | 1.3 | 9.4 |
| E | 10,000 | 40% | 95.9 | 20, 28 | 100 | 98.1 | 1.3 | 7.5 |

"Swap" = on known pairs, the act code and the attribute code both taken from other rules, the changed objects given. It is the measure behind "pressure failed" (mark 80). C was trained on such swaps, so its 98% shows that the pressure works and nothing about new pairs.
The books were first made at 25%. Selections were then still merged in E (5 entries), so all arms now start at 40%. This was chosen on known rules only.

## 7. What I expect (guesses, for the record)

C passes for colours; directions less sure, since slide, keep and turn are each known with two sides only. B and D fail on directions; B passes colours by the wire alone. E passes claim 2 for colours and fails for "up": the executor has to use a side it never got, and the old report's 3% on mirrored acts says that networks do not do that by themselves. Then claim 2 ends as "colours only", and E0 fails there too.
Added after the reviews: A in views gets over 90% and is not beaten by C, so claim 1 would end as "works, but views do it better" even if all goes well. A_told finds colours, and directions at 40 to 60%. C_plain
finds colours less well than C. The thin table gives well under half of C's directions.

## 8. What it cannot say

- Colours have only two acts here, so "known from another act" is one act for a colour.
- 13 pairs a seed tell 50% from 20%, not from 40%.
- **Nothing about ARC accuracy.** ARC training in all views leaves hardly any value unpractised, ARC has no partner lists, and a rule here has one selection and one act, so "which colour goes where", NEO's
  main mistake (57% of its wrong cells of a new colour hold another new colour of the same answer), cannot be asked here.
- C and E show what happens if the split is known. That codes find the split by themselves is only asked of B and D.
- The world is built as act times value, which favours B to E. An attribute read off the grid ("the colour of the largest") is not tested.
- C and E get information that ARC does not give. For ARC it would have to come from operations that we add ourselves. Only D speaks for learning without it.

## 9. Files and running

`run_all.sh` puts the 39 runs into a list and starts two workers (`work.sh`), 10.6 GiB in all; each run waits for 25 GiB free. `runs/verdict.md` is written anew after every run and names the runs that are missing.
`code/`: parts.py (names, holdout, partners, sums), make_data.py, check_split.py, model.py, check_model.py, train.py, check_lenders.py, probe.py, check_probe.py, verdict.py; `code/rules/` = unchanged copies of the old
scripts. Data 2.0 GB, 26 MB a run.

## 10. What the reviews changed

Followed
- Probe: chunks of 2,048 without and 512 with gradient, so the fitting fits into 4.75 GiB. Missing runs are named in the verdict. The verdict is written after every run.
- All judging by kind of pair; turn is out of the mean. "Refuted" by kind. The order of the tests is written into the marks: void and pressure failed come before a pass, and single seeds are left out, not whole arms.
- New comparisons: views for every arm, A_told, E_alone, B_plain; C_plain and E0 now decide something and run before D. The chosen entries are saved and count for the pass.
- Old marks 2 (wrong attribute at most 5%) and 3 (20 above A's FIND) are gone, because they could not fail. The wrong attribute is still shown.
- C and E are called "told" everywhere. FIND is reported by the number of other acts that know the value. The thin table is added.

Not followed, and why
- **C_own** (partners from our own turned and recoloured copies): not run. A copy gives "same act, other value", but nothing in it says that two ACTS share a value, which is what claim 1 is about. The copies would
  also have to leave out every held out side and colour, which are most of them. That is another learner and another question. It is the right next one, since ARC could copy it.
- **Two codes a step inside NEO**, scored on the 57%: right, but it is a change to NEO and not part of this toy.
- **A_told in a third of the rows:** I use 5/9, the share of rows in which C lends anything. A third would favour C.
- **10 points above B** (first review) and **20 points** (second): I take 20.
- **Fewer known rules** as a test of what separate codes give over views: only the thin table does this, and only for left and down. A run over the number of known rules would double the work.
- **B's shared colour codes come from the wire:** I keep B as it is and add B_plain, instead of changing B.
- Starting early: arms A and C were started while the marks were being rewritten. Training never sees a held out pair, and no marks depend on what those runs showed.
