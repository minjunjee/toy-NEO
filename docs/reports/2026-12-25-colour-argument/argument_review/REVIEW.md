# A colour beside every act code: would a good result show what the user wants?

25 December 2026, KST. (measured) = a network was run by me; (counted) = by me, from stored files; (read) = in a colleague's or the project's file, named there; (guessed). Intervals are 95% over tasks.

## Verdict

A good result would show that the colour has left the code. It would not show that codes are primitives, and a better score would not show it either.
A network that gives every task its own six codes and names the colour beside them passes marks 2, 3, 4a and 4b. Carrying presses on the colour only; nothing in the design presses two tasks to share an act.
The idea is still worth two runs, for what it can do: a rule with two or more colours, where NEO is right in 29% and one free vector in 66% (best setting, read).

## My small test (measured)

A rule has two parts and a colour: turn the grid (not, mirror, upside down), then paint one of six regions in colour c. 15 of the 18 pairs are trained; each kept back part is known from other partners. The tree's own network, 2,500 steps.
Percent. 600 questions for the trained rules, 120 for the kept back ones (three rules).

| | carried, seeds 0 and 1 | not carried, seeds 0 and 1 |
|---|---|---|
| trained rules right | 99.2, 99.7 | 99.3, 99.7 |
| mark 4b: codes that stay when only the painted colour changes | 94.3, 95.6 | **91.4, 85.4** |
| mark 2: only the named colour changed by hand | 100, 99.8 | **100, 99.7** |
| right on a colour never painted in a question | **84.0, 90.2** | 0.3, 0.0 |
| **kept back pair of turn and region, own program** | **7.5, 8.3** | 14.2, 25.0 |
| the same, put together by hand from two other rules' codes, best of all mixes, asked again | 44.2, 22.5 | 19.2, 40.0 |
| different programs for the 15 trained rules | 15, 15 | 15, 15 |
| rules without a colour: right with a painting rule's colours beside the codes | 100, 100 | **12.5, 56.2** |
| right with the painted colour at one place only, the best place of each rule | 99.8, 96.5 | 96.2, 98.8 |
| places that name the painted colour | 65.6, 78.1 | 65.0, 67.3 |

1. Marks 2 and 4b were passed without the pressure. Only the never painted colour told the two arms apart. The design's test "4b at least 20 points above the control" would have said "no pressure" here, wrongly.
2. Carrying did not help a new pair of known acts (7.5 and 8.3 against 14.2 and 25.0). Whether it hurts is not shown: three rules, two seeds.
3. I had expected put together programs to work in under 10%; they reach 10 to 62% for single rules. So the codes hold parts that can partly be joined by hand, but the network does not write them itself.
4. Without carrying the colours beside the codes helped to say which act it is; with carrying they did not. My suspicion that the picks become a second name was not confirmed for the carried arm. This world has 17 rules and 64 codes, so it had no need.

## Clean codes are names today (counted)

229 training tasks name no colour. In 77, 81 and 91 of them (base seeds 42 and 43, best setting) one program stands in at least 90% of 64 recolourings: clean of colour. In 53, 57 and 64 of these, 69 to 70% [58, 80], no other of the 400 tasks has these six codes.
Naming all 800 tasks takes 9.6 bits; six codes hold 54. A smaller book cannot force sharing: two places of 64 codes are 12 bits.
Read (colour-codes/acts.md): the program of task A, asked on the grids of a task B that shares its first codes but has another rule, does A's rule in 1 of 65 pairs.

## The cheap ways

| cheap way | how to see it | which mark catches it | what removes it |
|---|---|---|---|
| the six codes name the task | A's program on B's grids; codes joined from two tasks with other rules | none of the design's 2 to 4b; 5 only by equal numbers. New marks 7 and 8 | nothing in this design. Parts practised with many partners (sections 16 and 21) |
| the picks are a second name | rules without a colour: set all picks to none, or put a painting rule's picks there | none today. New mark 5 | carrying, in part: of 11^6 = 1.77 million (20.8 bits) the patterns "which places are equal, which are empty" survive every renaming, 877 of them (9.8 bits). Take the codes from one demonstration and the colours from another |
| the order of the picks tells something | exchange the places of the picks alone, then code and pick together | none. Partly honest: "outline at place 5, inside at 6" needs places | none needed if mark 4 holds. Today the order of the six codes hardly matters: shuffled, 83 and 86% stay right (read, finished measurements on evaluation tasks) |
| "none" never used, colours nobody needs | set to none every pick that the rule does not name | none (`none=` in the log shows the share, not the harm) | a higher price; 0.001 left the painted colour at 66 and 78% of the places where one was enough (measured) |
| all six picks changed when one is meant | change one place at a time | mark 2 hides it: it changes every place with that colour | harmless with one colour. With two it eats the places; mark 4 |
| the answer is known from the question's grid | codes of another task | training answers only; new grids do not reward it | new grids only |

## One colour a place

By count it is enough: 398 of 400 rules name at most six colours (read: 0 in 229, 1 in 106, 2 in 40, 3 or more in 25).
By use probably not: a colour code works at place 6 (96%), hardly at 5 (11%), not at 1 or 4 (read, refutation.md). In my small world too the late places do it best (87 to 99% at places 5 and 6, 57 to 74% at 1 and 2). If the network goes on reading colours at the last two places, two colours fit and 25 rules do not.
A colour taken from the grid ("the colour of the largest") cannot be said by any place. It does not count as a named colour in the 229.

## The alphabet

It is fair if it is said. It is also a loss: in the best setting the network found colour codes that other tasks share by itself (another rule's colour code paints 88 to 95% in the new colour, read). A given alphabet replaces something found by something told.
To declare beside every result: ten colours exist and are what a place can point at; the pointer is the grid's own symbol; how a view renames them; that code and colour are two things; "none" and its price; black counts like the others. Never count a colour beside a code as a shared piece: it is shared by construction. 32 of the 41 tasks "written in two shared parts" are of this kind.

## The control, and what else could explain a gain

- The control without carrying differs in two things: the pressure and the variety. In the base setting a pair is met in at most 80 fixed views, about four times each in 330 epochs (read); carried demonstrations are new every time.
  Better control: rename the WHOLE sequence with the same fresh table, question too, and translate nothing. It has all the variety, and a code may still hide the colour. In `renamed()` of carried_programs.py that is the table over all tokens and the identity handed back.
- More bits: six picks add 20.8. Three codes an iteration added 108 and gave -1.8 [-4.9, 1.4] (read, one seed, other data). So bits are an unlikely reason.
- Without a codebook: carrying alone is impossible there (one-colour rules fall from 97 to 26%, read), and the tree refuses vectors with an argument. Mending colours lifts it as much as NEO: +2.29 against +2.57, difference 0.27 [-0.84, 1.48] (read). So a gain may lift both and leave the gap as it is. That model with the argument is the third run, if the first passes.
- Handling colours better needs no programs at all: see the last source below.

## Published work I opened

1. Neural Programmer-Interpreters, arXiv 1511.06279: a program key plus three whole numbers as arguments. It learns from full traces that say which program and which argument at every step. NEO gets none, so it is no evidence that the split is found alone. A useful test from it: freeze the network and learn only new program entries for a new task.
2. Neural Production Systems, arXiv 2103.01937: a rule plus the slots it is applied to. Four rules for four operations came out one to one; with a fifth, one operation was spread over four rules (360, 99, 45, 13 uses). A book that is too large gives several names for one act.
3. Vector Symbolic Algebras for ARC, arXiv 2511.08747: colour is one of ten fixed vectors, bound to a role; roles and operations are hand made and said to be. The new colour can be computed from the object, which our fixed choice cannot do. 10.8% on training, 3.0% on evaluation tasks of ARC-AGI-1.
4. Symbol-Equivariant Recurrent Reasoning Models, arXiv 2603.02193: colours are interchangeable by construction, no programs; 45.3% on ARC-AGI-1 against 44.6 and 40.3 for two related models, with 8 turned copies instead of 1,000 augmentations. A score can move by colour handling alone. Their comparison changes more than that one thing.
5. Structure over Pixels, arXiv 2605.27696: abstract only, not about ARC, not used.
In four searches I found no ARC solver with learnt discrete act codes, a colour argument and programs carried between recolourings. Four searches prove little.

## The design's marks

- 1, score 53.5: too hard and not decidable. Two seeds of the SAME model differ by 3.0 [-0.5, 6.4]; half an interval is 3.4 points for one seed, 2.7 for two against two (counted). Mending every colour gives at most +2.6 (read).
- 2 and 3, 80%: too easy. Today another rule's colour codes give 78 to 92% in the base and 88 to 95% in the best setting (read).
- 4a and 4b: right for "the colour has left the code", blind for everything else; and see point 1 above.
- 5, equal numbers: not usable. It grew from 2 to 29 to 78 in training without any sharing being shown (read), and one colour can have three code numbers.
- The base setting cannot decide: rules with two or more colours are right in 6 and 8% there, and no task or none is written in shared parts.

## Corrected marks

Best setting, seed 42. "Today" is neo_on_arc_rearc_s42, in brackets one free vector. New grids of the 400 training tasks, except 9. Limits are mine (guessed), written before any run. A = carried, B = whole sequence renamed.

| | today, best | today, base 42 / 43 | pass | fail | one seed enough? |
|---|---|---|---|---|---|
| 1. rules naming two or more colours, right (62 tasks) | 29.0 (65.7) | 5.8 / 8.1 | 47, half of the gap | under 39 | yes, interval +-9.5 |
| 2. rules naming none, right (232 tasks) | 77.8 (80.1) | 16.1 / 15.8 | 75 | under 75 | just, +-2.6 |
| 3. read in one colouring, asked in another, colours translated, as % of the same-colouring value; rules naming one colour | 18 of 70 = 26, nothing to translate | 3 of 15, 5 of 19 | A 90, and B 20 lower | A under 70 | yes |
| 4. two named colours exchanged by hand: the answer with both exchanged, of those right before | not possible | not possible | 70 | under 40 | yes, if mark 1 passes |
| 5. rules naming none, of those right before: all picks none / a painting rule's picks | not possible | not possible | 97 / 95 | under 90 | yes |
| 6. codes that stay when only the painted colour changes | about 62 (2.3 of 6 change) | 14.6 / 17.4 | 92 | under 75 | yes; says "clean", not "shared" |
| 7. tasks written in codes of two tasks with other rules, WITHOUT those that paint a new colour | 9 (41 less 32) | 0 / 0 | 20 | 12 or fewer | roughly |
| 8. A's program on B's grids does A's rule | 1 of 65 | not measured | 30% | under 10% | yes |
| 9. score, 400 evaluation tasks | 67.50 (73.25) | 51.6 / 49.4 | gain only with two seeds of each: +3, interval above 0 | under 64 | harm only |

7 and 8 are the user's goal. I expect both to stay where they are (guessed). 1 is the only place where I expect much.

## The two runs

First read the running neo_on_arc_rearc_all6_s42 on mark 1 (epoch 321 of 330 at 12:11). At 47 or more without any alphabet, one code an iteration was the fault, and the alphabet is not needed for it.
- A. best setting, seed 42, ARGUMENT=colour, ARGUMENT_CARRY=1.
- B. the same with the whole sequence renamed (small change, not built).
About 8.5 hours of training each, by the 92.5 s an epoch of neo_on_arc_rearc_s42, and about 40 GiB. Not in the base setting: 3.4 hours, but marks 1, 7 and 9 cannot be read there. The design proposes base; that pair would only repeat "carrying cleans the code".

Give the idea up:
- for the score, if A stays under 39 on mark 1 or falls under 75 on mark 2;
- carrying, if B is within 20 points of A on mark 3;
- the alphabet, if all six codes together reach 47 on mark 1;
- as a road to primitives, if A has 12 or fewer on mark 7 and under 10% on mark 8, whatever the score. Then it is a good way to write colours and nothing more.

## Failures and what I did not check

- No ARC network was trained or run by me. All ARC values are read or counted from files. Marks 3 to 5 have not been programmed.
- My small world: 17 rules, one colour a rule, three kept back rules, two seeds an arm. The mixes were chosen among 62 masks and up to nine partner couples on 40 questions and asked again on 40 fresh ones. A third arm (codes alone) was not run; I stopped it by its process id to save time.
- Expectations written before (EXPECT.md): right on 1 and 2 for the carried arm; wrong on 3 and mostly on 4 and 5. In 2 I had both arms under 20%; one uncarried seed has 25%.
- Two colleagues' values for mark 1 differ (29.0 on 62 rules, 34.3 on 63) because the grids and the count differ. Use one list for all runs.
- 75% as the limit of mark 2 lies about one half interval under today; an unlucky seed can fail it.
- Evaluation answers were used once, to count how wide an interval is; two values are read from finished measurements on them. Nothing was tuned on them.
- Papers were read through a page reader that summarises. Numbers of source 4 come from its text and Table A5 as that reader gave them.
