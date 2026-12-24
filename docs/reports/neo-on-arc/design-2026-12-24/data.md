# Training data with far more rules than names, built from shared operations

Label: data. 2026-12-23, 18:20 to 19:20 UTC. CPU only, at most two processes, nothing outside this folder written. The accuracy of a model trained on any of this
was NOT measured; every statement about accuracy below is read from the context files or is a guess and says so.
Data measured on: the assets of neo_on_arc_base_rules25_s42 (1,307 tasks, 5,445 solved pairs), read through the running code's own loader and demonstration schedule.

## Answer
1. Use rule variety from 26 kinds of operation (266 variants) instead of the present two kinds. On the base tasks a sequence has on average 129 different valid single
   operations to follow it (18 of the 26 kinds); no sequence has none. One, two, three operations after a task's rule give about 1.96e5, 1.7e7 and more than 5e8 different
   rules over the 1,307 tasks. In a run of 330 epochs at 25% a rule with one added operation is met 3.5 times on average, one with two operations 1.07 times, with three once.
   Each single operation is met 90 to 23,500 times (mean 1,700). So a name for the whole rule hardly pays (that is the argument; whether the model then forms a code for the operation is not measured), while each operation is met often enough to earn one.
2. The same holds for operations WITHOUT a task only from three steps on. Modulo orientation and colours, which training averages over, the library has 39 single rules,
   1,544 different two-step rules and more than 33,000 three-step ones. One- and two-step chains can still be named: 150,000 draws meet a two-step rule about 100 times.
   The run of 12-12 had 22 + 117 = 139 rules. It was nameable, and it replaced half of every batch. (Reading its failure this way is a guess.)
3. It costs almost nothing: 1 ms a sequence in the loader, +6% tokens, the largest microbatch stays where it is.
4. ARC is protected by keeping its number of plain visits, not its share: use the 9 h the machine allows. See the mixture.
5. Task A followed by task B works mechanically (45% of the pairs of tasks, 71,000 new rules in 23 minutes) but only about 40% survive a consistency test, and it rewards names of
   whole tasks as the reusable unit. I would not train on it first; I would keep it as the test of composition.

## The mixture I would train on
Budget: one GPU, 9 h = about 4.3 million sequences at the base run's speed with 6% more tokens (base run: 5,445 x 330 = 1.80 million). With PROGRAM_WRITE=executed (1.7 times the time) 2.5 million.

| part | share | sequences | why |
|---|---|---|---|
| the 1,307 base tasks as they are | 40% | 1.73 M | 318 visits a pair against 330 in the base run, so ARC loses nothing it had |
| BARC as it is, 10,229 cleaned tasks, all their pairs (most have 20 to 30) | 18% | 0.78 M | the only extra source with a measured gain for ARC (read: 22.25 -> 33.0 unseen, 59.25 -> 67.5 in the base setting, but 79.12 -> 79.12 in the best one; all without NEO parts); 76 visits a task |
| a base or a BARC task, then 1, 2 or 3 operations (4 : 3 : 1) | 22% | 0.95 M | makes naming the whole rule useless while each operation is met after all tasks |
| an operation, then a base task, by a built input | 8% | 0.35 M | same operations at the FIRST place, and true outputs only |
| 1 to 4 operations alone on input grids of all tasks (1 : 2 : 4 : 3) | 12% | 0.52 M | the only part with no task's name in it at all; mostly three and four steps because fewer can be named |

This gives very roughly 0.8 to 1 million different rules (added up from the separate simulations, not simulated as one run) against 1,307 now.
For a 3.5 h run keep the plain share at 65% or more and give the rest to after / before / alone (20 / 5 / 10); BARC only fits with the longer run.
Steps (1, 2, 3) are the difficulty axis. Later the weights can move; I have no measurement that says a schedule is needed.
The library: drop add_lines (in no ARC program, 1.95 times the tokens). Draw the kind first, then the variant, so that seldom-legal kinds are still met.

What speaks against it, to be tested: (a) after-operations leave the base task's own name in place, they only force a second part; the alone part is what can teach steps
without names, and it is only 12%. (b) BARC tasks at 76 visits each may still be nameable: 10,229 names are 13.3 bits. (c) keeping ARC's visits is an argument, not a measurement;
12-12 lost half its training accuracy (36.6 -> 17.8) when ARC visits were halved. (d) A programmer that reads one pair alone cannot always see the operation, see below.

Cheapest decisive comparison: the same 9 h with plain ARC + BARC only (82% + 18%) against the mixture. If the mixture loses more than the seed spread (2 to 4 points) the operations hurt.

## (1) One operation before or after a task's rule
Valid = legal on all grids (30x30, not empty, background not tied), changes a demonstration, leaves more than one colour, not the same grid everywhere, does not undo the task, and is
singled out: every other of the 266 operations (doing nothing included) that does the same to all demonstrations does the same to the target. This is output_rules.told with a larger library.
10,890 sequences (every pair as target, two visits). Every kind is closed under the eight orientations and the colour permutations (checked on 400 random grids; exceptions: the four-fold mirror copy starts in a fixed corner, and `connect both` differed on 2 grids), so a kind that is held back from a task stays held back in all views.

| kind (variants) | AFTER the rule: sequences % / tasks % | tokens | BEFORE, rule's program run again: sequences % (of these, same as an output operation %) | BEFORE, input built so that the old output stays: sequences % | is a step inside ARC programs: tasks / as last step | ARC programs naming a matching DSL function | one demonstration alone tells it % |
|---|---|---|---|---|---|---|---|
| turn (7) | 94 / 97 | x1.00 | 87 (83) | 97 | 63 / 23 | 123 | 85 |
| exchange (45) | 100 / 100 | x1.00 | 95 (96) | 99 | 19 / 12 | 5 | 74 |
| recolour (90) | 100 / 100 | x1.00 | 95 (83) | 83 | 53 / 10 | 100 | 60 |
| shift (8) | 86 / 90 | x1.00 | 78 (30) | - | 3 / 1 | 122 | 87 |
| wrap (8) | 96 / 97 | x1.00 | 87 (34) | 99 | 5 / 1 | none | 84 |
| half (4) | 40 / 49 | x0.77 | 31 (24) | 63 | 11 / 1 | 18 | 97 |
| crop (1) | 61 / 67 | x0.84 | 45 (35) | 15 | 15 / 2 | 56 | 88 |
| scale (4) | 72 / 74 | x1.95 | 62 (50) | - | 7 / 3 | 22 | 98 |
| tile (4) | 72 / 74 | x1.95 | 61 (32) | - | 5 / 3 | 42 | 96 |
| mirror (5) | 72 / 74 | x1.52 | 65 (31) | 1 | 11 / 9 | none | 94 |
| gravity (4) | 85 / 90 | x1.00 | 68 (8) | 3 | 5 / 2 | 10 | 88 |
| rays (4) | 85 / 90 | x1.00 | 65 (9) | - | 3 / 1 | 57 | 94 |
| connect (3) | 62 / 72 | x1.00 | 45 (7) | - | 4 / 3 | 40 | 72 |
| frame (10) | 94 / 95 | x1.22 | 82 (23) | 10 | 4 / 1 | 23 | 98 |
| border (10) | 90 / 93 | x1.00 | 75 (10) | - | 2 / 1 | 50 | 95 |
| outline (10) | 82 / 89 | x1.00 | 76 (14) | - | 3 / 2 | 54 | 87 |
| enclosed (10) | 15 / 19 | x1.00 | 10 (16) | - | 7 / 5 | 22 | 93 |
| delete (10) | 75 / 82 | x1.00 | 49 (50) | 69 | 21 / 1 | 21 | 66 |
| keep (10) | 46 / 57 | x1.00 | 17 (14) | 11 | 12 / 0 | 147 | 95 |
| keep_object (2) | 17 / 25 | x1.00 | 12 (32) | 9 | 7 / 0 | 127 | 89 |
| delete_object (2) | 17 / 25 | x1.00 | 13 (26) | 28 | 4 / 0 | 127 | 81 |
| remove_lines (1) | 22 / 25 | x0.95 | 13 (9) | - | 2 / 0 | 39 | 71 |
| add_lines (10) | 61 / 65 | x1.95 | 52 (12) | - | 0 / 0 | 35 | - |
| dedupe (1) | 79 / 82 | x0.80 | 63 (21) | 10 | 8 / 5 | 30 | 88 |
| trim (1) | 85 / 89 | x0.84 | 60 (35) | 85 | 11 / 5 | 13 | 98 |
| symmetric (2) | 81 / 85 | x1.00 | 70 (8) | 1 | 3 / 3 | none | 88 |

Reading the table
- After the rule, 20 of 26 kinds fit more than 60% of the sequences. Seldom: fill enclosed 15%, keep / delete the largest or smallest object 17%, remove lines 22%, halves 40%, keep one colour 46%.
  The reason is nearly always that the operation is not defined there, not that it is ambiguous (ambiguous alone: at most 4%, connect). Shares are alike for the evaluation demonstrations, ARC, ARC-AGI-2 and ConceptARC tasks.
- Before the rule, way 1: run the hand-written program on the changed input. Only the 391 ARC training tasks whose program gives all original outputs (9 of 400 do not). 199,753 runs. On the original pairs a run takes 1.0 ms (median 0.1).
  Mean 111 different valid operations a task, 11 tasks have none. But for turns 83%, exchanges 96%, recolouring 83% of these are the same rule as an operation AFTER the task (the rule commutes with it), so they add nothing;
  gravity, rays, connect, border, symmetric (7 to 10%) do add. Programs on inputs they were not written for: in 66% of 318 random cases the program still gives the turned answer in all views in which it does so
  on its own pairs; the other third breaks ties by position or colour number, i.e. is noise.
- Before the rule, way 2 (mine, better): choose x' with operation(x') = x and keep the output y. Needs no program, so it works for all tasks, evaluation demonstrations included, and every output is a true one.
  Turn 97%, wrap 99%, exchange 99%, trim (a ring round x) 85%, recolour 83%, delete a colour (scattered cells of a new colour) 69%, half (a second grid beside x) 63%, scale down 61%, delete the smallest object 28%, crop 15%.
  7.4 kinds a sequence on average, at least 4 in 95%. Where the program is known, the task's own rule would not notice the change in 7% of the cases (12% wrap, 3% half). 450 random tasks, at most three variants of a kind.
- One pair alone: NEO's programmer sees one demonstration at a time. Of the operations that all demonstrations together tell, a single demonstration tells 89%; in 78% of the sequences every demonstration does.
  Worst: recolour 60%, delete 67%, connect 72%, exchange 74% (the colour is missing in some pairs). Those pairs cannot write the right code; turns 85%.

## (2) How many rules, how often, how long
- After a task (60 random tasks, all 70,756 two-step chains applied, 4,000 random three-step ones): 150 different one-step rules a task, 13,041 two-step rules that are no one-step rule (39,547 of 70,756 chains are legal),
  three steps: 60% of the draws legal, 27% new, at least 4e5 a task (Chao's lower bound). Times 1,307: 1.96e5, 1.7e7, more than 5e8.
- 330 epochs at a share of 25% = 449,212 changed sequences:
  | steps | different rules met | of the sequences, rule met once / at most 3 times / at most 10 | each of the 266 operations met, mean (least, most) |
  |---|---|---|---|
  | 1 | 127,902 | 10 / 33 / 74% | 1,689 (88; 23,529) |
  | 2 | 419,638 | 88 / 99 / 100% | 3,378 (171; 47,347) |
  | 3 | 448,444 | 100% | 5,066 (302; 74,599) |
  Name of the rule: 16.3 bits for one step, against 10.4 for the task. Note that six codes of 9 bits (54) can hold any of these names; what breaks naming is that a name is met once or twice, not lack of room.
- Alone, 150,000 draws, modulo orientation and colours: 39 / 1,544 / 33,326 different rules for 1 / 2 / 3 steps; met more than 100 times: 100% / 80% / 0% of the sequences.
- Ambiguity of drawn chains against all single operations and the chain without a step: 2.8 / 3.2 / 4.0% for 1 / 2 / 3 steps; the test takes 1.2 ms. Against ALL chains of up to two steps: 8.6% of the two-step and 6.9% of the
  three-step chains. (52% of the single ones could also be a two-step chain whose extra step shows only in the target; the shorter explanation is the drawn one.)
- Lengths, 40 of the 330 epochs, sizes from the real grids, 32 sequences a microbatch (packed, no padding):
  | | tokens a sequence, mean / 95% / max | microbatch, mean / 99% / max |
  |---|---|---|
  | base | 1,353 / 3,911 / 9,661 | 43,086 / 61,825 / 75,547 |
  | 25% with 1 to 3 operations after | 1,369 / 3,901 / 9,661 | 43,588 / 62,083 / 75,536 |
  | 25% operations alone | 1,429 / 3,741 / 9,661 | 45,513 / 62,942 / 75,549 |
  | 25% BARC | 1,319 / 3,785 / 9,661 | 41,984 / 58,837 / 76,498 |
  Scale, tile and add_lines double a sequence on average (95%: 4.7, 4.7, 2.7 times) but fit mostly small grids. A cap of 6,000 tokens on changed sequences refuses under 1%.
  So the 30x30 cap costs legality (27.7% of sequences cannot be doubled), not memory: the 47 GiB should not move by more than about 5% (inferred from tokens, no GPU was used).

## (3) BARC
- On disk 11,561 readable tasks (the download broke off; one cut line), 11,298 usable by the rule of mdl_barc_assets.py, 9,793 with at least 20 legal pairs, 335,215 legal pairs. So far 5 of up to 30 pairs were used, i.e. 17% of the pairs.
- Tokens a pair 306 (ARC training 277, ARC-AGI-2 539, evaluation demonstrations 413); 80% of the pairs fit 16x16.
- To leave out 1,069: 695 with mostly one-coloured outputs, 236 whose program is a copy of an earlier one, 106 with one and the same output everywhere, 102 for evaluation outputs (below). 10,229 stay (barc_leave_out.json, numbers as in mdl_barc_assets.py).
- Variety: written from only 162 seed programs, 160 of them ARC-AGI-1 training tasks, 0 evaluation tasks. Program text (runs of six words of main() with variables renamed): two random tasks 0.03 alike, the nearest other task 0.39 in the median,
  33% have a neighbour above 0.5, 9% above 0.8. 2,822 tasks share an input-output pair (any orientation and colours) with another BARC task.
- Against ARC training: 83 tasks hold a pair of an ARC training task. In a sample of 494, 57 (11.5%) are solved on all pairs by one of the 391 ARC training programs.
- Shared operations: 1,273 BARC tasks (11.3%) ARE one of the 266 operations (turn 389, exchange or recolour about 290, symmetric 129, mirror 93, scale 50, wrap 42, crop 40), against 41 of the 1,307 base tasks.
- Evaluation answers (compared only, after the best of 8 orientations and renaming colours; all pairs, not only the first five):
  no BARC task holds a test input together with its output (0 of 11,298). Test OUTPUT alone: 494 tasks, nearly all tiny or one-coloured; 102 tasks with at least two colours and over nine cells, 26 of them over 25 cells in the five pairs used so far;
  13 evaluation tasks are concerned. 129 tasks hold a test output exactly. 7 hold a demonstration pair of an evaluation task, 128 a test input of over nine cells without its output. For comparison 10 of the 907 other base tasks hold such an output and 2 hold a whole evaluation question (the known twins).
  These are chance meetings of simple pictures; leaving the 102 out costs nothing. Making this list used the evaluation answers, which is a cleaning step and not a choice for the score, but it should be named in a paper.

## (4) Task A, then task B
- All 400 x 391 ARC pairs of tasks (156,009 without A = B): good 48.5%: 65,944 (42.3%) new rules and 9,685 (6.2%) that equal one of the 266 operations. Of the rest: illegal on some pair 30.8%, B does nothing 10.9% (on most pairs 3.2%), one colour left 6.0%.
  Practically all good ones are told by the demonstrations for every target (10 are never told), against the 390 other programs and the 266 operations. A = ARC-AGI-2, ConceptARC or evaluation demonstrations: 46, 35, 45% new.
- Speed: 1.3 ms a run, 23 minutes for 168,000 pairs of tasks in one process; all 1,307 x 391 would take about 70 minutes and must be made beforehand, not in the loader (the slowest runs were cut at 0.3 s).
- Quality: B on a grid it was not written for often breaks ties. Test: in every view (3 turns, 3 colour permutations) in which B gives the turned answer on its own pairs it has to do so on A's outputs. 40% of 3,753 testable new rules pass, so about 26,000 of the 65,944.
  Of 16 I looked at, about 6 looked like a rule a person could state (my own judgement, weak).
- 117 of the 391 programs have at most 10 calls; they give 20,395 of the new rules before the consistency test.
- Why not in the first mixture: the reusable unit it teaches is "task B as a whole". That rewards exactly the names we want to get rid of. As a TEST it is good: A and B known, never met together, true answers available.

## (5) What ARC itself uses
- By name (400 programs, 23 lines each): turns 123, recolour 100 (replace 24), shift 122 (of objects; whole-grid move 3), subgrid / crop 56, concatenation 42 (23 with a turn), connect 40, frontiers / compress 39, halves 18, upscale 22, trim 13, cover 21, switch 5, gravitate 10; any pure grid-to-grid function 170.
- By effect (my test: programs run line by line, an operation counts when it takes one grid-valued intermediate result to a later one on every pair): 170 of 391 programs contain one of the 266 operations, 132 without counting turns; in 79 (58) it is the LAST step, in 120 (91) the first on the input.
  Turns 63, recolour 53, delete 21, exchange 19, crop 15, keep 12, half, mirror, trim 11 each. The turns are partly the program author's way to bring a grid upright, not part of the rule.
- 41 base tasks are one operation (37 ARC training, 1 ConceptARC, 3 evaluation by their demonstrations), 16 more are two.
- So about four of ten ARC training tasks have at least one step that the library can share with them. The rest (objects chosen by a property, fill and paint of computed places: the last call is fill or paint in 234 of 400) is not covered by grid-to-grid operations, and no
  mixture of these operations gives codes for it. That is what BARC is for (find_connected_components in 4,755 of its programs).

## Prototype
varied_rules.py: rewritten(task, pairs, shares, seed, pool) returns plain / after / before / alone with its chain. On 65,340 real sequences: 41.2 / 29.8 / 9.3 / 19.7% for asked 40 / 30 / 10 / 20, 0.98 ms a sequence, the same seed gives the same draw (0 differences in 1,306),
34,867 different rules among 38,391 changed sequences, microbatch max 69,584 tokens. It keeps back 3 of 25 kinds for each task and 56 ordered pairs of kinds for everybody, never used (0), so "known operation after a known task, never met together" and "two known operations in a new order" can be scored directly.
To put it in the real loader: ARCExampleDataset.build_training_sequence is the place (now lines 1377-1395 of common.py); "alone" needs its own colours (context_palette fixes colours the task knows but the sequence does not show; harmless, slightly fewer permutations);
BARC with 30 pairs must not go through the regular path, where every pair takes a turn each epoch (335,000 a epoch), but through a source that draws tasks and pairs per epoch, as the NVARC one does. In the best setting operations must be applied before the grid scaling, and quarter turns clash with unequal scaling (known, design section 8).

## Files (all in this folder)
ops.py the 266 operations; base.py the base setting's tasks; rules.py the hand-written programs with a time limit; varied_rules.py the prototype; m1_outputs, m1_inputs, m1c_preimages (1); m2_chains, m2b_tokens, m2c_visits, m2d_told (2); m3_barc, m3b, m3c, m3d (3); m4_pairs, m4b_filter (4);
m5_dsl, m5b_atomic, m5c_inside (5); m6_mixture the prototype on real sequences; m7_one_pair. Each has its .txt output beside it.
