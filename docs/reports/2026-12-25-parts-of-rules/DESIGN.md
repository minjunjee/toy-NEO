# The run after `neo_on_arc_base_spliced_off_bank_all6_s42`

Written 25 December 2026, 07:00 to 08:50 KST. Every number is marked: **measured** (a network was run), **counted** (hand-written programs or grids were counted), **read** (from a report of ours or of others), **guessed**. "Choice" means deciding which cells a rule is about, "act" means what is then done with them. The scripts and raw output of this document are in `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/design`.

## 1. The answer

1. **The plan's first run is already finished**, and its result decides this one [read]. Practised operations became programs that work on other tasks' grids (22 kinds: 82.5%, before 13.7%). New combinations of practised halves did not (2.8%, before 2.3%). "Paint around the figure in a set colour" and "paint between the figures in the figure's own colour" were both practised; "paint around the figure in the figure's own colour" was right in 2 of 40. A program is the name of a whole operation.
2. **The next run cuts the operation in two and lets the model write down what stands between.** A step either writes a picture or marks cells of the picture. The first step marks ("the largest object"), the second reads the picture and the marks and acts ("fill the holes of its box with red"). Each step has its own program of six codes. Halves of real ARC rules are practised, each with up to about 90 different partners.
3. **Name:** `neo_on_arc_base_choice_then_act_s42`. Base setting, one GPU, about 5.5 hours.
4. **Control:** the same rules, grids and tokens asked in one piece, without the marks. That is the outside plan's idea inside our tree. **Start both together** if two cards are free: in the trial each form won on one of the two main questions, so one run alone cannot be read.
5. **What I would not do:** start the outside plan's own form (both halves read together in the same six iterations). In the small world it reached 35.8% where the form above reached 92.6% [read].
6. **What this run cannot show:** a higher score, and widely shared codes between the ARC tasks themselves. The base setting carries out the rule on new grids for only 47 of 400 tasks [read]. That question needs the best setting, as a second run, only if this one passes.
7. **My own trial does not settle it** (section 10; from the finished run, about 20 minutes a form, equal tokens, the same 250 questions):

| rules whose pairing was never practised | list with marks | one piece |
|---|---|---|
| choice and act shown by other rules | **46 = 18.4%** | 17 = 6.8%, and 18 with a wrong choice, so it does not use the parts |
| shown by the rule's own pairs, as in an ARC task | 36 = 14.4%, if a pair whose marks are right can be picked out; 12 = 4.8% if all three must be right | **51 = 20.4%** |

   A known half works with a new partner as well as with a practised one (18.4% against 22.4%). The weak place is writing the marks from the rule's own pairs: right for 34% of the pairs. In the small world the same thing reached 91% after a full training [read]. Whether it does on real rules is the main thing this run finds out.

Joined rules are hard for both finished models I measured [measured]: from their own pairs the finished run gets 5 of 180 pairings never met, and the best-setting run `neo_on_arc_rearc_s42` (score 67.5) gets 0 of 120. One view, no vote.

## 2. The structure

- A program is a list of steps of any length. A step is six codes read together, as in the finished run. The same network carries out every step.
- A step gets the current picture and, if the step before only marked something, the marks. Nothing else: not the first input, not earlier pictures.
- A step writes one of two things. **A new picture**: the next step sees that picture alone. **Marks**: the chosen cells in their own colours, everything else a new token "empty"; the next step sees the picture and the marks.
- "Mirror, mark the largest object, fill its holes" is a list of three. One operation is a list of one and is the finished run's model unchanged.

This is the small bounded context asked for. **It leaves little room to smuggle an answer**: a cell of the marks is either empty or the colour that the picture already has there, so at most one bit a cell. This is enforced when the marks are written. The test for misuse: hand the second step the marks of another choice; it must then do its act on those.

Why marks beside the picture and not something else:

| handed on between the steps | ARC-like programs for which it is enough [counted by the data colleague] | rules never met, others' demonstrations, small world [read] |
|---|---|---|
| the written grid alone | 15.9% | 38.2 at best |
| nothing, both programs read together | - | 68.8 / 74.3 |
| **the current picture and the newest marks** | **72.9%** | **92.6 / 94.4** |

## 3. An example with real tasks

Colours: 0 black, 1 blue, 2 red, 3 green, 4 yellow, 5 grey, 6 pink, 7 orange, 8 light blue, 9 dark red. A dot is "empty".

- Task `91714a58` keeps the largest object and erases the rest. `a61f2674` and `ea32f347` also choose the largest object. This is the **choice** (three real programs).
- Task `6d75e8bb` fills the empty cells in the box around its one object with red. This is the **act** (one real program).
- No ARC training task in the library fills the box of the largest object. That is the rule asked. Its picture comes from a fourth task, `be94b721`.

**What is asked**

```
 picture                  step 1 writes            step 2 writes
 5 5 1 1 1 1 1            5 5 . . . . .            5 5 1 1 1 1 1
 5 1 1 1 7 1 1            5 . . . . . .            5 2 1 1 7 1 1
 5 1 1 1 1 1 1            5 . . . . . .            5 2 1 1 1 1 1
 1 1 1 0 0 1 1            . . . . . . .            1 1 1 0 0 1 1
 0 0 1 1 0 1 1            . . . . . . .            0 0 1 1 0 1 1
 1 1 1 1 1 1 1            . . . . . . .            1 1 1 1 1 1 1
 1 1 1 1 1 1 1            . . . . . . .            1 1 1 1 1 1 1
```

**Who shows the choice:** two other rules that also start from the largest object. One erases it (grid from `42a50994`), one paints it blue (grid from `91714a58`). Only picture and marks are shown, never what those rules do next.

```
 1 4 4 1      . . . 1          3 7 7 7 3 3 3      . 7 7 7 . . .
 4 4 4 1      . . . 1          3 7 7 7 3 3 3      . 7 7 7 . . .
 4 1 1 1      . 1 1 1          3 3 3 3 3 4 3      . . . . . . .
 4 1 4 1      . 1 . 1          3 7 3 3 3 3 3      . . . . . . .
 1 4 4 4      . . . .          3 3 3 3 3 3 3      . . . . . . .
 4 4 4 4      . . . .          3 3 3 3 3 3 3      . . . . . . .
 9 9 4 4      . . . .
 4 4 4 4      . . . .
```

**Who shows the act:** another rule that ends the same way but chooses the objects of exactly three cells. Picture, marks, answer:

```
 6 6 6 6 6     . . . . .     6 6 6 6 6
 6 8 8 6 8     . 8 8 . .     6 8 8 6 8
 6 8 6 8 6     . 8 . . .     6 8 2 8 6
 6 6 6 6 8     . . . . .     6 6 6 6 8
```

The reader of the choice never sees an answer, and the reader of the act never has to work out what was chosen. So neither can write the name of a whole rule. In one piece it can, and it does (point 1 above).

**When the rule brings only its own pairs**, as an ARC task does, there are no marks. The model is first asked "what stands between this picture and this answer" and writes the marks. Then both steps are read from picture, marks and answer.

## 4. The parts

All of this is new [counted], with RE-ARC grids of at most 300 cells and the outside plan's library of parts.

| | choices | acts | usable joinings | partners of a part, middle value |
|---|---|---|---|---|
| outside plan: a choice fits only acts of the same data type | 280 | 252 | about 6,900 | about 26 |
| the same types, but only what is written down is handed on | 120 | 147 | 4,069 | 21 to 39 |
| **marks are a picture, so any act can follow any choice** | 120 | 126 | **12,727** | **106 / 109** |
| **and a choice may only choose, not recolour or move** (this run) | 103 | 123 | **10,663** | **about 93** |

- Written down, a choice has no data type any more. "Fill in light blue" exists in the programs once for a set of cells, once for an object and once for several objects; here it is one act. 147 acts became 127 that differ on 200 test pictures. One of them ignores the choice and is dropped.
- **Alone, a part needs no partner.** The choice question can use every first half of every program: 297 different choices of at most 8 lines, and 135 acts. The more different choices, the better the chance with a new one (section 10).
- The largest step of a hand-written program has a median of 12 lines when picture and marks are handed on [counted by the data colleague]. They are not primitives. "Larger than an operation, smaller than a task" is the honest description.

**What the 400 real tasks offer** (the ceiling for "shared between ARC tasks"), compared by what the halves do, not by their text [counted]:

| | tasks of 400 |
|---|---|
| come apart into a choice and an act for which the marks are enough | 284 |
| share the choice with another task, not counting "everything that is not ground" (111 tasks) | 146 |
| share the act with another task, not counting "cut it out" (10 tasks) | 60 |
| share both halves, each with some other task | 11 |
| end in "paint what was chosen in one fixed colour" | **36** |

The 36 are the natural test for shared acts and for a colour as an attribute: 8 paint light blue, 7 green, 7 blue, 6 red, 5 yellow, 3 another colour.

## 5. What is trained on what

Every batch keeps the finished run's sequences token for token: 32 ordinary ones and 12 questions about one operation. **24 short questions are added**, nothing is replaced. (Replacing cost 5.4 points in the best setting [read].) Grids have at most 150 cells.

| added questions | a batch | shown | asked |
|---|---|---|---|
| the choice alone | 8 | 1 to 3 pairs picture → marks, from rules with the same choice and different acts | picture → marks |
| the act alone | 8 | 1 to 3 triples picture, marks → answer, from rules with the same act and different choices | picture, marks → answer |
| what stands between | 8 | one triple picture, answer → marks of an unrelated rule | the same for this rule |

- **No question ever asks two steps at once.** Joining is done only by running one step after the other. So a rule never met is a real test, and "master the part alone before joining it", which decided the last practice run (4% → 34%, [read]), holds by construction.
- Colours are exchanged and the picture is turned anew for every question, as everywhere in our runs.
- Loss: the added questions are divided by the token count of the original sequences, so the original keeps its weight (as in section 19 of the design report).
- Amount: 24 × 171 × 330 = 1.35 million questions. About 1,600 for each choice and 3,800 for each act. The trial gave about 110 to each. The finished run gave 1,800 to each of its 379 operations and reached 82.5%.
- **Few, some or all partners, inside the run.** A fixed seed gives a third of the acts 2 partner choices, a third 8, a third all, at equal numbers of questions; the same for the choices. This answers "are many partners needed" without a second training.

**Kept back, never in any question**

| what | how many | why |
|---|---|---|
| joinings of a known choice and a known act | one in ten, about 1,060 | the pairing never met |
| everything that gives the same answers as a kept-back joining | about 40% of them have such a twin (121 of 298 looked at; in 99 the act is the same and two choices coincide) | otherwise the test is not new |
| 20 choices and 15 acts | chosen by a fixed seed, before training | one new choice, one new act |
| act and colour, one in ten | 50 of the 127 acts bring exactly one fixed colour; with ten colours 500 pairs, 50 kept back | "fill holes" and "orange" known, never together |
| the 20 training tasks the outside plan keeps back | all their parts | rules from programs never cut |
| the real joining of every ARC task | all | so that ARC tasks coming apart is a result, not practice |

**Filters.** Kept from the outside plan: the answer must not depend on the order in which sets are walked, the picture must not come back unchanged, neither parent may explain the pairs, no rule of an evaluation task. Changed: pictures come from programs that hold **neither** half (11,298 joinings work with six random other tasks), so the picture cannot name the rule. The check for other explanations runs over all parts, not over eight.

## 6. Taken from the outside plan, and not

| | | why |
|---|---|---|
| taken | cutting the hand-written solutions of the training tasks and joining halves | the only source of parts with many partners; the user allowed it on 24 December |
| taken | demonstrations from other rules that share a part | the pair then cannot show the whole rule |
| taken | generator, filters, kept-back pairings, families with exactly one new part, measuring tool | they work; re-counted by the data colleague |
| not taken | both halves read together in the same six iterations | small world 35.8 against 92.6 on rules never met; does not grow beyond two parts |
| not taken | the original input at every step | right only for lists of two; our own NEO on COGITAO got 17% of new pairs with it and 82% when each step saw only the grid it was given [read, outside plan] |
| not taken | hand over numbers, colours, places | cannot be drawn on the picture; 56 of 280 first halves |
| not taken | choices that depend on the size of the grid alone (16), or are made on a turned or cut picture (12) | the marks would not fit the picture |
| not taken | "same code at the same place" as the measure of sharing | the first code of the finished model is a class, not a part; a program is shared when it works |
| not taken | four trainings at once | one question, one run, one control |

Its claims that we do not repeat: that joining will raise the score. The 65 evaluation tasks that two known parts can solve are already at 90.0% in the best setting, the other 335 at 63.1% [read].

## 7. The control

`neo_on_arc_base_choice_and_act_in_one_s42`: the same rules, pictures, kept-back lists and tokens a batch (17 questions instead of 24, because these are longer), asked in one piece, picture → answer. Half show the rule's own pairs, half show two rules with its choice and two with its act. No marks anywhere.

- If both runs solve pairings never met, the data does it and the written step is not needed.
- If only the list does, the written step is what makes a known part usable beside a new partner.
- Without this run a pass would not say which.
- **Started together with the first run if two cards are free.** I first wanted it only after a pass. The trial changed that: from a rule's own pairs the one-piece form is ahead so far.
- If there is one card only: the list first. It is the one that tests the structure.

The finished run is the comparison with no parts at all. The tests with a wrong choice or a wrong act are inside each run.

## 8. What the model is told

Told, and to be written as weak supervision wherever a result is quoted:

- Where a rule is cut, and on the practice questions which cells were chosen. This is much. It comes from hand-written programs.
- That the shown pairs of one question share a step.
- That there are two kinds of things to write, pictures and marks.

Not told: names or numbers of parts, which questions share a part, how many parts exist, which codes to use, anything of an evaluation task. The choice of the library is ours too.

Not to be claimed: that the model found the parts or where to cut.

## 9. Marks, fixed now

"Today" is the finished practised run unless said otherwise. Questions 7 to 9 of the plan (its own lists) were still being measured when this was written; if the finished run already finds more than 8 lists, the fail mark of row 14 moves up to that number before the start. "Trial" is the longer trial of section 10, list with marks. All on pictures never trained on; whole answer right; at least 600 questions each, intervals over rules. In every row with a wrong part, only questions count where the wrong part gives another answer.

| | today | trial | pass | fail |
|---|---|---|---|---|
| **A. The parts alone** | | | | |
| 1. choice alone, practised | cannot be asked | 110 of 250 | 75 | 50 |
| 2. act alone on true marks, practised | cannot be asked | 131 of 250 | 80 | 60 |
| 2b. what stands between, for one pair of a rule never met | cannot be asked | 256 of 750 | 75 | 50 |
| **B. Pairings never met** | | | | |
| 3. shown by other rules, two steps in a row | 1.1% (2 of 180) | 46 of 250 | **50** | 25 |
| 4. the same minus practised pairings | - | −4.0 points | −10 or better | below −20 |
| 5. shown by its own pairs only, the model writes the marks itself and keeps the pair whose steps reproduce the others | 2.8% (5 of 180); best setting 0 of 120 | at most 36 of 250 | **40** | 20 |
| 6. row 3 with a wrong choice or a wrong act | 1.1% / 0.0% (180 each) | choice not separated, act 12 of 250 | 5 or less | over 10 |
| **C. One new thing in a known rule (the user's worry)** | | | | |
| 7. new act: is the known choice still made? | - | 106 of 250 against 110 | within 5 points of row 1 | more than 15 below |
| 8. new act: read from its pairs, on true marks | - | 73 of 250 | 50 | 30 |
| 9. new choice: read from its pairs | - | 9 of 250 | 20 | 8 |
| 10. new choice: is the known act still done on true marks? | - | 106 of 250 against 131 | within 8 points of row 2 | more than 20 below |
| 11. whole rule from its own pairs, new act / new choice | 0.0% / 3.9% (180 each) | at most 19 / 0 of 250 | 20 / 12 | 8 / 5 |
| 12. known act, known colour, never together | 2.8% (new combinations of practised halves) | not tried | 50 | 20 |
| **D. Codes** | | | | |
| 13. a part has exactly one program that works at 80% on other tasks' grids | 73% of practised operations (104 of 143) | not tried | 60 | 30 |
| 14. ARC tasks with a list of two or more that the model finds itself and that is right on half of the new grids | control run 2 of 400; the finished run is being measured by another session. With lists found by hand it can do 7 of the 41 tasks tried [read from the result files, 07:47 and 08:21 KST, not yet written up]. Lists of whole pictures only, no marks | not tried | 25 tasks | 8 |
| 15. **strictly shared:** two ARC tasks with different rules have the same step program, and it works in both | 1.0% [0.2, 2.0] = 4 tasks; best setting 6.0% = 24. Always "kind of act + colour", never act and act | not tried | 12 tasks, 4 of them by an act or a choice as a whole | 4 |
| 16. ARC's own longer rules: only the last step exchanged, the answer follows | 3 of 36, 0 of 37, 0 of 17 | not tried | 20% | 8% |
| **E. Must not be lost** | | | | |
| 17. the 22 practised kinds / colour exchanges | 82.5 / 100 | - | 75 / 95 | 65 / 90 |
| 18. score, 400 evaluation tasks | 56.12; without practice 55.7 (two seeds) | - | 52.2 or more; **no rise expected** | under 52.2 |
| 19. list minus one piece, row 3 / row 5 | - | +11.6 / −6.0 points | +20 / +10 | under +10 / below 0 |

Rows 14 to 16 have a low ceiling in the base setting. Their fail there says little; their pass would be strong. They are the main rows of the later run in the best setting. There row 15 passes at 36 tasks and fails at 24, today's value.

**Look at 100 epochs** (100 minutes in): go on if row 1 is at least 45, row 2 at least 55 and row 2b at least 50. If only 2b is missing, stop and give half of the added questions to it. If 1 or 2 is missing, the halves are too hard as they are.

## 10. A short trial on the GPU, 25 December

**What was done** [measured]. The finished run went on training on rules from 45 choices and 45 acts of real programs, on GPU 2 beside another training. 40 of each were practised, in 288 joinings. Kept back: 62 joinings, 5 choices, 5 acts and a fifth of the pictures. About 7 partners a part, grids of at most 120 cells. Right means every cell of the answer, judged step by step against the true answer before it. For "own pairs" this is a lower bound for the list: a rule can also be read from marks that are slightly wrong. Some of the 45 choices also move or recolour, which the real run leaves out.

**Longer trial**, 8.7 million tokens a form, the same 250 questions for both in each column:

| % right of 250 | practised pairing | pairing never met | new act | new choice |
|---|---|---|---|---|
| list: the choice step | 44.0 | 37.2 | 42.4 | 3.6 |
| list: the act step on true marks | 52.4 | 45.6 | 29.2 | 42.4 |
| list: both in a row, shown by other rules | 22.4 | **18.4** | 6.8 | 0.4 |
| one piece, shown by other rules | 7.6 | 6.8 | 4.8 | 2.0 |
| one piece, the same with a wrong choice | 6.0 | 7.2 | 2.0 | 2.0 |
| list: marks right, for each of the rule's own pairs (of 750) | 44.5 | 34.1 | 47.6 | 3.9 |
| list: own pairs, everything right with one of the three pairs | 18.8 | 14.4 | 7.6 | 0.0 |
| list: own pairs, everything right with all three | 7.2 | 4.8 | 4.0 | 0.0 |
| one piece, own pairs | 25.6 | **20.4** | 13.2 | 6.4 |

**Shorter trials before it**, 5.3 million tokens, 150 questions a column. On pairings never met: 14.7 against 2.0 when shown by other rules, 2.7 (strict count) against 18.7 from own pairs. A third form gave three fifths instead of one fifth of the questions to the marks: marks right rose from 24.1 (217 of 900) to 36.7% (165 of 450), the whole rule stayed (11.3 against 12.0, one pair right).

**Codes.** Share of the six places at which two pairs from *different* rules have the same code:

| | same choice | another choice | same act | another act |
|---|---|---|---|---|
| list | 30 to 39% | 6 to 14% | 29 to 34% | 4 to 5% |
| one piece | 4 to 5% | 2% (nothing in common) | 16 to 18% | 2% (nothing in common) |

In one piece the choice leaves almost no trace of its own in the codes. In the list it does. All six codes the same is still rare in both (0 to 4%).

**What it says**

- A known part next to a new partner: works in the list, not in one piece.
- A known step beside something new: a new act leaves the known choice as good as before (42.4 against 44.0). That is the user's demand, "one unseen step must not make the whole task unseen", for this half.
- **A new choice fails** (3.6%). Forty practised choices behave like a closed list. This is why the run uses about 280 different ones. That more of them helps is [guessed].
- Reading a rule from its own pairs is so far better in one piece: 51 against at most 36 of 250. The difference is 6 points, give or take 7, so it is a warning, not a finding. When other rules show the parts (46 against 17) it is 12, give or take 6.

**What it does not say.** About 20 minutes from a finished model, one seed, five new parts of each kind and some of them odd ("a line down the middle column"). Two choices often mark the same cells, so a wrong choice is still "right" in 12.0%; the real test has to drop such questions. I changed the share of questions between the trials after looking.

## 11. What each outcome would mean

| outcome | meaning | then |
|---|---|---|
| rows 1 to 6 pass | parts of real rules join when the choice is written down | the same in the best setting, where rows 14 to 16 decide |
| rows 1, 2 pass, 3 fails | the steps work but not in a row: errors in the marks spoil the act | practise the act on the model's own marks too. No new structure |
| row 3 passes, 5 fails | parts join, but a rule cannot be read from its own pairs | only the question "what stands between" is weak; look for the list by running practised steps and keep what reproduces the pairs (96.5 in the small world). **After the trial this is the outcome I expect most** [guessed] |
| 1 or 2 fails | hand-written halves are too big to be one step | cut finer: halves of at most 4 lines first (187 choices, 54 acts, counted before leaving out choices that move or recolour) |
| row 9 fails alone | known choices are a closed list | more different choices, not more partners |
| row 12 fails, 3 passes | the act is still "paint in blue" as a whole | give act and attribute separate codes |
| few partners do as well as many | the pressure is not the number of partners | drop the joining; ask the halves of real programs alone. Simpler, and nearer to doing without solutions |
| 1 to 6 pass, 14 to 16 fail also in the best setting | what is practised is shared, ARC's own rules stay names | the decision of 24 December holds: do not add more of this data; the lack is in the choice of codes |
| row 19 under both marks | the data does it | keep the one-piece model, drop the marks |
| row 19: row 3 higher, row 5 lower, as in the trial | the list shares parts, one piece reads better | ask both kinds in one model: read in one piece, and look for a list where a shared part fits |
| score under 52.2 | too much was added | halve the added questions |

## 12. Cost and order

| | |
|---|---|
| tokens | 15,000 more a batch: 24 questions of about 615, from the mean sizes of 761 drawn pairs [counted]; +29% over the finished run |
| time | 43 s → about 56 s an epoch; 330 epochs 5.1 h, evaluation 0.3 h; **5.5 h alone on a card** [computed from measured speeds] |
| memory | 49 to 54 GiB → about 70 GiB. The card cannot be shared |
| making the data | table of marks and answers for 96,000 pictures of at most 150 cells; under an hour on 32 processors [guessed; 15,494 joinings took 57 s on 28] |
| control | another 5.5 h |
| best setting, later | 12 to 13 h [guessed] |
| code and tests | about two hours of an agent's work, most of it running tests [guessed] |

**Order**

1. `neo_on_arc_rearc_spliced_off_added_practice_s42` (section 19 of the report, prepared, GPU 0). It asks something else, whether practice costs score in the best setting, and needs no waiting for this one.
2. This run on the next free card. `neo_on_arc_rearc_spliced_off_s43` may be stopped for a more urgent run according to section 19; that is the main session's decision.
3. The control, at the same time on a second card, else directly after.
4. The best setting, if row 3 or 5 passes. It uses what 1 taught about adding practice.

**If only one more run were possible**, I would take run 1 when the question is the score, and this one when the question is why codes stay names of whole tasks.

**Code still missing**

| | state |
|---|---|
| reading a second grid beside the picture | done and tested: `parts/sequence/mdlarc_neo_two_grids.patch`, switch `MDLARC_NEO_TWO_GRIDS`; off = token for token the old tree |
| token "empty" | 15th token: one row more in the embedding and the output layers. Worked in the trial. In the tree the network must be created with 14 rows and then widened, so that the start stays the same as the finished run's |
| marks may only hold the picture's own colours | a mask when marks are decoded; missing |
| question source | `two_grids.py` takes any object with `draw(seed)`; the object for the three question kinds, its table and the kept-back lists are missing; `pilot.py`, `across.py`, `natural.py` are the drafts |
| loss divided by the original tokens | exists in `mdlARC_neo_added`; joining both patches is missing and needs the same tests |
| running a list with marks in it, reading an ARC task into a list | missing; extends the tools in `chain/lists` |
| measuring rows 1 to 16 | `pilot.py` measures 1 to 11 by teacher forcing; 12 to 16 missing |
| launcher, resuming, one-batch comparison with the finished run | missing |

## 13. A later version without hand-written solutions

The solutions give three things. Each needs a replacement:

| from the solutions | replaced by | what is known |
|---|---|---|
| which cells were chosen | the model's own "what stands between", kept only when the two steps then reproduce pairs it was not shown | small world: marks known for 10% of questions and own guesses for the rest gave 84.5 / 86.7 on rules never met. Known for only 22 of 108 rules: 42.5 [read] |
| the choices | choices we can generate without tasks: by colour, size, shape, place | not tried |
| many partners | a found choice before every act already learned, on any grid | not tried; the dose inside this run tells whether partners matter at all |

The run is built so that this can be tested by one number: the share of questions whose marks are given (here 100%).

## 14. Doubts and debts

- One seed. A pass needs a second seed before it is written as a finding.
- A step has six codes. Whether one code would be enough is not asked. In the small world one code a step was as good and gave the same act the same code in 90 to 95% of cases, against 17 to 51% with two [read]. If row 13 fails, that is the first thing to try.
- "The marks are enough" was counted on up to 8 or 16 grids a joining, not proven.
- Two choices often coincide on small grids. Every test must drop such questions; in the trial I did not.
- 116 of 400 tasks do not come apart this way at all. Several colours assigned at once, the place where NEO loses most, is not touched by this run.
- Lists longer than two are only tested, not practised: a bank operation before or after a joined rule. Expected about the product of the steps.
