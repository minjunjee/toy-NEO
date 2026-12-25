# Codes for colours: what is true, and what to train next

25 December 2026, 09:54 KST. **Measured**: a network was run by me. **Colleague**: measured by one of the three. **Counted**, **read**, **guessed** as they say. Unless noted: the 400 training tasks, newly made grids that are in nobody's training data, one upright view, the most likely answer, 95% intervals over tasks. Codes are numbers from the model's book of 512.

## In plain words

The finding is right, but it is larger than we thought, and practice did not make it. The clearest example is in the model that never practised, `neo_on_arc_rearc_s42` (score 67.50):

| task | what it does | codes 1 to 4 | codes 5 and 6 |
|---|---|---|---|
| a5313dff | fills enclosed areas with blue | 198 198 198 198 | 507 381 |
| e73095fd | fills enclosed areas with yellow | 198 198 198 198 | 427 448 |
| 6cf79266 | covers empty 3 x 3 squares with blue | 92 92 92 92 | 507 381 |
| a8d7556c | covers empty 2 x 2 squares with red | 92 92 92 92 | 318 290 |

The first four codes say roughly what is done, the last two say the colour. Nobody told it this. Put another colour's codes, taken from other rules, in the last two places, and a5313dff is filled in that colour: all 14 of the grids it had right came out right in the new colour (drawn at random for each grid). Nine tasks end in 507 381 (blue), eleven in 318 290 (red), eight in 427 448 (yellow).

Three limits. The first codes name a *kind* of act; which rule it is, the grid decides. A colour can have two or three codes of nearly the same meaning. And one code holds one colour: a rule that paints two new colours usually loses one of them, and rules that name several colours are where NEO loses most.

**None of this has raised the score.** The model with practice has the same colour codes and scores 62.12.

## What stands and what does not

| claim | verdict | evidence |
|---|---|---|
| There are codes for colours, shared by tasks with different rules | **stands**, in all seven finished models that read one code an iteration | measured: colour codes taken from other rules paint the new colour in 78 to 95% of the questions that were right before; a third colour's codes 0 of 2,923 |
| One code for each colour | **wrong**: one to three neighbouring codes a colour | colleague; measured (blue: 381 in 50 tasks, 371 in 9, 322 in 4) |
| Practice made them | **wrong** | the models without practice have them |
| 28 of 89 painting tasks have one | **far too low**: nearly every task the model can do | measured: works in 62 of 62 and 60 of 64 tasks with half of the grids right |
| 3aa6fb7a and 60b61512 are two rules that share "fill" | **wrong example**: one rule in two colours, and the printed codes were partly another view's | colleague |
| The first codes are the exact act | **wrong**: a kind of act | colleague: A's program does A's rule on B's grids in 1 of 65 pairs |
| In the base setting colours are only half exchangeable (56 to 74%) | **wrong, an effect of the test** | see below |
| Codes for directions; act joined with act; combinations never trained | **not found / not shown** | colleague; every task is trained in every colour |
| It helps the score | **no evidence** | 62.12 against 67.50, one seed each |

**The disagreement between the three, settled** (measured, one test for all). One colleague exchanged *every* place that changes with the colour (56 to 74% in the base setting), another only the last (94.6%). In the base setting the early codes name act and colour together, so another rule's early codes bring another act. At places 5 and 6 alone the base setting reaches 78 to 92%, near the best setting's 88 to 95%.

## How much of ARC is written in shared parts

Measured, except the column "same numbers" (colleague). Base setting: about 4 pairs a task. Best setting: about 1,000, and scaled grids.

| model | score | tasks it can do | another rule's colour works in | codes of 6 that change with the colour | two shared parts, same numbers | two shared parts, by what they do |
|---|---|---|---|---|---|---|
| base, two seeds | 50.5 (mean) | 23, 31 | 3 of 3, 8 of 8 | 5.2, 5.0 | not counted | 0, 0 |
| base with practice, two seeds | 52.5, 53.75 | 30, 38 | 9 of 9, 10 of 12 | 3.7, 3.9 | 4 (seed 42) | 4, 5 |
| base, practice before joining | 50.4 | 37 | 8 of 8 | 4.3 | not counted | 3 |
| best | 67.50 | 264 | 62 of 62 | 2.3 | 24 | **41 = 10.2% [7.5, 13.2]** |
| best with replaced practice | 62.12 | 252 | 60 of 64 | 2.0 | 7 | **40 = 10.0% [7.2, 13.0]** |

*Can do*: one fixed program is right on half of 16 new grids. *Another rule's colour*: painting tasks with half of the grids right, codes 5 and 6 from other rules. *Two shared parts*: codes 1 to 4 from one task and 5 and 6 from a second, both with other rules, do the task on 8 further grids, neither of the two whole programs does, and at most one other task in ten could give either part.

- **Practice did not cost shared parts.** The drop from 24 to 7 came from counting equal numbers: with practice the same blue is written 476 205, 460 205 or 314 205. By what the parts do, it is 41 and 40.
- **It is one tenth of ARC, and one kind of sentence**: 32 of the 41 and 37 of the 40 paint a colour that the input does not hold. Kind of act + colour.
- **Most programs are still one name.** In 193 of the 264 tasks (176 of 252 with practice) more than one in ten other tasks' last two codes do as well as the task's own: the first four carry the whole rule.

## What made them appear

- **The colour codes: neither practice nor many pairs.** They are in the base setting without practice, two seeds (measured), and at epoch 50 of both seeds of the practised best setting (76 and 77% at place 6, measured). What all these models have in common is that every task is shown in random colours, that each pair is read alone, and that an iteration reads one code. The first is the likely cause [guessed: no model was ever trained without it]. Models whose iterations read all six codes have them only in part (40 and 57%, colleague).
- **The act staying the same when the colour changes: many pairs a task.** Of six codes 5.2 and 5.0 change with the colour in the base setting, 2.3 and 2.0 in the best (measured). Practice alone gives 3.7 and 3.9, a part of the way. The best setting also adds scaled grids, so "many pairs" is not separated from that, and it has one seed of each kind.
- **Exchanges written as two colours: both together, on one seed.** This is the only part that needs `neo_on_arc_rearc_spliced_off_s43`.

## Why the base setting has one code for each exchange

Not because its programmer sees something else. In both settings the vector written for "swap red and blue", before a code is chosen, is a part for red plus a part for blue: ten colour vectors explain 99.4, 99.4 and 99.7% of the 45 exchanges at place 6, and each exchange is foretold from the other 44 (measured, base with two seeds and best). The difference is where the book has entries. The base setting put an entry on each of the 45 sums between epochs 50 and 150, 45 different codes at place 6, and the right one of them can be named from the other 44 exchanges in 45 of 45 and 43 of 45 cases. The best setting has entries only at single colours, 10 at place 6, so a sum is rounded to one of its two colours; place 5 rounds to the other one, and that only after epoch 250. So the 45 codes are not 45 unrelated names, and the text in section 13 should say so. **Why** the entries went to different places is not known. Practice is 23% of the base setting's sequences and 16% of the best setting's (counted); that seems too small a difference. That the acts of 1,000 pairs a task need the entries is my guess.

The rounding costs something wherever a rule names two colours. In ten tasks that paint two new colours the vector still holds both in 93 to 99.7% of the readings; the codes at places 5 and 6 together name both in 17 and 12% (measured, best setting without and with practice). Giving the finished model the unrounded vectors at places 5 and 6 brings only +2.4 points [-1.0, 5.8] on the 63 rules that name two or more colours. It never learned to read them, so this neither proves nor refutes the cost.

## What may be claimed

**Now:** NEO writes the colour of a painting rule in codes of its own that tasks with different rules share and that can be exchanged. Seven finished models, two settings. It is a kind of act plus a colour, not a rule never seen.
**Now, but only as "in these two models, one seed each":** in the best setting the act codes stay when the colour changes.
**After seed 43, by the four marks of section 18 as they stand:** that exchanges are written as two colours (marks 1 and 2). Marks 3 and 4 will probably pass and then say nothing about practice, because models without practice pass such tests too. Seed 43 also cannot settle the loss of score: `neo_on_arc_rearc_s42` has no seed 43 beside it.

## What to train next

Already running and right: `neo_on_arc_rearc_spliced_off_added_practice_s42` (practice added, not replaced). Its fourth mark (24 tasks or more) needs a second reading: by equal numbers practice lowers it even where the parts are as well shared. The mark stays; the count by what the parts do (`colour/final/table.py`, today 41 and 40) should be put beside it, and a value under 24 alone should not be read as "practice prevents sharing". What replaced practice cost is not in the colours: one fixed program on new grids falls from 67.5 to 63.6% (-3.8 [-5.9, -1.7]), and most clearly in the 231 rules that name no colour (-4.8 [-7.7, -2.1]; counted from stored answers). That fits "it took the place of the tasks' own questions", which is what the running training tests.

**1. A colour beside the act code, best setting, no practice.** Each iteration reads one code and one choice out of ten colours or "none"; the demonstrations are shown in other colours than the question, so a code that hides a colour is wrong. A colleague is building it (`argument/tree/DESIGN.md`).
- Why: of the 8.4 points by which one free vector beats NEO on trained tasks, 54% lie in the 63 rules that name two or more colours (counted from stored answers). There NEO is right on 34%, one free vector on 63%, the model without NEO on 77%.
- Why not in the base setting first, although it takes 3.5 hours: there these rules are right on new grids in 4%, with free vectors in 11%. The mark that matters could not be read.
- Cost: no extra tokens; 8.6 h for the control, so 9 to 10 h, one card, about 40 GiB.
- Control: `neo_on_arc_rearc_s42`, same tasks, seed and questions. Upper comparison: one free vector.

| | today | pass | fail |
|---|---|---|---|
| score, 400 evaluation tasks | 67.50 (one free vector 73.25) | 70.0 | under 67.5 |
| the 63 rules naming two or more colours, new grids | 34.3 (62.8) | 49 | under 40 |
| codes of six that change when the task is recoloured | 2.3 | 0.5 or less | over 1.5 |
| another colour put in: painted in it / in a third one's | 95.3 / 0.0 | 90 / 5 or less | under 70 |
| two new colours: both named in the program | 17% (10 tasks) | 60 | under 30 |
| two shared parts, by what they do (act code from another rule, any colour) | 41 | 60 | 41 or less |

70.0 is what free vectors gain in evaluation tasks with a new colour, 2.5 of the 6.6 points of the gap [0.6, 4.6] (counted by a colleague). I expect no more from colours alone [guessed]. Colours are then *given* as an alphabet, not discovered; that must stand beside every result. **A rise may be claimed only with seed 43 of this run and of `neo_on_arc_rearc_s42`**, 18 h more.

**2. Halves of ARC's own rules, each its own program, with the chosen cells written down between them.** `neo_on_arc_base_choice_then_act_s42`, designed and tried for 20 minutes by a colleague (`parts/DESIGN.md`).
- Why: longer rules do not come apart because nothing forces it. A practised last step exchanged in a longer rule works in 3 of 36, 0 of 37, 0 of 17 tasks; new joinings of practised halves in 2.8%; and each program is the name of a whole operation. I do not expect more practice of whole operations to change that [guessed]. Here "mark the largest object" and "fill its holes with red" are practised apart, each with many partners.
- What the trial says: with the halves shown by other rules, 18.4% against 6.8% in one piece; from the rule's own pairs, at most 14.4% against 20.4% in one piece (250 questions each). So writing down the chosen cells from a rule's own pairs is the weak place, and the run may fail there.
- Cost: 5.5 h alone on a card, plus the same for its control, the same rules asked in one piece; best started together. Two hours of building [colleague's guess].
- Marks: the 19 rows fixed there. The ones that decide:

| | today | pass | fail |
|---|---|---|---|
| pairing never met, halves shown by other rules | 1.1% (trial 18.4) | 50 | 25 |
| the same from the rule's own three pairs | 2.8% (trial at most 14.4) | 40 | 20 |
| only the last step of a longer ARC rule exchanged | 3 of 36, 0 of 37, 0 of 17 | 20% | 8% |
| score | 56.12 | 52.2, no rise expected | under 52.2 |

It serves the shared parts, not the score. It uses the hand-written solutions of the training tasks, which was allowed; what could replace them later is in its section 13. If only one run is possible, take the first.

## Failures and what I did not check

- My test of the number of shared parts was too slow; I stopped it once and its own time limit stopped it once. To finish, I counted only one cut (four codes and two) and, where more than 100 other tasks passed the first grid, judged by 40 of them. No count of what luck gives was made for it.
- The rows "another rule's colour" of the base setting rest on 3 to 12 tasks; its percentages above on 52 to 60 tasks with any grid right, 170 to 250 questions.
- The two-colour count rests on ten tasks.
- "Seven models" are two settings and seeds 42 and 43 of the same code. The best setting has seed 42 only, plus one look at seed 43 at epoch 50 (16% of the questions right). I ran none of the marks of section 18 on it.
- Not checked: any model without random colours; the best setting without scaled grids; free vectors on the exchanges; whether the colour codes are used in evaluation tasks. No answer of an evaluation task was used.
- The most likely answer was checked, not written out token by token; colleagues found the two agree in 1,156 of 1,175.
- Times of runs not yet trained are taken from finished runs of the same size. The trees of both runs are not finished; I did not review them.
- The marks of run 1 are my proposal. Those of run 2 are its designer's.

Scripts and raw output: `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour/final` (`colour.py`, `geometry.py`, `rounding.py`, `table.py`, `groups.py`, `tasks_colour.py`, `out/`).
