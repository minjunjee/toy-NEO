# Making stored tasks useless: lend two codes, practise what is lent

24 December. **Measured** = I ran it in the small world. **Read** = from the project's own files. **Guess** = neither. Nothing was trained on ARC here.
Terms: a *turn* is a rotation or a flip, an *exchange* swaps two colours, *joined* = a task's rule and then an operation, *never met* = a pair of task and operation that no training sequence had.

## 0. In short

1. Lending does not bite on ARC for two reasons, and both come back in the small world.
   - **Wrong place.** Today an operation lends code 1 to iteration 1. A turn is carried out there, but an exchange is carried out in the last iterations.
   - **Too little practice.** Operations shown and asked alone are 3% of the tokens. Turns are half learned, 4 codes serve 7 turns, so there is no code to carry.
2. The design: an operation lends its FIRST and its LAST code, the task's codes stand between them. The asked rule is never on the demonstrations. Short sequences practise the operations alone, and for the first fifth of the training only that.
3. Small world, never met, whole answer right: turns 84 to 91%, exchanges 87 to 91% (three seeds). Today's lending: 2 to 3% and 28 to 38% (two seeds). The cost: the tasks' own rules fall from 85 to 76% right, 3 points of it from practising first.
4. The control with the same data and no lending does as well when ALL codes of the operation are handed over (62 to 94% and 94 to 95%). So the data makes an operation carry. What lending adds is that ONE code carries it, in most seeds.
5. **What no arm changed: the tasks' own rules stay whole names.** Changing the last step of a task's own rule worked in 0 to 6% in every arm. This pressure makes operations shared. It does not take tasks apart.

## 1. Why it does not bite yet

| never met, turns / exchanges | ARC (read) | small world (measured), seed 0; seed 1 |
|---|---|---|
| today's lending, code 1 first | 11.4 / 1.2 | 2.6 / 38.0; 1.9 / 28.1 |
| the same data, all codes side by side (`spliced_off`) | 15.1 / 61.5 | 12.2 / 89.8; 1.2 / 89.8 |
| turns alone, right | 54 | 15 to 29; 5 to 6 |
| different first codes for the 7 turns | 4 | 4; 4 to 5 |
| last step of a task's own longer rule changed | 1 of 47, side by side 3 of 36 | 3.7%; 4.5%, side by side 0.1% |

So the small world has ARC's failure: own rules are recalled (81 to 86% right), the lent code does little, turns fail in both forms, exchanges pass only side by side. One difference: with today's lending exchanges carry partly there and hardly on ARC.

**Where an operation is carried out.** Control with practice, never met; another operation's code at one place, the rest as it was (measured, seed 0; seed 1 agrees):

| replaced | turn: own answer / the other's | exchange: own / the other's |
|---|---|---|
| nothing | 91.2 / 0.0 | 93.2 / 0.0 |
| place 1 | **0.0 / 84.6** | 92.8 / 0.0 |
| place 3 | 91.3 / 0.0 | 11.3 / 4.2 |
| place 4, the last | 91.5 / 0.0 | 38.6 / 0.4 |

On ARC the code at place 6 alone decides which exchange is made: 64.2% follow it (read). Why (guess): the answer is written cell by cell. A turn says which cell to look at, so it comes first. An exchange renames the colour that was found, so it comes last.

**What is not the reason.** Sequences whose demonstrations already show the asked rule ("whole") let the model ignore the code: on ARC the own and a wrong code give 37.3 and 35.9% (read). But taking them out with nothing in their place did not help (exchanges 28.0 against 41.7%, one seed). They take room, I found no other harm.

## 2. The mechanism, one example

Task A paints the biggest object. Operation o swaps red and blue. Six iterations.

1. Show the pairs of A as they are. Each writes six codes, a1 to a6. None shows o.
2. Show one to three pairs of o alone, on grids of OTHER tasks. Each writes o1 to o6.
3. Put one program together:

   | iteration | 1 | 2 | 3 | 4 | 5 | 6 |
   |---|---|---|---|---|---|---|
   | pairs of A | blank | a1 | a2 | a3 | a4 | blank |
   | pairs of o | **o1** | blank | blank | blank | blank | **o6** |

4. Ask a new input of A. The answer is A, then red and blue swapped. No demonstration shows this rule, so no name for it can be looked up. The swap can only come from o1 or o6.
5. Practice: two pairs and one question of an operation alone, grids of at most 64 cells, all codes in their usual places.
6. Order: in the first fifth of the epochs every changed sequence is an operation alone. After that every changed sequence is joined. Practice runs all the time.

**Tensors.** `code_place` [pairs, 7]: column 0 is the blank, column t says which row of the pair's own program iteration t reads. A pair of the task: [0,0,1,2,3,4,0], a pair of the operation: [0,1,0,0,0,0,6], then `read.gather(1, code_place)` as today. `practice` [answer tokens]: true on practice sequences.
**Loss.** Cross entropy of ordinary and joined answers as today, plus 4 x the cross entropy of the practice answers over the same number of tokens, plus the early losses and the codebook loss as today. No new term on the codes. Weight 4 because a practice answer has 41 tokens and an ordinary one 167.

**What the model is told that it was not told before.** Nothing new in kind: as in the finished run it is told which pairs show the operation and where a lent code stands. It is not told the operation's name, nor which of the two places to use. It found by itself: turns the first, exchanges the last.

## 3. How it could be cheated

| cheat | closed by | state (measured) |
|---|---|---|
| one name for "A with the swap" | it is asked, never shown | closed |
| ignore the lent codes | no demonstration shows the asked rule; test with another operation's codes | closed, in the design 0.0 to 2.0% right |
| the lent codes hold the task on whose grids o was shown | those grids come from other tasks, new each time; test with one fixed entry for all tasks | closed, fixed entries work as well as fresh ones |
| several turns on one code | practice, and practice first; count different codes | closed in 3 of 3 seeds, without practice first in 2 of 4 |
| the operation is spread over the two lent codes | nothing; test each code alone | **happened** for exchanges in 1 of 3 seeds of the design (the last code alone 36.7, both 87.3) |
| keep the two places for lent codes and go on naming tasks between them | nothing | **not closed**, see 0.5 |

## 4. Small world

3 x 3 grids, 6 colours, 160 tasks that can only be recalled (a private map of cells and of colours), 22 operations (7 turns, 15 exchanges). Each task keeps back 2 turns and 6 exchanges for good; 24 tasks end in an operation, and nobody says so. The programmer reads each pair alone and writes 4 codes from one book of 512. The executor writes cell by cell, the same two layers in each of 4 iterations. 10,000 updates of 512 questions, plus 256 short ones where practice is on.
Asked: one fixed entry a place (the commonest code of the operation shown alone) in the program of a task that never met the operation, the whole answer right, counted where the plain task is right. About 800 questions a number, so about 3 points either way. Seeds 0, 1 (, 2).

| arm | turns | exchanges | one code only: turns / exchanges |
|---|---|---|---|
| today's lending (code 1 first) | 2.6, 1.9 | 38.0, 28.1 | the same |
| + practice | 89.5, 89.1 | 41.7, 27.9 | the same |
| today's data, two places | 1.4, 1.8 | **83.3, 77.5** | 1, 2 / 25, 33 |
| first place, twice the joined sequences, practice | 91.8, 86.8 | 77.2, 64.4 | the same |
| two places, that same data | **2.6**, 89.8 | 90.3, 88.9 | 2, 89 / 91, 88 |
| two places, four times the joined, practice | 89.2, 64.8 | 91.2, 91.6 | 89, 65 / 91, 90 |
| **the design: that, practice first** | **84.1, 90.8, 85.7** | **88.6, 90.7, 87.3** | 84, 91, 86 / 86, 83, **37** |
| control, today's data, all codes side by side | 12.2, 1.2 | 89.8, 89.8 | 2, 1 / 0, 0 |
| control, twice the joined, practice | 90.5, 92.1 | 94.7, 91.1 | 65, 85 / 0, 0 |
| control, four times the joined, practice | 61.7, 94.4 | 94.2, 94.8 | 21, 84 / 0, 0 |

- The place mends the exchanges, practice mends the turns. Each does its own half and nothing for the other.
- Turns carry when they are right alone. In the two seeds of the two-place arms that lost them they were at 26% and 82% alone, else 98 to 99%. That is luck of the start, and it hits the control too (61.7). Practice first removed it in three of three seeds. The control was not run with practice first.
- Own rules right: today 83 to 85%, two places with four times the joined 78 to 81, the design 69 to 80, control on the four times data 75 to 83.
- Operations keep 3 to 4 entries in effect for a turn and about 2 for an exchange. One fixed entry works everywhere, but "one operation, one entry" does not hold exactly.
- Tasks that ARE an operation carry its first code in 39 to 72% of their pairs. Tasks that END in one: about 0%.

## 5. Other pressures of this angle, tried and not taken (one seed each, measured)

- **Swapping parts between two programs** (the rule shown behind another operation, the operation shown behind other rules): 76.0 / 64.3, against 91.8 / 77.2 for the same number of plain ones. An operation that is shown only behind a rule is never read (0%).
- **Two readings must agree** (task and operation shown together must write the operation's code and the task's codes). From the start: every pair writes one and the same code and nothing is learned, the cheapest way to agree. Switched on at 60%: no collapse and no gain. A joined rule read from its own demonstrations is right in 2.8% of the training questions, 2.5% without the agreement, and in 0.0 to 0.1% of new questions.
- **Lending a task's own code to another task** (rule B after rule A, B known by its code 1): 2.9% in training, 0.6% on met pairs, no better than a wrong code. One code does not hold a private rule here in this time. If it did, it would make the task's name more useful, not less. On ARC it needs the hand-written RE-ARC programs for the answers, which is more teaching than now. It is possible: for 46% of 8,000 random pairs of tasks the second program gives a usable result, and 86% of the tasks can be the second one. Ask the user first.
- **Selection and act as two lent codes**, each from pairs with other partners: combinations never shown 50.6% inside a task, met ones 70.4%, a wrong selection 0.1%, a wrong act 4.2%. No control and no second seed, so a hint only. A next stage once one operation carries.
- **Answering an operation alone from its code 1 only**: 80.4 / 82.9 against 91.8 / 77.2. Not needed.

## 6. The ARC run, about 4 and a half hours

`neo_on_arc_base_spliced_bracket_s42`: base setting, 330 epochs, seed 42, all else as `neo_on_arc_base_spliced_s42`.
`SPLICED=0.5, SPLICED_PLACE=bracket, SPLICED_KINDS=8,0,0, SPLICED_FROM=66, PRACTICE=0.5, PRACTICE_WEIGHT=4`

- **Code.** Draft in `arc/src`, difference in `arc/practised.patch` (80 lines in, 18 out). With all switches off, one real epoch is token for token that of the frozen copy (measured). With them on: joined sequences are twice today's number, those that hide the asked rule four times, and there are 2,722 practice sequences an epoch with all 7 turns and all 45 exchanges, none ambiguous. On a tiny network the ordinary loss is unchanged and the gradient reaches the codebook (checked before SPLICED_FROM was added, which only changes the data).
- **Time.** 10.6% more tokens than the control run, which took 4 h 05 min with scoring on a shared GPU. Largest batch 66,362 tokens against 58,927, so look at the memory first.
- **Still to do by whoever owns the repository.** The launcher must pass on the four new variables. `mdl_primitives.py` must ask the two-place form: draft in `arc/measuring.patch`, the placing checked by hand, the script not run.

**Early look, epoch 150.** Turns alone on unseen grids at least 45% (today 22.8 then) and exchanges alone at least 79%. Below that for turns, practice does not work on ARC: stop.

**Pass marks, set now.** Strictly never met, fixed codes:
1. Codes 1 and 6 around the task: turns at least 40%, exchanges at least 47%, another operation's codes at most 5%.
2. One code: only code 1 or only code 6 keeps at least 80% of that, for turns and for exchanges apart.
3. At least 6 of 7 turns and 40 of 45 exchanges have a commonest code of their own at the place that carries them.
4. Score not below 46.9%. "Higher" is not claimed from one seed.

Part of a pass: 20 points above today's lending, so turns 31 and exchanges 21.
Expected (guess): 1 passes for exchanges and is close for turns; 2 is the least certain; the last step of ARC's own longer rules stays under 10%.

**If it passes, the partner run** is the same data with `SPLICED_PLACE=off`. Without it a pass for turns belongs to the practice, not to the lending.
**If only the carrying matters** and not that one code does it, the safer first run is that partner: side by side already gives 61.5% for exchanges on ARC, and practice is what its turns lack.

## 7. What would refute it

- Turns and exchanges are right alone (80% and 95% or more) and joined exchanges stay under 10%. Then neither place, nor practice, nor number was the cause on ARC, and lending with codes held back should be dropped for programs side by side.
- The partner run does as well with ONE code. Then lending adds nothing.
- Turns alone stay near 54% with nine times the examples. Then the programmer cannot tell them apart on ARC, and the cause is not practice.
- The score falls below the line. The small world warns of it: own rules 85% with today's lending, 76% here. Then go back to a third of the sequences (`SPLICED=0.33, SPLICED_KINDS=6,0,2`: own rules 80%, exchanges 90.3 and 88.9 there).

## 8. Limits

- An exchange here always has its two colours on the grid, tasks are random maps, operations are whole primitives chosen by a person. The control gets 90% where ARC gets 61.5%, so expect less on ARC.
- The design was chosen after seeing the small world. The three seeds of the last arm are the only ones run after "practice first" was fixed, and its cost for own rules was seen in all three.
- Taking the tasks' own rules apart needs another pressure. Nothing in this folder does it, and the reading of a rule with an operation behind it (at most 2.8%) is where I would look first (guess).

Files: `world.py`, `measure.py` (small world), `world2.py` (selection and act), `check_off.py`, `offsteps.py` (the control asked fairly), `chains.py`, `show.py`, `out/` (all logs), `queue.log` (every run in order), `arc/`.
