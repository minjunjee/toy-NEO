# A price for what a task needs beyond its relative

24 December, folder `pressure/price`. Marks: [M] measured by me today, [R] read in project files, [G] guess. "Entry" = a code of the shared book. "Changed demonstrations" = the task's pairs with one more operation carried out on every output.

## 1. In short

- The pressure: a code costs nothing if a RELATIVE has it in the same place, and lambda if it does not. The relative of "task, then turn" is the same task without the turn, on the same pair. The price is set in late (after 40% of the updates).
- Small world, same data in every arm, in the form the finished ARC run has (task and operation handed over side by side). One fixed entry of an operation, put into the program of a task that NEVER met the operation, gives the changed answer in: 62 / 62 / 62 / 61% with the price (four seeds), 0 / 2 / 2 / 1% without it, 0 / 1% with the same price against a wrong relative, 1 to 5% with weight decay, a length price or cheaper popular codes. In a larger world only 9 / 13 against 1 / 1 [M].
- It does not work alone. Without any lending it gives 3 to 4% on never met tasks (45% on met ones), and nothing in a larger world. Lending makes a code that works; the price makes the programs USE that code instead of six private ones.
- It reaches only operations for which the loader can make a relative. Rules that end in the operation by themselves stay names in every arm (0 to 9%) [M], and changed demonstrations of a new combination are not read better either.

## 2. Why not weight decay or a length price

Both are absolute. They ask how much a program or a network costs, never compared to what is known already.

- Weight decay taxes a weight that stores a name exactly as much as one that stores a turn. Decay 1.0 ruined the operations themselves (9 and 16% alone, 90 without it); 0.1 changed nothing [M].
- Length: 1,307 tasks times 52 operations is 16 bits as one name. As parts it is 10.4 + 5.7 = 16 bits. The name is as short, and it needs only ONE place. A length price therefore pays for names. Measured: it shortens programs (3.9 to 2.0 and 2.9 places that differ) and the entry works in 0.3 and 0.8% [M].
- "Popular codes are cheaper": the digits of names get popular, 0.1 and 0.2% [M].
- The CONDITIONAL price separates the two. Given the program of the task, "task + turn" as a new name changes all places (4.5 of 6 on ARC today for a turn, 3.8 to 4.0 for an exchange, run rules25 [M]). As a part it changes one. So it is 4.5 lambda against 1 lambda.

I first took "no new storage" literally: for half of the pairs (task, operation) the executor and the book were frozen. This FAILED: those pairs were simply never learned (7 against 89% for the others, one seed), and nothing carried over (0.0, 0.1%) [M]. Refusing storage does not say what to do instead.

## 3. The mechanism, with one example

Real programs of the small world, seed 1, 4 places [M] (the commonest program of each):

| demonstrations show | without a price | with the price (no lending) |
|---|---|---|
| task 20 | 16 16 16 16 | 22 122 77 123 |
| task 20, then quarter turn | 95 95 95 95 | 22 **63** 58 105 |
| task 20, then recolour | 69 69 69 69 | 22 **39** 58 105 |
| task 33 | 2 2 2 2 | 115 60 77 105 |
| task 33, then recolour | 0 0 0 0 | 115 **39** 58 105 |

Left: every combination has its own name. Right: 22 and 115 are the tasks, 39 is "recolour" in both.

Steps for a changed sequence:
1. The programmer reads each changed pair alone, as now, and picks its codes.
2. It also reads the SAME pair without the operation (the twin) and one to three pairs that show the operation alone. These readings are targets only: no gradient.
3. For every place: how likely is the changed reading to pick the twin's code there? How likely the code that the operation alone has there? The better of the two chances is free, the rest is charged. A code the TASK does not have costs a little on top, so that the task's own program is kept and only one place is given up.
4. The executor answers as usual. A new code is still possible: it is bought when it lowers the answer loss by more than lambda.
5. In half of the changed sequences the executor receives only the changed programs, so they must carry the operation. In the other half the operation is handed over beside the task, as in the finished ARC run.

## 4. Loss and tensors (ARC sizes)

    u     [P, 6, 32]    unit vectors of the P changed pairs before the nearest code is taken (with gradient)
    C     [512, 32]     the book, detached
    q     [P, 6, 512]   softmax(u @ C.T / T), T = 0.07 on ARC (0.1 in the small world, see section 7)
    twin  [P, 6]        codes chosen for the same pair without the operation, detached
    step  [P, 6]        commonest code of the pairs that show the operation alone, detached
    a = q at twin,  b = q at step                                   [P, 6]
    price = mean over P of ( L1 * sum_places(1 - max(a, b)) + L2 * sum_places(1 - a) )
    loss  = answer loss + book loss + 0.25 commitment + ramp(u) * price

The gradient goes only into the programmer's reading of the changed pair. The executor, the twin and the book do not feel it. L1 = 2.9 and L2 = 0.86 nats per code and answer in the small world, which is 0.6 and 0.18 of the natural price ln(128). With 512 codes: 3.7 and 1.1 nats per code and answer, divided by the answer's tokens like the answer loss. ramp: 0 until 40% of training, 1 from 50%.

Told to the model and not told before: which reading is the same pair without the added operation. As in lending already: which pairs show the operation alone. Not told: which operation it is, how many there are, that two tasks share one, which place it should take.

## 5. Small world

40 tasks (random permutation of 9 cells + colour map; 8 of them ARE an operation, 8 END in one), 8 operations, 2 kept back from every task, 5 colours, 128 codes of 16 numbers, 4 places, token by token executor, 12,000 updates. All arms of a seed see the very same sequences and the same extra readings. The entry of an operation is chosen on one half of the tasks and asked in plain programs of the other half, at one place fixed for all operations. Whole answers right, seeds separated by "/".

**Table 1. Side by side lending, the form of the finished ARC run.** This is the failure of ARC: plain 99.8, operation alone 98, changed demonstrations 93%, and yet no code carries anything.

| arm | seeds | entry, met tasks | wrong entry | **entry, never met** | code exchanged inside the changed program, never met | places changed of 4 | changed demonstrations read, met / never met |
|---|---|---|---|---|---|---|---|
| nothing added (control) | 1, 2, 3, 4 | 2 / 4 / 10 / 7 | 0 | **0 / 2 / 2 / 1** | 19 / 36 / 41 / 36 | 3.9 | 93 / 14 |
| **late price** | 1, 2, 3, 4 | 85 / 86 / 88 / 84 | 2 | **62 / 62 / 62 / 61** | 75 / 76 / 77 / 76 | 1.1 | 90 / 11 |
| late price, wrong relative | 1, 2 | 3 / 8 | 0 | 0 / 1 | 30 / 44 | 3.7 | 93 / 13 |
| late length price | 1, 2 | 14 / 16 | 1 | 2 / 5 | 40 / 52 | 2.0 | 93 / 14 |
| weight decay 0.1 | 1, 2 | 3 / 4 | 0 | 2 / 1 | 17 / 33 | 3.9 | 92 / 14 |
| popular codes cheaper | 1, 2 | 9 / 5 | 1 | 2 / 1 | 27 / 25 | 3.8 | 94 / 13 |

The price was set on the other lending form before; nothing was tuned on this table.

**Table 2. Other forms.** "own code first": the operation's code takes place 1 of the task's program (half of the changed sequences).

| arm | entry, met tasks | entry, never met | places changed of 4 |
|---|---|---|---|
| no lending, nothing (4 seeds) | 0.8 / 0.5 / 1.9 / 1.6 | 0.1 / 0.2 / 0.1 / 0.2 | 3.9 |
| no lending, decay 0.1 | 1.4 / 1.4 | 0.1 / 0.1 | 3.9 |
| no lending, length | 6.0 / 9.6 | 0.3 / 0.8 | 2.0 / 2.9 |
| no lending, popular codes cheaper | 0.7 / 1.0 | 0.1 / 0.2 | 3.9 |
| no lending, storage closed for half of the pairs | 0.7 / 1.4 | 0.0 / 0.1 | 3.9 |
| no lending, **price** (4 seeds) | 44 / 46 / 51 / 44 | **4 / 3 / 2 / 3** | 1.7 to 2.3 |
| no lending, price against a wrong relative | 10 / 10 | 0.5 / 0.2 | 2.6 / 2.9 |
| own code first, nothing (4 seeds) | 99.5 to 100 | 62 / 66 / 69 / 60 | 1.7 to 2.1 |
| own code first, **late price** (4 seeds) | 99.6 to 100 | 70 / 68 / 71 / 68 | 1.0 |
| own code first, late price, wrong relative (4 seeds) | 98 to 100 | 64 / 62 / 62 / 56 | 2.0 to 2.4 |

**Table 3. Larger world**: 100 tasks, 12 operations (gravity too), 3 kept back. Changed demonstrations are hardly learned here in 12,000 updates (21% on met pairs), like on ARC.

| arm (seeds 1 / 2) | entry, met tasks | entry, never met | changed demonstrations read, met |
|---|---|---|---|
| no lending, nothing | 0.6 / 1.1 | 0.1 / 0.1 | 21 / 23 |
| no lending, price (from the start) | 3 / 3 | 0.4 / 0.7 (one entry for all 12 operations: collapsed) | 16 / 15 |
| side by side, nothing | 4 / 2 | 1.0 / 0.7 | 20 / 23 |
| side by side, **late price** | 15 / 21 | **9 / 13** | 22 / 20 |
| side by side, late price, wrong relative | 3 / 3 | 0.5 / 1.2 | 18 / 20 |
| own code first, nothing | 20 / 47 | 8 / 28 | 32 / 33 |
| own code first, **late price** | 47 / 52 | **41 / 41** | 21 / 19 |
| own code first, late price, wrong relative | 29 / 20 | 14 / 8 | 26 / 28 |
| own code first, late length | 13 / 18 | 4 / 6 | 25 / 24 |
| own code first, decay 0.1 | 16 / 16 | 5 / 6 | 31 / 26 |

Here the code read from the operation shown ALONE works in 76 to 80% of never met tasks in every "own code first" arm. So lending makes the code. What the price adds is that changed demonstrations write that same code.

What failed, as it is
- Price from the first update: one seed of two stalled (changed demonstrations 36 instead of 93%, entry 17 instead of 66%). Three times the price without lending (one seed): slow and worse. Hence late and moderate.
- Changed demonstrations of a never met operation are read WORSE with the price: 4 to 10% against 13 to 14% (first world), 3.5 against 10 to 11% (larger). The price gives a code that can be put in by hand. It does not teach the programmer to find it for a new combination.
- In the larger world the changed demonstrations of met pairs are also read worse (20 against 32%).
- "Relative" = another task with the same operation, instead of the operation alone: 27 / 6% and worse (one seed).
- Pricing half of the operations and comparing with the other half does not work as a control: the unpriced half gains as much (55 / 47 and 69 / 77%).
- "Late" and the strength were chosen on seeds 1 and 2 with "own code first"; seeds 3 and 4 were run afterwards. One size of world each, permutations as tasks: far from ARC.

## 6. How it can be cheated

| cheat | seen? | what closes it |
|---|---|---|
| One code means "the operation this task has met here" and turns into another one elsewhere | YES. Price without lending: put into a never met task, the entry gives ANOTHER operation that task has met in 57 and 64% of cases | Only lending (4 to 8% left). So never run the price alone |
| Copy the twin and stay silent about the operation | YES in the larger world: with the late price only 0.6 to 0.8 places change, so at least a fifth of the changed programs do not mention the operation. ON ARC TODAY WITHOUT ANY PRICE: in the finished side by side run 2.7 of 6 codes change, but the changed demonstrations' own program is right in 5% [R], because the operation is handed over beside | Half of the changed sequences without the operation beside; price moderate; count silence, not only changed codes |
| Move vectors a little so that all codes flip | not possible | The chance to KEEP a code is charged, not a distance |
| Write the operation in several places | allowed, costs L2 each; 1.0 places in the end | not needed |
| Few codes in use altogether | from 100 to about 32 codes without lending; 83 to 97 with it | lending; restart of unused codes stays on |
| Rule without a relative keeps its name | YES, 0 to 9% in all arms | Not closed. It needs relatives for real rules: the hand-written programs without their last step |

## 7. Smallest test, before any long run

1. In the small world, done: tables above, about 12 minutes on a tenth of a GPU for 8 models.
2. Temperature, done on the two finished ARC runs [M]: the chance that a pair gives to its OWN code is 0.21 and 0.19 at T = 0.1 and 0.54 and 0.50 at 0.05. In the small world it was 0.38 at T = 0.1 before the price (the price itself raises it to 0.94). The same start on ARC needs T of about 0.07. With 0.1 the price would be blunt there. Only one temperature was tried in the small world.
3. Three epochs of the ARC run with the price on from the start: places changed must fall while the loss of changed sequences does not rise by more than 5%. Then start again with the late price.

## 8. One ARC run of about 4 hours

`neo_on_arc_base_priced_s42`: base setting, seed 42, 330 epochs, the sequences of `neo_on_arc_base_spliced_off_s42` (33% of the known tasks' sequences, same private draws). Two changes: in half of the sequences with changed demonstrations the operation's own pairs are read but not handed over; and the price on all of them, from epoch 132, full from 165. Twins for at most two pairs a sequence. Time: 3 h 48 min + 16 min evaluation for the old run [R], about 5% more for the twins [G], so 4 h 15 min.

Controls, both finished: `spliced_off_s42` (same sequences) and `rules25_s42` (changed programs always on their own, no price). A run with the first change alone does not exist. The small world's control HAS that change (table 1), so there the gain is the price alone.

Today's values [R: project's test on unseen RE-ARC grids of training tasks; M: my `arc_base.py`]:

| | spliced_off | rules25 |
|---|---|---|
| places an added exchange changes, of 6 [M] | 2.6 to 2.8 (silent) | 3.8 to 4.0 |
| places an added turn changes [M] | 2.8 | 4.5 |
| changed demonstrations' own program, exchange never met [R] | 5.3 [1.6, 10.9] | 28.6 [19.5, 38.3] |
| ONE entry of an exchange put last, never met, strict [R] | 1.8 [0.0, 4.2] | 10.4 [3.9, 18.4] |
| the same, last two places [R] | 13.2 [7.0, 19.4] | 16.1 [9.7, 23.3] |
| exchanging place 6 inside the changed program, never met [M] | 3.0 [0.6, 6.3] | 19.7 [12.5, 27.0] |
| whole program of an exchange beside the task [R] | 61.5 [50.1, 72.4] | 5.7 |
| ONE entry of a turn, first or last [R] | 0 to 0.4 | 0 to 0.4 |

Marks, fixed now. The place is chosen on one half of the tasks and counted on the other; tasks are drawn again for the intervals; only pairs that never met the operation, strict.
1. The price acted: an added exchange changes at most 2.0 of 6 places AND the changed demonstrations' own program is right in at least 20% (so it is not silence).
2. PASS: ONE entry of an exchange in one place of a plain program: at least 30%, lower end above 18.4; the entry of another exchange at most 2%.
3. Nothing broken: whole program beside at least 50%; score not under 46.9 (the project's stop line). No gain in score is promised.
4. Turns: reported, no mark. I expect under 10% [G], since a turn is spread over all six codes and three quarter turns still share them.

What refutes it
- Mark 1 met and mark 2 under 18.4: programs do become "task + one code" and the code still means something else in every task. Then the price only buys homonyms on ARC and should be dropped, also at other strengths.
- Mark 1 not met: more than 2 places still change (price too weak) or the programs are silent (too strong). This says nothing about the idea. One repeat with twice or half the price, not more.
- Mark 2 between 18.4 and 30, or passed: the missing control (first change without the price, 4 hours) before anything is claimed, then seed 43.

My expectation [G]: mark 2 passes with a chance of about 40%. For it: rules25 already keeps the exchange at place 6 by itself. Against it: ARC is closer to the larger world, where the same form gave only 9 and 13%. If the form "own code first" is preferred for its better numbers there: on ARC that form alone already failed (exchanges 1.2, turns 11.4% [R]). A pass would show shared codes for operations the loader adds. It would not yet show them for the rules ARC itself has.

## 9. Files

`world.py` (all arms), `run.sh`, `arms_*.json`, `probe.py` (entry chosen on the other half of the tasks), `probe2.py` (what the wrong answers are, example programs), `toy_q.py`, `tab.py`, `arc_base.py` and `arc_q.py` (read two finished ARC runs), results in `out/`. Run letters: F, G, I first world; M, N table 1; H, K, L larger world; A to E earlier versions.
