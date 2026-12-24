# A NEO whose program is a list of operations of any length

24 December 2026, 19:40 KST. Nothing in this design has been trained yet.
Marks: [M] measured today by one of us on a trained run, [C] counted or calculated, [R] read in a report, [G] guess.
All [M] numbers about chains come from ONE run and one seed (`neo_on_arc_base_spliced_off_s42`) unless something else is said.

## 1. The design in short

1. A program is a list of operations. The list may have any length.
2. One operation is the six codes that one reading of a pair gives. All six are read together, in every iteration. The six iterations are the depth of thought for one operation, not the length of the program.
3. Between two operations stands a grid, written down as symbols. The same network is then started again with that grid and the next operation's codes.
4. A list of length 1 is therefore exactly today's "all six" model (55.7). Longer lists need no new network code: running the network twice is enough.
5. The first run changes only the training data. All changed sequences (23% of the total) become practice of ONE operation on a grid of another task. Half of them use today's 52 operations, half use the new bank of 5,902.
6. How the programmer splits an ordinary task into a list is learned after the run, in under 30 minutes, by a copy of the reader. This part can be tested tonight, before any 4-hour run.

**The most important limit, counted for this design.** Few ARC tasks can be written this way. With our hand-written operations and only a grid handed on, 42 of the 400 training tasks have a list that needs two or more operations and is right on new grids. In only 8 to 10 of them is every operation also used by another task; in about 26 at least one is. (Section 7 has the table.) So this design can show that shared operations exist and can be joined. It cannot by itself write most of ARC as lists, and I do not expect it to raise the score in the first run.

## 2. What an operation is in codes

**Decision: one operation = six codes, one from each place, summed after each place's own write matrix (`PROGRAM_READ=all`). No separate slots for act and attribute.**

Evidence against separate slots in the first run:
- In the small world, a model that was TOLD which code is the act and which the attribute put new combinations of act and direction together in only 14.0%. For colours it was 74.1%, partly thanks to a hard-wired colour pointer. Whole codes, practised in turned and recoloured views, reached 94 to 97% there. [R, attribute/runs/verdict.md; 16 of 24 runs of one split are still missing]
- The six places already come apart without being told. An exchange of two colours is a shared "exchange" code in places 1 to 5 and its own code at place 6. This was clean in one run (99.6%) and less so in another (80.0%). [M]
- Separate slots need new network code.

Evidence for parts: a vocabulary chosen on half of the tasks writes 22% of the other half with whole operations, 38% with act, attribute and selection apart, and 63% with every part apart. [C] So parts are worth having. That is why the first run MEASURES them: the bank keeps back 1,008 usable operations whose parts are all practised but whose combination never is. If those fail, separate slots are the next change.

An operation does not have to need all six codes. A turn needs one code, an exchange two. [M] The other places are then redundant, not wrong.

## 3. What the executor reads

Only two things: the current grid, and the codes of the current operation. Not the original input, not a hidden state of the step before, not a step number.

- **Why a grid.** Two exchanges read side by side in one run are right in 10.7%. The same two with a grid between them are right in 99.9%. After six exchanges the chain is still right in 100%. [M]
- **Why nothing more.** A free hidden context was used by the toy models to hand the answer through, and showing the original input at every step hurt new combinations (16.5% against 79.9% with only the current grid). [R]
- **What this costs.** 181 of the 400 hand-written programs lose something at some cut: a selection, the original input, a value, or a second grid. [C] For 77 of them another list with only grids exists. The rest stay at length 1.

Because later steps see only the grid, changing one operation cannot touch the steps before it. That property is built in, not learned.

## 4. What is trained on what

Base setting: 5,445 sequences an epoch, 330 epochs, about 1.8 million sequences. [R, C]

| share of all sequences | content | change from the control |
|---|---|---|
| 25% | demonstrations of the evaluation tasks, plain | none |
| 52% | the known tasks, plain | none |
| 11.6% | one of the 52 operations alone (7 turns, 45 exchanges) | control: 5.8% |
| 11.6% | one operation of the bank alone | control: 0 |
| 0% | "apart" and "whole" (a task and an operation glued into one program) | control: 17.4% |

- A practice sequence shows the operation in one to three pairs on grids of OTHER tasks and asks for it on an input or output grid of THIS task. It is an ordinary sequence: no name, no flag, no mark that it is practice.
- The glued kinds are dropped because a grid between makes them unnecessary. They are three quarters of what the control changes. [R]
- Per operation this gives about 4,000 sequences for each of the 52, about 35 for each bank operation and about 420 for each kind of bank operation (500 kinds). [C] The 35 is thin. This is the main reason the run could fail.
- **Grids in between.** During training the executor only meets true grids: inputs and outputs of ARC tasks. It never needs a grid from the middle of an ordinary task. Exchanges and turns 2, 4, 5 run on WRONG grids are still right in 98 to 100%, so written grids are safe to continue from. [M]
- **Protected.** The plain visits stay as many as in the control. An older run that gave half of the batch to transformations halved the accuracy on ARC training. [R]
- **Kept back**, as today: each task never meets one kind of turn, and 72 of the 400 tasks never meet an exchange. [C]

Checked on the CPU [C]: 1,500 of 1,500 draws from the bank on ARC grids succeed; median 0.6 ms, 95% under 4.3 ms, slowest about 250 ms; median 512 tokens, largest 1,848. The bank numbers the turns as the training code does.

## 5. How the programmer writes a list, and its length

The codes of an ordinary reading do not show the operations inside. For a pair made of two steps, the true operation is among the first five guesses in 0.8 to 5.9%, against 10 to 12% by chance. [M] So the programmer has to be trained for it.

**The reader of the first operation.** A copy of the trained network gets a pair (first grid, last grid) and writes the codes of the FIRST operation only. The executor stays frozen. It is trained on three kinds of made pairs, equally often:

| made pair | first operation |
|---|---|
| x to b(a(x)), two practised operations | a |
| x' to y, where a(x') = x and (x, y) is an ordinary pair (a is one of the 52, which can be undone) | a; the rest is the task's own rule |
| x to a(x) | a |

The label is not a name. It is the six vectors the SAME network writes when it reads operation a alone on other grids. It is trained on half of the training tasks and tested on the other half.

**Writing the list.**
1. Each demonstration proposes a first operation (at most five proposals).
2. The executor runs each proposal on all demonstration inputs and writes the grids.
3. The pairs (written grid, last grid) are read again: once by the ordinary reader ("the rest is one operation"), once by the reader of the first operation ("there is more").
4. This repeats until the written grid equals the last grid, or the ordinary reading finishes the list.

**Length** needs no stop code. A list ends when nothing is left to do. The executor sets no limit; the search stops at three operations, because lists that fit the demonstrations are right on the test pair in 93, 75, 61 and 38% at lengths 1 to 4. [C]

**Which list is accepted.** The one with the lowest total number of bits:

    bits = sum over its operations + sum over judging pairs of -log2 p(answer | list)
    an operation that occurs in practice on three or more tasks:  -log2 of its share of practice, about 12.6 bits
    any other operation:                                          54 bits (six codes out of 512)

Fit alone cannot choose: with the 52 operations, 127 of 380 tasks had a split that explained every demonstration, but it was right on new grids in 14.3%, against 26.5% for the straight program. [M] The price makes a private operation dear and a shared one cheap. Two shared operations cost 25 bits, one private program 54, one shared plus one private 67. So a split that is half private is taken only if it explains the judging pairs better by at least 13 bits.

**Judging pairs must not have been trained on.** The executor recognises trained grids (5.3 false explanations a task on trained grids, 0.2 on new ones). [M] The training tasks have 16 unseen RE-ARC pairs each: 4 judge, 12 measure.

## 6. What makes an operation shared and not a task's name

| pressure | where | strength |
|---|---|---|
| **Another task shows it.** The operation is shown on grids of other tasks and asked on this one, so a task's name cannot answer. | training, 23% of the sequences | strong for practised operations; says nothing about ordinary tasks |
| **The price.** A shared operation costs 13 bits, a private one 54. | choosing a list, after training | decides which split is taken |
| **Pairs it has not seen.** A list has to explain unseen pairs. | choosing a list | removes accidental splits |
| **Explained by running.** Pairs are grouped by which program explains them when it is run, without names. | after training, 10 to 25 min | separates operations that share codes; the four turns went from 14.1 to 41.2% [M] |

There is NO pressure in the first run that makes the codes of an ordinary task's plain visit shared. That is a gap. The natural second step is to put the steps of accepted lists back into training as practice. I would do it only if the first run shows that accepted lists are right.

"The four turns" are both quarter turns and both diagonal flips. The model writes the same six codes for all four.

## 7. How much of ARC this can write at most

Counted with our hand-written operations [C]. "Shared" means used by at least one other of the 400 training tasks. Script and output: `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/chain/design_counts/count_shared.txt`.

| of 400 training tasks | right on the task's own pairs | also right on new grids |
|---|---|---|
| have a list, any operations | 231 | 122 |
| have a list, bank operations only | 159 | 99 |
| need two or more operations (bank only) | 115 (56) | 42 (29) |
| ... and at least one is shared, in the smallest vocabulary found | 83 (43) | 26 (19) |
| ... and all are shared: in that vocabulary, to the most possible | 24 to 51 (16 to 24) | 8 to 10 (7 to 8) |

If directions and colours are not told apart, the last two rows on new grids become 36 (27) and 15 to 22 (12 to 14). The model may find operations we did not write, so these are guides, not hard limits. They do rule out a goal such as "20% of ARC written with several shared operations".

## 8. At test time

- **Official score:** the length-1 form, evaluated exactly as today (80 views, about 2.3 s a task). [M]
- **Lists are reported for the training tasks only.** The demonstrations of the evaluation tasks are trained on, so they cannot judge a split, and their answers may not be used.
- **Cost of looking for a list:** three demonstrations and two steps need about 24 short grids, roughly 1 s a task in one view. [C, scaled from 33 grids in 1.1 s] The full search over 52 operations took 9.6 s. [M]

## 9. What the model is told that it was not told before

1. **The choice of the bank's operations.** This is the largest hint. The operations are ours, picked by counting on the 400 training tasks, partly with the help of the hand-written RE-ARC programs. Those programs are never used as labels.
2. That a practice sequence consists of one operation. It is not marked as such.
3. For the reader of the first operation: that a made pair has two steps, and what the first one alone looks like in codes.
4. In choosing lists: 4 extra unseen pairs for each training task.

Not told: names, the number of operations, which sequences share an operation, or how an ordinary task is split.

## 10. The first run, its gates and its control

**Gate A, costs no training.** The control below has to carry operations at all in the all-six form. When it ends, run `after_all6.sh` (about 35 minutes). If exchanges after a never-met task are under 90%, reading all six at once breaks carrying: do not start the run. At 19:38 the control was at epoch 89 of 330 with about 2 minutes an epoch, so it should end near 04:00 KST, not at 21:30 as written in the notes.

**Gate B, 25 minutes of training on at most 12 GiB, possible tonight on `neo_on_arc_base_spliced_off_s42`.** Train the reader of the first operation with the 52 operations. Test on tasks of the other half: the codes read from a two-step pair are run on a new grid and must give the first operation's answer there, for at least one of three demonstrations. The untrained reader is asked the same questions for comparison.
- 80% or more on exchanges and turns 2, 4, 5: go on with lists.
- Under 40%: this programmer does not work. The training run is still useful for carrying and chains, but no list criterion can pass; redesign the programmer first.
- Between: go on, but repeat gate B on the new run before judging lists.

**The run: `neo_on_arc_base_alone_bank_all6_s42`.** Base setting, 330 epochs, seed 42, `SPLICED=0.33 SPLICED_PLACE=off PROGRAM_READ=all`, from a COPY of `mdlARC_neo_spliced`. It needs one GPU with 57 GiB free. Alone on a GPU it takes about 3.7 hours plus 16 minutes of evaluation (38 to 41 s an epoch). Beside other jobs, as now on GPU 0, it takes about three times as long. [M]

New code [G on the lines]:

| file | change | lines |
|---|---|---|
| `spliced_programs.py` in the copy | only "alone"; half of the draws from the bank; new value of `FORMAT`, so that no evaluation mixes up checkpoints | 15 |
| copies of `bank.py`, `ops.py`, `kinds.py`, `bank_index.npz`, `fast.so` | `after(...)` gets a filter for the operations kept back from a task | 5 |
| reader of the first operation, from `read_ft.py` | new made pairs, new test | 60 |
| list search with the price, from `chain_greedy.py` | propose, run, read again, add up bits | 100 |
| the network, the loss, the evaluation | none | 0 |

Sketch of the data change (NOT run; only the draws themselves were tested):

    def spliced(dataset, task, shown, target, visit_seed, share, iterations, place="off"):
        rng = random.Random(visit_seed)
        if rng.random() >= share or not shown or not known(dataset, task): return None
        kept, none = kept_back(task), without_exchanges(task)
        if rng.random() < .5:
            grid = target[rng.choice(("input", "output"))]
            got = bank().after(grid, rng.getrandbits(48), task,
                               skip=lambda o: o[0] == "turn" and o[1] in kept or o[0] == "exchange" and none)
            if got: return [pair(p) for p in got["shown"]], dict(target, **pair(got["asked"])), None, True
        ...  # else today's "alone" branch, unchanged

**Control: `neo_on_arc_base_spliced_off_all6_s42`, already training.** Same network, seed, share and changed tasks. It differs in two things at once: it has no bank operations, and 6 of 8 changed sequences are glued. So a difference between the runs cannot be blamed on one of the two. For the score there is also plain all six (55.7, two seeds).
A second control is worth 4 hours only if the run passes: the same number of draws from operations that no training task uses. It tells whether the choice of operations matters or only the amount of practice.

## 11. Criteria, fixed now

Every percentage is right answers on unseen grids, at least 200 questions a group, 95% interval over tasks.

| question | today | pass | fail |
|---|---|---|---|
| **1. Carrying**, one operation on the true answer of a task that never met it | | | |
| exchanges | 100% (57 questions) | 95% or more | under 90% |
| turns 2, 4, 5 | 100% (29) | 90% or more | under 80% |
| the four turns, after grouping by running | 7.5% raw (40); 41% grouped | 50% or more | under 30% |
| the same with another operation's codes | 0 to 1.5% (codes laid side by side, older test) | 5% or less | over 10% |
| practised bank operations | not known | 50% or more | under 25% |
| kept-back combinations of practised parts | not known | 30% or more, and at least half of the practised rate | under 10% |
| **2. Chains** | | | |
| six exchanges | 100% | 95% or more | under 85% |
| six operations of all 52 | 27.8%; 34.5% grouped | 40% or more | under 28% |
| two bank operations | not known | at least the product of the single rates less 5 points | product less 15 |
| **3. Ordinary training tasks** (a task counts if its list is right on 6 of 12 unseen pairs) | | | |
| list made only of practised operations, any length | 0 | 30 tasks or more (guide: 99) | under 10 |
| two or more operations, at least one of them in another task's list too | 0 | 8 tasks or more (guide: 19) | under 3 |
| accepted lists against the straight program, same tasks | 14.3 against 26.5% | not lower | more than 5 points lower |
| made pairs of ONE operation that get split anyway | not known | 5% or less | over 15% |
| **4. Changing one operation** | | | |
| made two-step programs, first or second one changed, 500 questions | not known | the answer is exactly the changed one in 50% or more | under 25% |
| last operation of an ordinary task's list changed | 3 of 36 (8%) in one-piece programs | 40% or more, lower bound over 20% | lower bound under 5% |
| either of these with a third operation's codes | 0 of 137 | 5% or less | over 10% |
| **5. Score, length 1, two answers** | NEO 50.5, all six 55.7 | 52.2 or more = nothing lost | under 46.9: stop |

Notes:
- 52.2 is 55.7 less the 3.5 points that one paired comparison is uncertain by. "The score rose" may be said only with two seeds and an interval above 0.
- 40% for six operations follows from 50% for the four turns: 0.85 a step gives 38% if the steps were independent, and the real chains do somewhat better. [C]
- Tasks in which EVERY operation is shared are reported without a threshold, because the guide is only 7 to 8.
- In question 4 the expected answer comes from our own reference of the bank operation, run on the grid in between. It is used for measuring only.

**What to do with the outcome**
- 1, 2 and 5 pass, 3 fails: the operations are real but ordinary tasks do not use them. Work on the programmer and the price, not on the executor.
- Bank operations fail in 1 while the 52 pass: too many operations for the practice they get. Repeat with the few hundred operations that two or more training tasks use.
- Kept-back combinations fail while practised ones pass: codes are names of whole operations. Then try separate act and attribute codes.
- All pass: put the steps of accepted lists into training, run the second control and a second seed.

## 12. Which of the user's points this meets

| point | met? |
|---|---|
| A program must not be forced to six codes | **Yes** for the number of operations. **No** inside one operation: it still has six codes, though several may be redundant. |
| One operation may be several codes; the unit is a question of scale | **Yes** |
| Practise single operations apart, a lot | **Yes**, from 5.8 to 23.2% of all sequences |
| State between steps is a grid | **Yes** |
| ... perhaps with a small context | **No**, because of the hacking seen in the toys. 181 hand-written programs would want one. |
| Codes at the level of primitives, shared between tasks, unnamed | **Partly.** Shared and unnamed for practised operations, but we chose them. For ordinary tasks it is what criterion 3 tests, and the count says it will be a minority. |
| Codes for attributes beside codes for acts | **Not built, measured** with the kept-back combinations |
| One unseen step must not make the whole task unseen | **Yes where a list is found:** the other steps still run. **No** where the task stays at length 1. |
| The right pressure comes first | **Partly.** Strong for practised operations. For ordinary tasks it acts only when a list is chosen, not in training. |
| Raise the ARC score | **Not claimed.** The first run is designed not to lose score. |
| Joint or continual does not matter | Fits: one joint training, then two short stages |

## 13. What I am unsure of

1. All chain results are one run and one seed, with programs read in order. Whether the all-six form carries and chains as well is not known until the control ends.
2. In the base setting a task's own step is right on new grids in only 17%. That caps every list with a private step.
3. About 35 sequences for each bank operation may be far too few.
4. Whether a reader trained on MADE two-step pairs also splits ordinary tasks. Made pairs always have a clean split; most ordinary tasks do not.
5. Whether practice with 5,902 operations takes room from the 512 codes or from ordinary tasks and lowers the score.
6. The four turns on large grids: 72.5% up to 50 cells but 3.9% over 400 cells, even with their own programs. The 50% may be out of reach for this reason alone.
7. The 13 and 54 bits come from counting codes, not from a test. The price has never been tried on ARC.
8. The bank was chosen with all 400 training tasks in view, so criterion 3 on these tasks is favourable. Fair would be a bank chosen on half of them.
9. The counts in section 7 use our operations and a search that may have missed lists. The operations a network finds may be other ones.
10. Rules that name several colours are NEO's largest loss (34 against 77% in the best setting). Nothing here addresses them.
11. The thresholds marked "not known" today are my guesses about what would be convincing, not derived from data.
12. Not read: results of `pressure/tasks`, `pressure/price` and the missing attribute runs, which do not exist yet, and the reviewers' judgements in `state/`. One of them may change the choice about attributes or the price.
