# Attack on DESIGN.md: score, cost and code

24 December 2026, 19:41 to 20:15 KST. [M] measured here, [C] counted or calculated here, [R] read, [G] guess.
Scripts are in `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/chain/attack_score/`; the name of the script stands behind each number.

## Verdict: build it after changes

The network part is sound and cheap. A program of any length needs no new network code, the run fits in the time, and errors add up slowly for the 52 practised operations.
What does not hold is the way from there to ordinary tasks and to the score:

1. Lists can never reach the official score as designed.
2. The bank is practised about 5 times more thinly than the design says.
3. The price in bits accepts almost only wrong lists.
4. Gate B asks for more than a perfect reader can do.
5. The score criterion can hardly fail.

All five can be repaired before the run starts. None needs a change of the network.

## The faults, the worst first

### 1. No list can ever raise the ARC score

- The official score is read from length 1 only (section 8). Longer lists are reported for the training tasks.
- This is not only a matter of time. The rule that accepts a list needs 4 unseen pairs for each task. They come from the hand-written RE-ARC generator of that task. An evaluation task has none: it shows 3.41 demonstrations on average, 263 of the 400 have fewer than four, and all of them were trained on. [C, `floor.py`]
- So the programmer of this design works only where somebody has written the task as a program. A new task cannot be split by it.
- The time does not fit either. "24 short grids, about 1 s" leaves out the judging pairs and the branches. Five proposals a step, 3 demonstrations and 4 judging pairs give 35, 210 and 1,085 grids for lists of up to 1, 2 and 3 operations: 1.0, 5.8 and 30 s a task in ONE view. [C, `floor.py`, at the measured 36 grids a second] About 2.2 s a task are left after today's 80 views. [R]

**Repair.** Keep one demonstration of each task out of training, for half of the training tasks in the first run. Judge a list by answering every demonstration from the others, with a network that did not train on them. On built questions this chose the right operation in 86.0% with three untrained demonstrations. [R, theorizer] Measure what holding one out costs in score. Until then write "this run cannot raise the score by lists", not only "not claimed".

### 2. Most bank operations are practised about 8 times, not 35

80,000 draws through `bank.after`, scaled to the 208,000 bank sequences of the run [C, `practice.py`]:

| | design | counted |
|---|---|---|
| sequences an operation, whole run | about 35 | mean 35, **median 8** |
| operations with fewer than 10 | | **57%** |
| kinds of operation | 500 | 748 |
| sequences a kind | about 420 | mean 279, **median 86** |

The reason is that the bank draws the act first. "Draw a line" has 2,570 operations with 4.4 sequences each, "turn the grid" has 7 with 1,712 each. The 500 most practised of the 5,902 operations take 71% of the practice.

How much practice does an operation need? I measured one exchange, on grids of tasks from the other half, during training (`early_gate.py`, 663 questions a row) [M]:

| run | epoch | exchange sequences so far, of any form [C] | exchange right |
|---|---|---|---|
| all six, control | 50 | 34,000 (750 for each exchange) | 21.7% |
| all six, control | 100 | 67,000 | 67.3% |
| step by step | 100 | 67,000 | 83.6% |
| step by step | 150 | 101,000 | 96.8% |

The simplest kind we have needed tens of thousands of sequences. A median bank kind gets 86. A network that is already trained may learn faster, so this is a warning and not a proof. But "50% or more on practised bank operations" is not to be expected, except on the few that are drawn often.
The criterion also does not say how its operations are drawn. Drawn as in practice, the few easy ones decide it; drawn evenly over operations, it will fail.

**Repair.** Take 20 to 30 kinds that two or more training tasks really use. Draw the kind first and then the operation, so that each kind gets 7,000 to 10,000 sequences. Report the result by kind and by the number of sequences.

### 3. The price accepts wrong lists

I applied the rule to likelihoods already measured on unseen grids of 380 ordinary training tasks (`theorizer/ordinary.pkl`): straight program 54 bits, practised operation plus private rest 12.6 bits more, four unseen pairs judge, the other two measure, all 15 ways. [C, `price.py`, `floor.py`]

- One unseen pair costs the straight program 25 bits in the median, 34 when the answer is wrong. Four judging pairs cost 127 bits. A price of 13 bits is small against that.
- It accepts a longer list in **45 of 380 tasks**. On the two other grids these lists are right in 4.6%, the straight program in 5.3%. Only about **1** of the 45 is right on half of the grids.
- It picks tasks where everything is wrong and one wrong answer is a little less unlikely than another.
- Only 3.4 candidates a task were stored. The design tries more, so it will accept more.
- Criterion 3, "accepted lists not lower than the straight program", passes here: 4.6 against 5.3. It passes because both are wrong.
- The 12.6 bits are also not "-log2 of its share of practice". By that rule a turn costs 4.8 bits, an exchange 7.5, a line or a paint 14.5 to 16.5. The cheapest additions are the ones that fit by accident most easily. [C, `practice.py`]

**Repair.** Accept a longer list only if it writes at least 2 of the 4 judging grids exactly right. On the same data 1.2 lists remain, right in 56% on the other grids (straight 50%). Keep the bits only to choose between lists that pass. Add a criterion: at least half of the accepted lists are right on 6 of the 12 measuring pairs.

### 4. Gate B cannot be passed by reading, and says nothing about the bank

- The gate wants the FIRST of two operations from (first grid, last grid). But a turn and an exchange can change places, so can two exchanges without a common colour, and a cycle of three colours has three splits.
- A perfect reader names the operation that came first in **40%** of the pairs, drawn evenly from the 52: 39.8% for exchanges, 41.2% for turns 2, 4, 5. If three demonstrations guess independently, at least one is right in 74%. The gate is 80%. With half turns and half exchanges the values are 44 and 21% for one, 80 and 56% for three. [C, `first_op.py`, every pair of the 52 on real grids]
- So a programmer that works would land in "between" or fail, and one near 80% would be a guesser.
- The gate uses 52 operations. In 30 minutes the reader sees about 92,000 pairs [C, from its measured speed]: about 1,800 for each of the 52, but 16 for each of the 5,902. Passing it does not show that a reader for the bank can be trained in under 30 minutes.

**Repair.** Count a proposal as right when, after it is run, ONE practised operation explains what is left. Then a perfect reader reaches 100%. Give the untrained reader and a random proposal the same count. Repeat the gate with the operations that the run really practises.

### 5. The score will probably fall a little, and the criterion would not notice

**Why it may fall.** "Plain visits: no change from the control" is true, but it hides the loss. In the control three quarters of the changed sequences still show the task and ask its rule. In the design none does. One real epoch from the real loader, with the design's data written into a copy of the source [M, `loader.py`]:

| of 5,445 sequences | plain all six (55.7) | control | design |
|---|---|---|---|
| show a task and ask its rule | 100% | 94% | **76%** |
| ask an operation alone | 0 | 6% | 24% |
| tokens an epoch, millions | 7.38 | 7.48 | 6.43 |

For the known tasks 32% of the visits to their own rule are gone. No run with that much has been scored. The only score with these data (52.5 against 50.5, one seed, interval -1.1 to 5.3 [R]) comes from the control's mixture and from the step by step model. My guess is 1 to 3 points under plain all six. [G]

**Why it would not be noticed.** The interval is ±3.5 points. [R] With it [C]:

| true score of the run | reported as "nothing lost" | stopped |
|---|---|---|
| 54 | 84% | 0% |
| 52.2 (all 3.5 points lost) | 50% | 0% |
| 51 | 25% | 1% |

The stop line 46.9 was made for the step by step model at 50.5. For all six it allows a loss of 8.8 points, which is more than its whole lead.

**Repair.**
- The design's epoch has 13% fewer tokens than the plain one. About 700 plain visits an epoch can be put back at no more tokens than plain all six. That is about half of what was taken.
- Compare task by task with `neo_on_arc_base_all6_s42`. Stop under 52.2. Say "nothing lost" only when the lower end of the interval is above -2, which needs two seeds.
- The base setting caps every list with a private step at 17% of new grids and lies 12 points under the best NEO. If it works, the next run has to be in the RE-ARC setting.

### 6. Criterion 1 can pass at a level where criterion 3 cannot

- Bank operations pass at 50%. Two of them in a row are then right in 25%. A task counts when 6 of 12 pairs are right, which happens in 5% of the tasks if errors fall evenly. That is 1 of the 19 tasks of the guide, and 5 of 19 if each operation is either always or never right. The pass mark is 8. [C]
- It takes about 70% a step to reach 8, even with a perfect programmer.
- The plan reads "1, 2 and 5 pass, 3 fails" as "ordinary tasks do not use the operations". That would be wrong here. The steps would simply be too weak.

**Repair.** Run the known lists of the 19 (and 99) tasks with the bank's own codes and give this value beside criterion 3. Judge the programmer against it. Raise the pass mark of practised operations to 75%.

### 7. Practice alone, without glued sequences, was never tested

- All chain results come from a run in which three quarters of the changed sequences were glued. The design drops them because a grid makes them unnecessary when a list is RUN. Whether they are needed to LEARN codes that carry is not known. Gate A tests the control, which still has them, so it cannot answer this.
- The 52 operations go from 23% to 12% of all sequences. The four turns came late: 4.3, 5.8, 14.5, 20.5% at epochs 100, 150, 200, 300. [M, `early_gate.py`] With half of the practice the 50% mark for them is less likely, not more. [G]

**Repair.** Keep a third of the 52's share in the form that shows the task beside the operation ("apart"). Or keep the design and stop at epoch 100 if exchanges are under 50% (the control has 67.3%).

### 8. Four errors in the plan for starting it

- **The launcher refuses the name.** `mdlarc_neo_program_run.sh`, lines 37 to 40, stops when SPLICED is set and the name does not contain "spliced_off". `neo_on_arc_base_alone_bank_all6_s42` does not. [M, `launcher_name.sh`] Example of a name that passes: `neo_on_arc_base_spliced_off_alone_bank_all6_s42`.
- **A new FORMAT does not protect the evaluation.** `build.py` compares it only when a training is resumed. The tools must check it themselves.
- **The filter for kept-back operations leaks.** Other bank operations give the same answer as a kept-back turn or exchange in about 1.7% of the bank sequences: about 2,000 turns and 1,600 exchanges in the run. In 30,000 draws this touched 61 of the 72 tasks that are to meet no exchange. [C, `leak.py`] Compare the asked output with `alike(...)` after the draw.
- **Gate A need not wait until 04:00.** At epoch 100 all six is at 67.3% on exchanges and 44.7% on turns 2, 4, 5; step by step had 83.6 and 38.4%. With another operation's codes: 0.2 and 1.2%. [M] Reading all six at once does not break carrying, it is only slower on exchanges. At epoch 150, about 21:45 KST, step by step had 96.8%. 85% or more there would settle the gate about six hours early.

No GPU from 0 to 3 has the 57 GiB free now (24, 34, 46 and 19 GiB). GPU 3 should have it when seed 43 ends, at about 20:45. [M, G]

## What I tried to refute and could not

- **"No new network code."** True. `PROGRAM_READ=all` hands all codes to every iteration, `alone` sequences change no other part, and the changed copy drew two whole epochs without an error.
- **Time and memory.** All six took 38.9 s an epoch alone, so about 3.6 h. The design's epoch has 14% fewer tokens than the control and a smaller largest batch (51,800 to 54,525 against 58,668 to 63,605). A draw costs 0.5 ms on average, 0.38 s at worst. [M]
- **Shares.** 24.1% of the sequences are changed, 12.4% from the bank and 11.8% from the 52; the evaluation tasks keep all 1,363. The design said 23.2%, 11.6% and 11.6%. [M]
- **Errors over the steps.** 99.2 to 92.5% over six exchanges and turns 2, 4, 5. [R] The weak place is the first step, not the length.
- **False lists that pass criterion 3, row 2.** With today's run only about 1 task would reach it by accident, so the marks 8 and 3 are sensible.

## Limits of this attack

- The test of the price uses one private rest beside one practised operation. Lists of two practised operations were not tested.
- The curves of practice are one seed each, and from training that starts at zero.
- The share of turns and exchanges among the sequences so far (47 and 53%) is read from the source's notes, not counted.
- I trained nothing. I used GPU 0 for six short measurements at 2.2 GiB. Only copies in my folder were changed. The repository, the frozen trees and the runs were not touched, and I had nothing of my own in the repository to commit or push.
