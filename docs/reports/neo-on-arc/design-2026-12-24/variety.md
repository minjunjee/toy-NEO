# Rule variety with operations the executor can carry out

Angle: rule variety (idea A, with D). Written 2026-12-24, 06:45 KST. Marks: [measured] by me tonight on the CPU unless another source is named, [read] in the project's files, [guess] everything else.
Folder of everything named here: /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/design/primitive/variety/ (called V below).


## 1. In one paragraph

Three of ten training sequences get a rule made of a known one and one to three added operations, as tonight's finished run did with turns and exchanges. Four things change. (a) The operations are only those the executor can add as one more step: a cell of the
result needs one cell of the grid before it, at the same place or a fixed distance away (exchange two colours, recolour, delete a colour, keep one colour, border, frame, trim, half; 180 operations with their colours and sides). Turns, mirrors and scalings go out.
(b) They follow 907 tasks and never one of the 400 evaluation tasks, whose demonstrations keep all their visits. (c) The codes are written one at a time (`each`). (d) The extra losses after loop iterations 1 to 5 are asked only of sequences with the task's own rule, so that no early code has to hold the operation. Reason for (a): in the finished run the turns became no code, but the exchanges did, which had not been
measured. Taking the last two codes of an exchange from OTHER tasks and putting them into the plain program of a task gives the exchanged answer in 38.9% of the questions; the task's own exchanged program gives 48.5%, the codes of another exchange 0.3% [measured].
The model without a codebook shares much less of what it knows: 26.8% of its own 76.8%. The model, the four ways the program is computed and the evaluation do not change; nothing is labelled. The code is written and checked on real sequences. If this gives a shared code but not one that works alone, a stronger form with weak supervision is ready (section 12).


## 2. What decided the design

The finished run is NEO with OUTPUT_RULES=0.25 (`end` writer, base setting, seed 42, 330 epochs). Its measured result was read as "added operations do not become codes". That reading is right for turns and wrong for exchanges.

| Put into the plain program of a task, asked for the exchanged answer (357 questions, 110 ARC training tasks, answers by teacher forcing) | NEO, codes | six free vectors |
|---|---|---|
| nothing | 0.6% | 0.3% |
| last code from other tasks that end in the same exchange | 10.1% | 3.5% |
| last two codes from other tasks | **38.9%** | 11.0% |
| last three codes from other tasks | 34.0% | 26.8% |
| the same two (three) steps, but of another exchange | 0.3% (0.3%) | 0.6% (0.3%) |
| the task's own program with the exchange | 48.5% | 76.8% |

[measured, V/exchange_means.py, V/out/means_codes.log, V/out/means_vectors.log. "Codes from other tasks" are the commonest code of the exchange at that step over all other tasks; for the free vectors the mean vector.]

- Two unrelated tasks with the same exchange have the same last code in 20.2% of the pairs of demonstrations, with a different exchange in 0.5 to 1.5% [measured, V/out/exchange_final.log].
- Turns, same run: the put-in does nothing (deciding tokens right 2.3 -> 2.6%, own turned program 23.2%) [read, rules25_s42.operations.log]. About 200,000 turned sequences were spent on that.
- Why the difference [inference]: the answer is written cell by cell, positions are relative, and the task's own output never exists as a grid inside the executor. To write a cell of "rule, then exchange" it needs the cell the rule would write, and then one more
  look-up. To write a cell of "rule, then quarter turn" it needs another cell of an answer that was never written, so the whole rule has to be learned again for every turn. The first can be one step. The second cannot.
- Consequence for the data agent's mixture of 266 operations in 26 kinds: most kinds are of the second sort (turn, mirror, scale, tile, symmetric, sort) or need whole objects. I expect most of them to behave like the turns. This is why the set here is small.
- The score did not suffer from the operations as such: six free vectors 58.00 -> 57.75 with them, same seed [read]. NEO fell 51.62 -> 48.50 [read]; its two seeds without operations are 51.62 and 49.38, so this is within the noise, but it is the wrong direction.
- New since the shared notes were written: the codebook WITHOUT order (all six codes read at once, seed 42) has 56.50 [read, runs_mdlarc log, 05:55 KST]. So, on one seed, the codebook itself costs little; reading one code per iteration costs. Any claim for NEO has to be made against 56.50, and rests on the codes, not on the base score.


## 3. Mechanism

Shapes are those of the running code and stay: demonstration pair -> END state (pairs, 384) -> 6 vectors of 32 -> nearest of 512 codes -> read by loop iterations 1..6 of the executor.

    for a training sequence of a task that the evaluation does not ask about:                         # 907 of 1,307 tasks, 75% of the sequences
        draw u from the private seed of (task, pair, visit)
        after  (25%): chain = 1, 2 or 3 operations (5 : 3 : 1);  every output y  ->  chain(y);  the inputs stay
        before  (8%): one operation f;  every input x  ->  x' with f(x') = x;  the true outputs stay
        alone   (7%): chain of 1 to 3 operations on 3 to 5 inputs of any training tasks
        plain  (60%): token for token the sequence of today
        a chain is used only if the demonstrations tell it: every other single operation, "nothing", and the chain without one of its steps,
        that does the same to all demonstrations must do the same to the target; else draw again (4 times), else plain
        colours of the operations come from the colours the sequence shows
    kept back, the same in every run: 2 of the 8 kinds for every task (never before or after it), 6 ordered pairs of kinds for everybody

- Set: exchange 45, recolour 90, delete a colour 10, keep one colour 10, border 10, frame 10, trim 1, half 4 = 180. Kinds are drawn with weights 25, 25, 12, 10, 8, 8, 6, 6. What comes out [measured]: exchange 34%, recolour 23, frame 12, border 9, delete 7, trim 6, keep 5, half 3.
- Share: 40% of the 907 tasks' sequences, 29% of all. Evaluation tasks 0%.
- Difficulty: chains 1, 2, 3 = 55 / 34 / 11% of the changed sequences [measured], mixed from the first epoch, no schedule. A schedule is one more thing to choose and I have no evidence for it; the number of operations stays the axis along which results are reported.
- A pair (task, operation) is met about 6 times in a whole run, an operation 1,700 to 75,000 times, with a median of 60 different tasks behind it in 8 epochs already [measured]. A name for the pair would have to be learned from 6 meetings, the operation from thousands.
- Losses. Cross entropy of the answer after iteration 6 trains programmer and executor together, for all sequences, as today. The same after iterations 1 to 5, weight 0.3, is today asked of all sequences and here only of those with the task's own rule: a changed rule ends in an operation, and asking for the finished
  answer after code 1 asks code 1 to hold the operation too. Codebook loss and restarts as they are. The model gets no label: not that a sequence was changed, not how many operations it has, not which. (Which sequences keep the early losses does depend on it; that is a choice of training targets, and I name it.)
- Writer: `each` (code t is chosen after iteration t of the pair's own pass and read by the pair's tokens afterwards). It is the best NEO in the base setting (53.38) and its later steps already hold what is not the task: the task explains 82 / 74 / 76 / 56 / 33 / 30% of steps 1 to 6 [read].
- Best setting: only RE-ARC sequences change (shares 40 / 10 / 10%). They are never enlarged, so the clash between enlarging and operations does not arise, and all original pairs keep every visit.

What it is NOT: no labels, no count of operations handed over, no new network parts. The model is still a programmer that writes six codes from one shared book and an executor that carries out one per iteration.


## 4. One task, step by step

ARC training task 3bd67248: a coloured wall on the left; draw a diagonal of 2s from the lower left and a floor of 4s. Its kept-back kinds are exchange and frame (from the code), so it meets recolour in training.

    input     output of the task     drawn: after, recolour 2 to 6     what the model sees as the rule
    500       502                    506
    500       520                    560                                input -> last grid, in all demonstrations and in the target
    500       544                    544

1. Programmer, one pair alone. After iterations 1 to 4 it writes the codes it writes for the plain task (wall, diagonal, floor; hoped, today only 18 to 42% of the codes stay when an exchange is added). After iterations 5 and 6 it writes the codes that say "2 becomes 6".
   Those are the ones it writes for any other task whose outputs show 6 where the task would have 2.
2. Executor on the target pair. Iterations 1 to 4 build, for every cell of the answer, what the rule puts there. Iteration 5 or 6 reads "2 becomes 6" and changes only cells that hold a 2. Every such cell needs nothing from other cells.
3. Loss: the cells of the target's changed answer. If the programmer had written a name for "3bd67248 with 2 to 6", the executor would have had to know that name, and the pair comes only about six times in the run.
4. The test: exchanges were kept back from this task. Take "exchange 2 and 4". Put the last code (or two) that OTHER tasks write for this exchange into its plain program and ask for the exchanged answer. If the code is the operation, the answer is right.


## 5. Why the codes become operations, and how an ARC task that contains one gets the code

For the added operations: the pair (task, operation) is too rare to name, the operation is frequent, and it can be done in one step. For the exchanges this is no longer a hope (table above). For the seven other kinds it is an extrapolation.

For ARC tasks there are three cases, and they are not equally good.

1. The ARC task IS the operation. Works today in the one clear case: ARC task d511f180 (exchange 5 and 8, both colours on the grid), never marked as such, writes a last code that means this exchange in other tasks in 96% of its demonstrations over six colourings; a code of any one other exchange 1.3%
   [measured, V/contain_real.py]. One task is an anecdote. Only 4 base tasks are one of the 180 operations (3 exchanges, 1 border) [measured, V/alone_tasks.py]; the data agent's 41 are mostly turns, mirrors and crops.
2. The ARC task CONTAINS the operation as its last step. Does NOT work today: of the 12 ARC training tasks whose hand-written program ends in an exchange (the one above among them), the other 11 hold its code in 17%, 8% and nine times 0% of their demonstrations [measured]. Part of this is unfair to the model: ten of the
   eleven can as well be read as a recolouring (one of the two colours is not on the grid), which that run never had as an added operation; the new set has it. The deeper reason is not repaired by this design: a known task has a name already, and training teaches "this task, plain" as "this name and nothing after it".
   Of the 391 programs that run, 78 hold one of the 180 operations somewhere, 21 as the last step, 46 as the first, 59 as one of the two [measured, V/hold8.py].
3. The ARC task is new and contains the operation. There is no name yet, so composing is the only way. Here the codes can help, and it is where BARC (10,229 tasks, few visits each) would come in.

In the small world (section 7b) the plain programs of tasks that hold an operation used its code in 28% of the tasks with operations after tasks, 17% without any, 3% when operations were only trained alone. So connecting operations with tasks is what matters; training them beside the tasks,
as on 12-12, builds a separate dictionary. That is my answer to the 12-12 failure, together with leaving the evaluation tasks alone.

If case 2 stays near zero in the real run, the honest claim is: "the codes of added operations are primitives and are shared between tasks; the ARC rules themselves are still one word each."


## 6. Why the score should not fall, and what could raise it

- The 400 evaluation tasks lose nothing: in 10,890 real sequences 0 of 2,726 of theirs changed [measured]. In the finished run they lost a quarter of their plain visits.
- The changed sequences cost 1.9% more tokens [measured]. The run stays at 330 epochs and about 3.8 h.
- The six free vectors kept their score with operations even on the evaluation tasks (58.00 -> 57.75) [read], so the operations do not poison the model as such.
- What raises the score: `each` (53.38 against 50.5 on average, [-0.2, +6.0] [read]) and the best setting. I do not claim that the operations raise it by themselves. In the small world all runs with operations did better on evaluation tasks than the run without (table in section 7), one seed each;
  in the real model there is no such evidence.
- A second source for later, not in the first runs: BARC tasks as further "known tasks". Without NEO parts they gave 59.25 -> 67.5 in the base setting and nothing in the best one [read].


## 7. Probes

### 7a. The finished run with operations, 110 ARC training tasks, one pair held out and asked
Tables in section 2 and 5. What spoke against the idea: turns failed altogether, also when only "how much is right" is asked (8% exact, exchanges 48%); no gap between met and kept back, so it is not a lack of partners; adding an exchange changes 58 to 82% of the codes, at all steps, so the task's own name does
not stay put; one operation needs two codes, not one; the free vectors carry out the exchange far more often than NEO (76.8 against 48.5%); contained operations are not found (case 2).

### 7b. A small world with the real codebook module (V/world.py)
Rows of 6 cells in 8 colours, 96 known tasks and 32 evaluation tasks (four fixed pairs), each a private order of the cells, half of them followed by one of 14 operations nobody names; writer `each`, 5 steps, 64 codes, 8,000 updates, ONE seed. "Holds" is the share of the 64 tasks with an
operation inside whose plain program has a code that says this operation elsewhere.

| Training | known tasks, without / with an operation inside | evaluation tasks, the same | task then operation, met / never met together | holds (another operation) | put-in of an operation never met with the task, by step (another operation's code at most 1.3) |
|---|---|---|---|---|---|
| tasks only | 99.7 / 97.9 | 19.3 / 13.5 | 21.7 / 23.4 | 17% (0.4) | 6.4, 0.8, 0.8, 0.4, 0.0 |
| half alone (as on 12-12) | 94.4 / 89.6 | 53.1 / 15.1 | 22.8 / 26.1 | 3% (0.3) | 6.7, 2.6, 4.8, 7.0, 5.9 |
| after 30%, alone 20% | 96.2 / 83.0 | 26.6 / 14.1 | 35.4 / 31.9 | 28% (1.0) | 6.7, 4.2, 8.4, 9.4, 6.2 |
| after 25, alone 15, tasks cut in two 10% | 95.5 / 81.6 | 45.3 / 25.5 | 36.2 / 38.2 | 11% (0.7) | 6.5, 4.1, 9.7, 14.8, 9.7 |
| after 30%, alone 20%, early losses only for unchanged rules | 93.8 / 82.6 | 35.9 / 14.6 | 39.9 / 37.9 | 11% (0.4) | 6.2, 1.3, 3.0, 13.9, **19.4** |
| after 30%, alone 20%, last code from another task (section 12) | 90.3 / 80.2 | 27.6 / 17.2 | 36.0 / 36.7 | 31% (0.5) | 3.8, 5.5, 10.9, 17.2, **30.6** |

Read with care: one seed, evaluation figures jump by 20 points between runs, and the operations include re-orderings that this executor cannot do in a step either. What it supports: operations after tasks make later codes act as operations in other tasks (best step 9.4% of 31.9 that the own program gives); without the early
losses more so (19.4 of 37.9), with the last code taken from another task most (30.6 of 36.7). Trained alone, operations are not shared with the tasks. What it does not support: that one code tells the operation (22 to 26% in all runs, 39% only with section 12; chance 7), or that cutting tasks in two helps.
The differences in "holds" are 18 against 2 of 64 tasks (after against alone, clear) and 18 against 11 (after against nothing, not clear).

### 7c. The changed code on the real loader (V/try_variety.py, V/stats_variety.py, V/try_rearc.py)
Switch off: 0 of 10,890 sequences differ from mdlARC_neo_next (repeated on the final code: 0 of 5,445). Switch on (25 / 8 / 7%): same tasks in the same order, 29.0% changed, 38.6% among the 907 tasks, 0 of 2,726 among the evaluation tasks; tokens times 1.019, longest sequence unchanged (9,661); 0.22 ms a draw. 32,656 draws: 24.5 / 7.2 / 7.1%;
kept-back kinds and pairs never used; every changed output is the chain applied to the true one, every changed input is taken back to the true one by its operation. Best setting (40 / 10 / 10%): 0 of 3,330 original sequences changed, 55% of 3,582 RE-ARC ones, tokens times 0.993.
Early losses (V/code/check_early.py, a small model on real batches): the loss of unchanged and of changed sequences add up to today's loss to 2e-7; output, look-ahead and codebook loss are the same number with and without the switch.


## 8. Code

Written and checked, in V/code: `src/` (a copy of mdlARC_neo_next/src with the change), `variety.patch` (367 lines), `src/rule_variety.py` (229 lines), `operation_codes.py` (the measuring tool; its CPU path ran on 6 tasks of the finished run, the GPU path is written and has not run). To use it, copy mdlARC_neo_next to a new
folder mdlARC_neo_variety and put this `src/` in it.

- `src/rule_variety.py`, new: `do`, `variants`, `told`, `chained`, `undone` (inputs for "before"), `kept_back(task)`, `KEPT_PAIRS`, `rewritten(...)`, `recorded(shares)`, `varied(dataset, example, pairs, visit)`.
- `src/common.py`: after the OUTPUT_RULES switch (line 126) the switches MDLARC_NEO_RULE_VARIETY="after:0.25,before:0.08,alone:0.07" and MDLARC_NEO_RULE_VARIETY_TASKS=known|all; class attribute `rule_variety` at `ARCExampleDataset`; in `build_training_sequence` (line 1380) the call of `varied` and no enlarging of
  sequences with a border, frame or trim (their width would grow with the enlarging).
- Early losses: MDLARC_NEO_RULE_VARIETY_EARLY=plain. `collate_examples` puts a mask over the tokens of the executor's pass into `prefix_layout["code_once_plan"]["exec_layout"]["early"]`; `_forward_varlen` in `src/tinytransformer.py` multiplies it into the mask of `_loop_exit_loss`, two lines. Refused unless the training pass
  runs in two pieces, as it does in every run.
- `src/build.py` (573 to 579): refuses to resume a checkpoint with other shares, sets `dataset.rule_variety` for training only. `src/train.py` (2042): writes the shares into the checkpoint.
- `scripts/arc/external/mdlarc_neo_program_run.sh`: a variable RULE_VARIETY beside OUTPUT_RULES: refuse if both are set or if the copy has no src/rule_variety.py; `export MDLARC_NEO_RULE_VARIETY=$RULE_VARIETY MDLARC_NEO_RULE_VARIETY_EARLY=plain`; allow `rearc` (only OUTPUT_RULES is refused there); refuse a run named *variety* without it.
- Not touched: neo_program.py, evaluate.py and every line that computes a program or an answer. The packed training pass in one piece and in two, the padded pass and the cached decoding see tokens as before, so they stay equal by construction; `mdlarc_neo_program_check.py` is run once on the new folder all the same.
  Not yet seen: the two lines of the early mask under torch.compile on a GPU. `mdlarc_neo_program_train_check.py` and one epoch show it. The evaluation never calls
  `build_training_sequence` with split "train" on changed pairs (`rule_variety` is set only when `not is_eval`).

Command: `SOURCE=mdlARC_neo_variety PROGRAM_WRITE=each RULE_VARIETY=after:0.25,before:0.08,alone:0.07 mdlarc_neo_program_run.sh neo_on_arc_base_variety_each_s42 <gpu> base codes`


## 9. Runs, in order

First night, base setting, seed 42, 330 epochs, 3.8 h each, one GPU each, all with the same shares, kinds kept back, draws and early losses:
1. V1 NEO, `each`.
2. V2 six free vectors, `each` (PROGRAM=vectors): the codebook-free control. Its partner without operations exists only for the `end` writer (58.00, 55.12).
3. V3 codebook without order (PROGRAM_READ=all, `end` by nature): the unordered control; its partner without operations has 56.50.
4. V4 NEO, `end`: the writer of the finished run, with the new data. It tells whether the data or the writer made the difference. First to be dropped if GPUs are short.
Then `operation_codes.py` on all four, on the finished runs without operations (zero line) and on the finished rules25 pair.
Second step, only if V1 meets criteria 1 and 2 below: best setting, seed 42, 9 h each: NEO `each` with operations on RE-ARC; six free vectors the same way; NEO `each` without operations if it does not exist yet. Then seed 43 of V1 and of the best-setting run.
Third step, only on the failures named in section 11: the exchange of last codes between tasks (section 12).


## 10. Numbers fixed before the runs

Measured on the 400 ARC training tasks with one pair held out, one view, the task's own colours; operations of all 8 kinds, at most 6 a task; intervals by drawing tasks. "Own" is the program written from the changed demonstrations.

1. One code is one operation (NEO, V1; operations of kinds KEPT BACK from the task, so never met together):
   a. one code, read from other tasks, at the step chosen on the other half of the tasks: right at least half as often as own (last two codes today: 38.9 of 48.5 for exchanges; one code: 10.1 of 48.5), and another operation's code at most 5%;
   b. own at least 40% right, else a. is empty;
   c. two unrelated tasks with the same operation have the same code at that step in at least 50% (today 20.2%), with another operation of the same kind at most 3%;
   d. a. holds for at least 5 of the 8 kinds taken singly.
   If a. holds only for the last two codes, the result is "a word of two codes" and is reported as that, not as a pass.
2. The rest of the program stays: at least 70% of the codes at the other steps are the same with and without the operation (today 18 to 42%).
3. Shared with ARC tasks: over the 59 ARC training tasks whose hand-written program ends or begins with one of the 180 operations, the plain program holds this operation's code in at least 20% of them and any one other operation's in at most 3%. I expect this one to fail.
4. The codebook is worth having: put-in divided by own is at least 15 points higher for V1 than for V2 with the mean vector (today, exchanges, the best number of steps for each: 80 against 35).
5. Order: V1 loses at least 25% of its right answers when its codes are shuffled (`each` today 28%), and the put-in of one code divided by own is at least 1.5 times that of V3, where the code goes into the place that works best. Without this the unordered codebook, 3 points better in the base setting, is the better model.
6. Score, base: V1 at least 51.4 (53.4 less 2.0). Best setting: above 67.5 with seed 42 to go on to a second seed; a higher score is claimed only if the mean of two seeds is above 67.5 and the 95% interval over tasks of the difference is above 0. V3 and V2 are reported beside it whatever they are.


## 11. What would show that it fails

- Own accuracy on added operations below 40% for most kinds: the operations are not learned; the thought "it can be one step" is wrong for them. Then keep only the kinds that pass.
- Put-in works only with the whole program: pairs are still named. Or it works only with the last two codes, as today. In both cases the data alone is not enough and section 12 is the next step.
- V2 passes 1a. as well as V1: the effect belongs to the data and not to the codebook.
- Shares of codes that stay remain at 20 to 40%: the task's name is not separate from the operation.
- V1 below 51.4: operations cost score even with the evaluation tasks untouched.


## 12. If data alone is not enough: the last code from another task

For a changed sequence the program is put together from two sources: codes 1 to 5 from the demonstrations of the same rule without its last added operation, code 6 from the demonstrations of ANOTHER task that ends in the same added operation; the loss asks for the changed answer. This trains criterion 1a. directly. It tells the model that two
sequences share their last added operation, though neither its name nor how many operations exist, so it is weak supervision and must be called that. In the real code: the loader adds the two sets of demonstrations and an index of whose code goes where; `_programmer_codes` returns (pairs, 7, 384), and the last row is swapped by that index before the target
pass; packed and padded training only, decoding never does it. About 80 lines and, by the extra demonstrations read, up to 30% more time [guess]; not written yet.
In the small world this gave the clearest codes of all runs: one code from other tasks does the operation in 30.6% where the own program does it in 36.7%, never met together; one code tells the operation in 39% (all others 22 to 26%); plain programs of tasks that hold an operation use its code in 31% [measured, one seed,
V/world_swap.py]. Known and evaluation tasks were no worse than without it (27.6 / 17.2 against 26.6 / 14.1). I put it second only because the user wants supervision last. If that order is given up, this is the version to run first.


## 13. My own attack

1. *It has been tried and failed.* For turns, yes. For exchanges the same run shows the opposite, but exchanges are the easiest operation there is, and 57% of the new draws are again exchanges and recolourings. A pass on those two kinds only would be a claim about colours.
2. *It makes primitives of the additions and leaves ARC as it is.* This is the strongest objection. Eight of ten ARC programs contain none of these operations (78 of 391 do), and for those that do case 2 is close to zero today. The design can deliver "codes that are operations and work in any task", not "ARC rules written in operations".
3. *The controls are strong.* The free vectors carry out the exchange more often (76.8% own) and have the better score; the unordered codebook has 56.50 in the base setting. NEO's advantage today is one ratio (80 against 35) and one absolute number (38.9 against 26.8). For the unordered codebook under operations nothing is known.
4. *The score.* The only real measurement with NEO went down. Leaving out the evaluation tasks removes the likeliest cause, but this is a guess. An honest forecast for V1 is 51 to 55, for the best setting 66 to 70.
5. *Two codes for one operation.* The loss after every iteration asks early codes for the finished answer, which rewards writing the operation early and in several places. Asking them only of unchanged rules doubled the put-in of one code in the small world
   (19.4 against 9.4% at the best step), one seed; in the real model it is untested, and in the original model without NEO parts the early losses are worth about 2 points (61.88 -> 64.25 with four loops, their README). They stay for 71% of the sequences.
6. *The put-in uses the commonest code,* and two tasks agree on it in only a fifth of the cases: there are several codes with the same meaning. Good for use, bad for "one code, one operation"; criterion 1c. asks for more than any run has shown.
7. *"Before" is one sided:* trim and half make up 58% of it, because recolour and delete need a colour the inputs lack. Its use is unproven; it could be dropped without loss to the main claim.


## 14. Cost and risks

Before the first run: copy the folder, add one variable to the run script, repeat the loader check (about 2 minutes a pass on the CPU) and run the two project checks; the measuring tool needs one trial on a GPU. Runs: 4 x 3.8 h on GPUs 0 to 3 (45 GiB in training, 57 GiB in the evaluation), then 3 x 9 h. Disk: 7 checkpoints of 150 MB a run, 1.1 GB. Section 12, if needed: the code is not written; the loader part is the larger one.
Risks: `each` with operations is untested (V4 guards this); the exchange result comes from 110 small tasks of one run and one seed; sequences of at most 6,000 tokens only; colour operations on two-coloured grids are often not told and fall back to plain (built into the shares measured above).
