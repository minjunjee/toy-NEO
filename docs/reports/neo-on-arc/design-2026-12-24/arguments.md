# A step is an operation with arguments, and its operation is learned from other tasks in other views

Label: arguments (idea B). CPU only; nothing outside this folder was changed. "Measured" = I ran it. "Read" = it is in the context files or in finished runs. "Guess" = a guess.


## 0. The short answer

1. **Idea B as written does not make codes primitives.** I built it and tried it in a small world that has unnamed operations after private rules. Taking colours and orientation out of the codebook leaves the name of the task in it: one code told the kind of an
   added operation on other tasks in 28 to 38% (codes without arguments 17 to 33%, chance 14%), and an operation's steps carried it into the program of a task that never met it in 1 to 10% of the cases (without arguments 5%).
2. **What does make operation codes is LENDING**: the last step of a program is read from ANOTHER task's demonstrations that had the same operation. A code that has to do its work in a foreign program cannot be a task's name.
   Arguments and lending need each other. Lending without arguments left 18.8 codes a kind and hurt the plain tasks; with arguments there were 2.4 to 3.1 codes a kind, one code told the kind on other tasks in 63 to 70% (49 to 56% on tasks that never met it), the plain tasks stayed as they were, and the lent step
   did its work in 16 to 25% of the programs of tasks that never met the operation (codes alone 5%, codes with lending 14%), for "paint the ends" in 77 to 84% (33% with codes and lending). Three seeds of the design agree on this; the controls have one seed each.
3. **The weak point is learning to use the arguments.** Colours that must be PAINTED were learned by every seed once the share of swapped views rose slowly (3 of 3; with all views swapped from the start 2 of 4). Colours that must be FOUND in the grid (recolour a to b) are a different matter: told as a vector they were never used (0.5%); with one bit per
   input cell, "my colour is argument 1", they were in ONE seed (75.5%, and that model was the best of all: operations right 91 against 74% for codes, combinations never trained 41 against 28%) and in none of four other tries. So the bit stays in the design as a cheap chance, not as a proven part.
   The orientation argument is supported by nothing I measured: operations with a direction were never carried by a lent step (0 to 2%).
4. So the design is: **step = one shared code + two colours + one orientation; the colours are bound to the target's input cells; demonstrations and target stand in different views; and added operations are lent between tasks.** It is written and checked on the CPU
   (`src_new/`, 414 added lines, made by `make_patch.py`): with the switches off it gives bit-identical answers in all four forms; with them on, the fast path, the dense path, the prompt of cached decoding and programs renamed by hand agree. No GPU was used.
5. Not claimed: that steps 1 to 5 stop naming tasks (nothing here does that), or that a probe of mine shows a higher ARC score. My guess is +1 to +3 points over `each` (53.4) in the base setting, so about as likely below as above the unordered codebook model (56.5). See 7 and 12.


## 1. "The codes are already mostly the same across colourings, so why would this change anything?"

How colours and orientation act now (read in the code): `common.encode_context` applies ONE of eight orientations (`apply_dihedral_transform`) and ONE colour table to all pairs of a sequence. The table is a bijection, except that a colour only the hidden target output
shows keeps its name (`context_palette.protection_schedule`). The model is told neither task nor view; the executor sees the demonstrations only through each pair's END token, so the program is the only place a colour that no input shows, or a direction, can come from.

The average "72 to 82% of the codes stay the same in other colours" hides two things (measured on the saved programs):
- Of the 1,307 tasks 969 add no colour that inputs lack. In the 217 tasks whose outputs add exactly one new colour, code 6 is the same in another colouring in **0%** of the cases. Those tasks carry 1.85 of 2.0 bits of the colouring in their programs, the others 0.56.
- In the better `each` form the average is no longer high: 80/64/59/41/26/**9**% by step in other colours, 74/53/44/28/23/38% in another orientation. Colouring and orientation explain 57% and 62% of the vectors of steps 5 and 6. About two of its six codes are arguments in disguise.

And there is a lesson in it. **The colours are the one family of codes that already are primitives, by every test we have, without anybody telling the model:**

| measured on finished runs | |
|---|---|
| the needed colour is told by ONE step 6 code, table from half of the tasks, read on the others (217 tasks) | 99% (s42, s43), 100% (128 codes), 99% (best setting) |
| codes that stand for a colour, share of the cases they cover, tasks that hold one (median) | 27 to 43 codes, 98 to 100%, 24 to 35 tasks |
| step 6 taken from another task's program: the answer is right and in the NEW colour (base s42, 40 tasks right before) | 82.5% (steps 5 and 6: 90%); best setting 92% |
| the same with steps 1 to 5 instead, and with all six | 0%, 10% |

Why colours and nothing else? The augmentation gives EVERY task EVERY colouring, and the executor can use the colour apart from the rest. What is crossed with all tasks and can be done by itself becomes a shared code. The added turns of `rules25` were crossed with the tasks too, but
nothing ever asked a turn's code to work in another program (there: told by one code 36.7%, 50 codes a turn, the code put into the plain program 2.3 -> 2.6%). Lending asks exactly that, and arguments make it possible between any two sequences, whatever their colours are called.


## 2. Where the codebook loses points today (read from finished runs; nothing was chosen by it)

Evaluation tasks split by how many colours only their DEMONSTRATION outputs show:

| tasks | one free vector | six free vectors | unordered codebook (`all`) | NEO, 4 runs | NEO `each` | rules25 | Looped mdlARC |
|---|---|---|---|---|---|---|---|
| none (278) | 61.1 | 56.0 | 57.6 | 53.6 | 54.3 | 51.3 | 65.7 |
| one (83) | 71.4 | 65.1 | 63.3 | 59.2 | 61.4 | 54.2 | 70.8 |
| two or more (39) | 42.9 | 42.3 | 34.6 | 19.9 | 29.5 | 16.7 | 65.4 |

- NEO minus six free vectors: -11.2 [-16.4, -6.2] where a colour is needed, -2.5 [-5.2, 0.2] elsewhere. In the best setting the extra loss is -2.9 [-10.4, 4.3], so there it is not shown.
- Two needed colours do not add up. Read from the vectors BEFORE the codebook both are there in 100%; from the codes in 87% (s42), 80% (s43), 69% (128 codes). A pair of colours gets a new name: the table of single colours finds both in 18%, in `each` 31%.
- Against `each` the unordered model gains 5.1 [-11.4, 22.0], 1.8 [-4.5, 8.1] and 3.2 [-0.7, 7.1] in the three groups, that is about 0.5 + 0.4 + 2.3 points. **Most of what order costs is not about colours**; arguments cannot win that part back.
- Need for colours in the 400 hand-written ARC programs: none 57%, one 27%, two 10%, three or more 6%, at most 9. Two colours a step and six steps are ample. 72% of the programs are the same rule in all orientations.


## 3. The design

### 3.1 A step
```
e_t     state of a pair's END token after iteration t (`each` form), at length sqrt(384)
code    v = normalize(e_t R_t - mean_t)      -> nearest of 512 codes, k_t                               as now, codebook loss as now
colours logits e_t A_{t,s}  (11), s = 1, 2   -> c_{t,s} in {0..9, none}
pose    logits e_t B_t      (8)              -> p_t, one of the eight orientations
read_t  = rms_norm( code[k_t] W + C_1[c_{t,1}] + C_2[c_{t,2}] + P[p_t] )                                 384 numbers, read by iteration t through the one gated lookup, as now
```
C_1, C_2 (11 x 384) and P (8 x 384) are shared by all steps, as W is. 80,640 weights beside about 20 million.
A pose says how the thing meant is turned against the learned table's own upright. A direction, an axis, a diagonal and a sense of rotation all follow from it, so one set of eight serves them all. No count: nothing in the data tells how a count should move, so it would be an unsupported extra.
A rule without colours writes "none" or anything (nothing punishes it); a rule with many colours uses more steps.

### 3.2 Binding
At the start of iteration t every cell of the target's INPUT gets, for each argument s, the learned vector S_s times the share of the demonstrations whose c_{t,s} is the cell's colour (768 weights). Answer tokens get nothing, so token-by-token decoding is untouched: only the prompt changes.
This says "this cell has the colour you are talking about", not what to do with it. In the small world it made finding a colour learnable, but only in one seed (section 4), so it is a chance and not a guarantee.

### 3.3 Training the arguments
`share + h (one_hot(argmax) - share)` with the gradient of the softmax; h = 0 for the first 30% of the epochs, rises to 1 until 60% (`ARG_SOFT=0.6`), then 1, and 1 at evaluation. With h = 1 from the start the small model never used the colour slots (17% on one-colour tasks after 4,000 updates, against 98%).
A mixture is renamed as correctly as a choice. Treating the arguments like the codebook (nearest one-hot, commitment) learned nothing in 2,000 updates (6%).

### 3.4 View swap, a share that rises to all training sequences
`VIEW_SWAP=1 VIEW_SWAP_FULL=150`: the share of sequences with two views rises evenly from 0 to 1 over the first 150 of 450 epochs. With every view swapped from the first update two of four seeds of the small world never came to use their colour arguments (14 to 18% on one-colour tasks after 4,000 to 6,000 updates; longer soft start and bounded logits did not help).
With the rising share three of three did (90 to 99% after 6,000 updates, 99 to 100% at the end); rising too fast (1,500 of 8,000 updates) left one at 70%. While the views still agree, codes can show the executor what a colour in a program means; the arguments then take it over. The price: seed 0, the one that learned to find colours, did not learn it under the rising share.
The target stands in the view it has today (same draw, same tokens), the demonstrations in a second one from a private seed. The pair's own tokens read the program in the pair's view; the target reads it renamed: colour c -> m2(m1^-1(c)), pose p -> d2 d1^-1 p. Codes are handed over as they are, so a code that held a colour or a direction would be wrong.

### 3.5 Added operations told by a kind and two colours, and lending
20% of the sequences: all outputs get one more operation, the KIND drawn first: *exchange a b*, *recolour a to b*, *keep only a, the rest b*, *frame b* (the outermost cells become b), *turn or flip*. The first four change each cell by its own colour or place: 45 + 90 + 90 + 10 = 235 rules, four operations. *Frame* is there because painting an argument colour is what worked with every seed. The turns stay as the known hard case. One kind is kept back from every task.
Another ~20%: BORROWERS, from epoch 270 (60%) on. The borrower's demonstrations show its task as it is; its question asks for that task followed by a lender's operation in colours of the borrower's own:
```
program for the borrower's target = steps 1..5 of its own demonstrations + step 6 (code and arguments) of the lender's demonstrations, arguments renamed from the lender's view to the borrower's
```
Both sequences are in the batch anyway: no extra tokens, no extra pass, no extra loss. The other 60% (80% before lending starts) are ARC as it is. Lending before the arguments work spoils them (small world: 18% on one-colour tasks after 4,000 updates), hence the late start. 180 epochs of lending are about 190,000 borrowers, as many as the small world had.

### 3.6 What is told and what is not
Nobody tells the model names, the number of operations, which operation it is, or which code to use. It IS given that two sequences share an operation and that a lent operation stands in the last step. That is weak pairing information from the data maker, more than idea B asked for. The paper has to call it that. It is not a label on a code.

### 3.7 Evaluation: unchanged
In all 80 views demonstrations and target stand in the same view, so every renaming is the identity and `evaluate.py` is not touched. (Possible later: write programs in several views and hand them all to one target; not part of this design.)

### 3.8 For the score only, off in the first wave: `PROGRAM_PAST=1`
Iteration t reads step t in front and, through one 384 x 384 matrix that starts at zero, the sum of steps 1..t-1 behind it. At the start it IS the present model; order stays. It answers "each iteration has one code while the exits ask for the whole answer". Written and checked for equal answers, not trained anywhere.


## 4. The probe: a small world where the idea could fail (measured, CPU)

`row4.py`: 64 tasks on rows of 6 cells in 10 colours. Each has a private rule (an order of the cells; half of the tasks also paint one or two cells in colours no input shows) and a look that gives the task away, so a name is the cheapest program. Half of the sequences get one of six unnamed operations
(reverse, roll by one, exchange a b, recolour a to b, paint the ends, paint one half); two kinds are kept back from every task. Four steps, 128 codes, codes written one at a time, the real `Program` class of `src_new`. 16,000 updates (10,000 + 6,000), one seed, unless said. Only questions the operation really changes count.
Kinder than ARC: the executor answers all cells at once, and there are few tasks.

| %, 300 questions a kind (moved: 250) | codes | codes, lending | arguments told only | told only, lending | arguments bound (seed 0, see point 6) | **bound, lending** (seed 0, see point 6) |
|---|---|---|---|---|---|---|
| plain tasks with 0/1/2 needed colours | 100/100/87 | 100/98/68 | 100/100/92 | 100/100/87 | 100/100/88 | 100/100/87 |
| after an operation the task met, mean | 74 | 57 | 71 | 65 | 91 | 86 |
| - reverse/roll/exchange/recolour/ends/half | 90/77/53/56/86/84 | 67/57/34/40/75/70 | 95/96/39/0/97/98 | 93/83/26/0/95/95 | 95/95/86/76/98/100 | 92/89/71/73/93/95 |
| after an operation kept back from the task, mean | 28 | 20 | 25 | 23 | 41 | 36 |
| - by kind | 7/2/36/51/38/33 | 2/1/25/36/31/27 | 3/3/29/0/61/55 | 4/1/16/0/58/58 | 6/2/65/58/67/49 | 2/3/51/54/55/50 |
| one code of the last step tells the kind on other tasks, met / kept back (chance 14) | 17 / 15 | 40 / 37 | 28 / 24 | 76 / 51 | 38 / 37 | 70 / 49 |
| codes a kind in effect, last step | 36.1 | 18.8 | 7.9 | 3.0 | 7.7 | 2.4 |
| the operation's best step(s) put into another task's program, met, mean | 7 | 23 | 2 | 30 | 14 | 41 |
| - by kind | 0/0/18/24/0/0 | 41/1/21/23/50/0 | 0/0/0/0/8/2 | 76/2/4/1/96/1 | 0/0/37/33/11/0 | 72/0/40/38/95/1 |
| **the same, tasks that never met the kind, mean** | **5** | **14** | **1** | **14** | **10** | **25** |
| - by kind | 0/0/13/19/0/0 | 3/0/17/28/33/0 | 0/0/0/0/6/1 | 4/0/3/2/75/0 | 0/0/24/32/7/0 | 4/0/27/35/84/0 |

READING
1. Arguments and view swap ALONE do not make operation codes (columns 3 and 5): the code tells the kind in 28 to 38%, a kind has about 8 codes, and its steps do little elsewhere. That refutes idea B in its own form. What they do give, once bound, is a better READER: operations right 91 against 74%, and 41 against 28% for pairs of task and operation never trained.
2. Lending makes the codes, for the last step: 2.4 codes a kind, told in 70/49%, and the only form in which exchange, recolour and "paint the ends" all work in tasks that never met them (27/35/84%; asked in the ordinary way, by demonstrations, such pairs are right in 51/54/55%).
3. Columns 5 and 6 are the ONE seed in which the bits were used to find colours. Without the bits recolouring stays at 0.5% whatever is tried (longer soft start, 6,000 more updates). See point 6 before trusting these two columns.
4. **Half of the operations are not carried.** "Reverse" works only in tasks that met it (72 against 4%), "roll" and "half" nowhere (0 to 1%, in every column): a lent step says THAT a half is painted but not which one, so nothing comes out right. In the borrower's own programs the direction is told by earlier steps. The orientation argument did not change that.
5. Lending costs a little of what binding won (operations right 86 instead of 91%).
6. Other seeds. The schedule of the design (rising share of swapped views, arguments hard at 60%, lending from 60%, 12,000 updates) with seeds 1 and 2: plain tasks 100/100/89 and 100/99/85; the last code tells the kind in 63/56 and 65/56% (met / never met); 3.0 and 3.1 codes a kind; the lent step works in 27 and 28% of the programs that met the kind and in 16 and 16% of those that never did,
   by kind 7/0/13/1/77/1 and 4/0/14/0/77/0. **So "one code, one kind" and "it works elsewhere" came back with every seed, for one kind strongly; recolouring did not (0%).** Without the rising share: seeds 0 and 2 learn the needed colours, 1 and 3 do not; recolouring at 6,000 updates 44% (seed 0), 0% (seed 2). With it, seed 0 has 0.5% at 6,000 updates.

What spoke against the idea or against me on the way:
- My first measure counted questions the operation does not change (38% of the recolourings). It showed 33% where the truth was 0.5%. All numbers here are from the corrected measure.
- Two earlier worlds were not learnable and were dropped; hard arguments, arguments tied to the colour embedding, and codebook-like arguments all failed.
- The rising share that saves the needed colours seems to prevent the finding of colours. I have no schedule that gives both reliably.
- Match bits also for the answer cells' current belief were worse than for input cells only (recolour 0% against 22% after 4,000 updates).
- Operations that move cells (reverse, roll) hardly work in tasks they were never paired with, in every form. A lent step is a primitive for them only on tasks that met it.


## 5. Worked example (made by the real functions, `example.py`; code numbers invented)

Task: "fill the hole of the ring with yellow (4)". Rows of the grids are written one after another.
1. As the task is written: x 2220/2020/2220 -> y 2220/2**4**20/2220.
2. The demonstrations are shown in view 1 (a quarter turn, table m1): x 111/171/111/777 -> y 111/1**9**1/111/777. Yellow is called 9 here.
3. The target stands in view 2 (a flip, table m2): x 33333/38888/38338/38888, asked y 33333/38888/38**5**58/38888. Yellow is called 5.
4. The programmer writes, say, step 5 = (code 88 "paint the enclosed", colours 9 and none, pose 1).
5. The renaming table is [1,8,2,0,4,6,7,3,9->5,10]: the executor of the target reads (88, colours **5** and none, pose 4). The code went over untouched. Had it held "9", the answer would have been painted in the wrong colour and the loss would have said so.
6. Lending: another task in this batch had "exchange a b" after its rule, seen there as an exchange of 4 and 0. Its step 6 = (code 211, colours 4 and 0). For our target the names are 8 and 5: iteration 6 reads (211, 8, 5), and every input cell of colour 8 or 5 is told so.
   Asked is 33333/35555/35885/35555, which is our own answer with 8 and 5 exchanged. Code 211 never saw our task; if it meant "that other task with an exchange", this answer would be wrong.
7. At evaluation demonstrations and target share the view, the table is the identity, and step 6 is the task's own.


## 6. Why codes become primitives, and which do not

- A borrowed code meets another task each time (about 190,000 borrowers in a run, all 1,307 tasks), in other colours and another orientation. What it holds of its own task, of a colour or of a direction is wrong there. What is left is the operation.
- One code for an operation is then cheapest because the 45 or 90 colour pairs do not need 45 or 90 codes any more: 2.4 to 3.1 codes a kind in the small world against 18.8 without arguments.
- Shared with real ARC tasks: 338 of the 1,307 tasks add a colour and use the same colour arguments; 10 of the 400 training tasks ARE one of these operations (7 turns, 3 exchanges) and 9 more are one kind with their own colours in each pair (4 "keep", 5 recolourings). They should hold the kind's code; this is tested (criterion 5).

**What stays a name, said plainly:** steps 1 to 5 of a task with a private rule. Swapping views takes colours and directions out of them, nothing takes the task out. After this change the book holds a few real operations and many names that no longer contain colours. The set of operations can be widened with the library of
the data notes (26 kinds, 266 variants) and lending can then be done for steps 5 and 6; that is a second stage and only makes sense if the first one passes.


## 7. Why the score should rise, and by how much

1. Tasks that need colours are where the codebook loses most: 2.0 of the 3.2 points between `each` and six free vectors sit in the 122 tasks of the last two groups. Arguments carry two colours a step without spending the codebook on pairs of colours.
2. A code no longer has to be learned once per colouring: in the small world the tasks with two needed colours were learned faster (after 4,000 updates 78 to 81% against 48%), and tasks with lending kept their two colours (85 to 89% against 68% without arguments).
3. Against it: 25% added operations cost NEO 2.0 [-5.6, 1.6] points at 330 epochs. So 450 epochs, which gives as many visits with untouched demonstrations as today (0.8 x 450 = 360).
4. The ceiling of the colour part is about 2 points. The unordered codebook model has 56.5, `each` 53.4. **Arguments alone will probably not close that gap**; `PROGRAM_PAST=1` is there for the rest.
Guess for the base setting: 54 to 56.5. Best setting (67.5 now): 0 to +2.


## 8. Code changes (all written; `src_new/`)

To install: `cp -r mdlARC_neo_next mdlARC_neo_args`, then `cp src_new/*.py mdlARC_neo_args/src/`; `run_args.sh` is the run script with the new switches (the original refuses unknown ones). Or run `make_patch.py` inside a fresh copy of `src`; every edit asserts that the text it replaces is there exactly once.

| file (added lines) | what |
|---|---|
| `arguments.py` (new, 50) | `AFTER`, `INVERSE`: how the eight orientations compose, computed from `apply_dihedral_transform`; `view_change(shown, asked)`: the two renaming tables; `hard(logits, hardness)`; `renamed(choice, names)` |
| `common.py` (149) | switches `ARG_COLOURS ARG_POSE ARG_SOFT ARG_BIND VIEW_SWAP VIEW_SWAP_FULL PROGRAM_PAST OUTPUT_RULES_KINDS LEND LEND_FROM`; `encode_context(.., demo_view)`; `ARCExampleDataset.demonstration_view`, `.lent_operations`; `build_training_sequence(.., borrowed)`; `collate_examples` writes `plan["move"]` (tables per pair, and whose last step each pair hands over) |
| `neo_program.py` (100) | `Program`: `ask_colour`, `tell_colour`, `ask_pose`, `tell_pose`, `same`, `past`; `arguments`, `told`, `in_view`, `said`, `matches`, `so_far`, `harden`; `write_step` returns the read in the pair's own view and in the target's |
| `tinytransformer.py` (63) | `move` handed through `_programmer_codes`, `_start_writing`, `_write_after`, `_written`, `_write_codes`; `_tell_cells` after `_loop_input` in the packed pass, the dense pass and the prompt of cached decoding |
| `train.py` (7), `build.py` (12) | `harden` at every epoch start; view swap and lending share saved in the checkpoint and compared on resume |
| `output_rules.py` (83) | the wide set: `kept_back_wide`, `told_wide`, `drawn_wide`, `borrowed_rule`. `KINDS=cells` leaves out the turns and may be used with RE-ARC's grid scaling |

CHECKS RUN (CPU, small network, `check_args.py`, `check_loader.py`, `check_lend.py`)
- Switches off: the original `src` and `src_new` give the same bits, packed and dense, for `end`, `each`, `vectors` and read-all.
- Arguments, binding, swap on: packed split path = dense path to 3e-15; prompt of cached decoding = dense path to 1e-15 (answer tokens are told nothing in both, so the steps after the prompt are the old code); programs written by each pair ALONE and renamed by hand give the packed answers to 2e-7, with a borrowed last step too (without renaming they differ by 1.7 to 2.9).
  For `each`, `end`, `vectors`, with and without `PROGRAM_PAST`; for read-all all but the renaming by hand. The loss reaches all new weights. The reference two-pass path (`CODE_PASSES=full`) is refused with these switches.
- Real sequences of the base setting: 300 with swapped views (69 with a protected colour) and 387 borrowers in 60 batches: every borrower's target is the lender's operation, seen through the very renaming its step gets. 1.4 ms a sequence.
- Not tested: a GPU, `torch.compile` (one new graph for batches with `move`), memory, speed.

Still to change before the first run: two old checks count the returns of `write_step` (`external/mdlarc_neo_program_check.py` lines 312 and 585, `mdlarc_neo_program_train_check.py` line 192).

THE CONTROL MODELS use the same switches: `PROGRAM=vectors` (codebook-free; arguments, binding, swap and lending as here) and `PROGRAM_READ=all` with `PROGRAM_WRITE=end` (unordered; every place has its own argument tables, and the lent step is place 6).


## 9. Cost

- 450 epochs of about 37.5 s = 4.7 h, plus 14 min of evaluation; the 330 epochs of an ablation 3.5 h. About 50 GiB on the GPU (a guess from `each`: 49.1 GiB peak; the additions are small). 1.1 GiB of disk a run. RE-ARC setting 9 h.
- Loader: +1 ms a sequence.
- Engineering left: the three lines in the old checks, one GPU smoke test of two epochs with the four-path check. The measuring script exists (`lent_use.py`; its chain was run with a random network on the CPU, never with a trained one).


## 10. Runs (GPUs 0 to 3, base setting, seed 42 unless said)

Common: `SOURCE=mdlARC_neo_args PROGRAM_WRITE=each OUTPUT_RULES_KINDS=wide`. A = `ARG_COLOURS=2 ARG_POSE=1 ARG_BIND=1 ARG_SOFT=0.6 VIEW_SWAP=1 VIEW_SWAP_FULL=150`; L = `LEND=1 LEND_FROM=270`.

| wave | run | setting | asks |
|---|---|---|---|
| 0 | smoke | A + L, `OUTPUT_RULES=0.2`, 2 epochs with `LEND_FROM=1 VIEW_SWAP_FULL=1`, 2 views | does it compile, how fast, how much memory |
| 1 | **R1 design** | A + L, `OUTPUT_RULES=0.2`, 450 epochs | everything |
| 1 | R2 same data, no arguments, no lending | `OUTPUT_RULES=0.2`, 450 | is it the data? |
| 1 | R3 lending without arguments | L, `OUTPUT_RULES=0.2`, 450 | what do arguments add? (borrowers only where the colours happen to be called the same, no turns) |
| 1 | R4 arguments without added operations | A with `VIEW_SWAP_FULL=110`, `OUTPUT_RULES=0`, 330 | idea B by itself, against `each` 53.4: the score part alone |
| 2 | R5 codebook-free | R1 with `PROGRAM=vectors` | does the codebook matter? |
| 2 | R6 unordered codebook | R1 with `PROGRAM_READ=all PROGRAM_WRITE=end` | does order matter? |
| 2 | R7 | R1 with `PROGRAM_PAST=1` | can order cost nothing? |
| 2 | R8 | R1, seed 43 | |
| 3 | R9 best setting | R1 with `KINDS=cells`, RE-ARC, 9 h, and its codebook-free partner | only if R1 and R8 pass criteria 1 to 3 |

R1 in full: `SOURCE=mdlARC_neo_args PROGRAM_WRITE=each ARG_COLOURS=2 ARG_POSE=1 ARG_BIND=1 ARG_SOFT=0.6 VIEW_SWAP=1 VIEW_SWAP_FULL=150 OUTPUT_RULES=0.2 OUTPUT_RULES_KINDS=wide LEND=1 LEND_FROM=270 ./run_args.sh neo_on_arc_base_args_lend_s42 0 base codes 512 32 1 450`

If only one GPU is free for this idea: R1 first, then R3. R3 differs from R1 in the arguments alone and answers whether this angle adds anything to lending.
Wave 2 starts only if R1 passes the gates of section 12. The old finished runs serve as further controls (`each`, read-all, vectors, vectors with rules25 57.8).


## 11. Criteria, fixed now

"Tasks that never met it" = the 20% of tasks from which `kept_back_wide` keeps the kind. All measured with `lent_use.py` on pairs of the training assets, 600 groups; no test answer of the evaluation is used for 1 to 5.

1. **One code, one operation.** The step 6 code alone names the kind (five kinds; table from half of the tasks, read on the other half): at least 60% on demonstrations of tasks that met the kind and at least 45% on tasks that never met it, and at most 5 codes a kind in effect.
   (rules25: a turn told in 36.7%, 50 codes a turn. Small world 63 to 70 / 49 to 56% and 2.4 to 3.1; chance 20%.) R2 has to stay at least 15 points below, otherwise the test does not tell the design from the data.
2. **The code does the operation elsewhere.** Borrowers that never met the kind, questions whose plain version is right, whole answer right, mean of the four kinds told by colours: `lent` at least 30%, two or more kinds at 30% each, and at least 5 times `wrong` and 5 times `nothing`. (rules25's comparable numbers: 2.6 against 2.3. Small world, mean of the three kinds told by colours: 49, 30, 30% in three seeds; codes with lending but
   without arguments 26%.) **My small world with the schedule of the design would fail this criterion in two of two seeds** (one kind at 77%, the others at 0 to 14%); only the lucky seed passes. If only *frame* works, the result is "one primitive", not "primitives". The colours of the lent step are renamed at random, so this also asks that the ARGUMENT and not the code decides the colour. Turns are reported and expected to fail.
3. **The arguments are used.** A colour that only a pair's output shows is among that pair's colour arguments in at least 95%, a colour that neither grid shows in at most 25%. (The threshold has to be high: an untrained small network gave 73 and 28% on a dozen questions; why, I did not look into.)
4. **Codes are blind to the view.** The same step 6 code when an operation's demonstrations are shown in other colours and another orientation: at least 85% (`each`: 9% in other colours, 38% in another orientation). The score with the demonstrations in another view within 1.5 points of the ordinary score.
5. **Shared.** The commonest code of each colour kind is used at step 6 by at least 30 ARC tasks shown without an added operation, or the design says openly that its operations live only in the added data; the ARC training tasks that ARE one of the kinds (3 exchanges, 5 recolourings, 4 of "keep") hold that kind's code in at least half of their pairs.

6. **Score** (400 evaluation tasks, 80 views, two answers): mean of R1 and R8 at least 55.4 (`each` + 2) and at least R2 + 2. To say "the program costs nothing any more": at least 56.5, the unordered model, and not more than 1 below R6. Tasks with two or more needed colours at least 38% (now 20 to 30). Best setting at least 69.5.
   Under 51.4 (`each` - 2) the change hurts, whatever the codes do.

My own odds (guess): criterion 1 passes 60%, criterion 2 25%, the base score reaches 55.4 35%, 56.5 20%.

The claim "codes are primitives" needs 1 AND 2 in R1 and R8. A higher score without them is reported as "arguments help", not as primitives. If R5 passes 2 as well as R1 does, lending makes the operations and the codebook only names them; that also has to be said.


## 12. What would show that it fails, early

- **Epoch 150 of R1** (all views swapped, arguments still nearly soft): a colour only the output shows is an argument in fewer than 85%. From here on only the arguments can carry such a colour, and two of four seeds of the small world did not learn it when the share did not rise slowly. Stop, repeat with `VIEW_SWAP_FULL=300`; if that fails too, `VIEW_SWAP=0.5`.
- Epoch 250 (no lending yet): questions with an added *recolour* or *keep* right in fewer than a third of the cases in which *frame* is right. Then the arguments are painted but not found, as in most of my small runs; go on, but do not expect criterion 2 from these kinds, and start R3 (lending without arguments) early.
- Epoch 350: `lent` not above `wrong` + 5 points on tasks that met the kind. Lending does not take; stop, and give the GPU to R4 + `PROGRAM_PAST`.
- Training loss of plain sequences more than 5% above `each` at the same number of plain visits at epoch 250.
- In the end: codes at step 6 told by kind but `lent` = `wrong` on tasks that never met the kind. Then the codes are labels of the operation that the executor learned per task: the present state in a new dress.


## 13. Attack on my own design

1. **It makes primitives only where the data maker put them.** Four operations told by colours and the turns, in the last step. 19 of 1,307 tasks are such an operation. This proves that the codebook CAN hold primitives in a model that also solves ARC, not that ARC is solved with them. I know no cheap way round this; widening the operations is the honest next step.
2. **The turns will probably fail, and with them the orientation argument has no proven use.** Operations that move cells or have a direction were not carried in my small world, nor in the causal small world of the `theorizing` design [read]; and the ARC executor writes token by token and never holds the unturned answer. That is why four of five kinds work cell by cell and why criterion 2 is asked of those.
   I keep the eight poses because without them a swapped orientation has nowhere to go and the codes would have to hold it; `ARG_POSE` costs 21,500 weights. If the pose turns out unused, swapping colours only is the simpler design.
3. **Binding is a hint about what matters, and it may be useless** (which cells have the colour). It is an inductive bias for colour operations, in the way the grid positions are one for geometry. The codebook-free and the unordered model get it too, so the comparison stays fair, but part of any gain in score will be the bias, not the program.
4. **View swap may cost score**: at evaluation both sides share the view, and training on the same view is what the baseline does. R4 measures this alone. In the small world the same-view and other-view scores were equal.
5. **Lending puts the operation in step 6 by decree.** For a task whose own last step is needed, a borrowed step takes its place away: steps 1 to 5 must then carry the whole rule. In the small world that cost nothing on tasks with at most one needed colour and 0 to 4 points on tasks with two (87 against 88 and 92%); with codes alone it cost 19.
6. **Confounded with the change of data.** R2 is therefore as important as R1.
7. **One small world, few seeds, and fragile learning of the arguments.** One code a kind came back in all three seeds, but the world has 64 tasks and an executor that sees all cells, finding a colour was learned by one run of five, and I changed the schedule after seeing a seed fail. The same can happen on ARC: once all views are swapped only the arguments can carry a needed colour, and if they are not used the 338 tasks that
   need one are lost. The gate at epoch 150 is there for this and is the most important one.
8. **An argument could be unused**: 57% of ARC rules need no new colour, and "none" is not forced. Then the arguments would carry noise that names the task. `lent_use.py` reports how often two pairs of one task choose the same arguments; if they disagree there, add dropout of the arguments, not a label.


## 14. Files (all in this folder)

`src_new/` the changed code; `make_patch.py` makes it from a fresh copy; `run_args.sh` run script; `lent_use.py` the direct test of one code = one operation; `check_args.py`, `check_loader.py`, `check_lend.py` checks; `example.py` the worked example;
`row4.py`, `row4/` small world and its results, `table.py` the table of section 4; `p1_where.py`, `p1d.py` (scores by needed colours), `p2b.py` (colour codes), `p3_transplant.py` (a step moved between tasks), `p5_look.py` (rules25), `p7_needs.py`, `p10_two.py`, `c5_tasks.py` probes on trained models, with their `.txt`.
