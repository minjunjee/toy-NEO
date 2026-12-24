# Lent steps: a code has to do its work in another task's program, and what a program leaves unexplained is read like a demonstration of its own

Label: theorizing (ideas C and E). 2026-12-24. No GPU used, nothing outside this folder written, no process of others touched.
Marks: [measured] by me on CPU, [read] in the project's files, [guess] my own expectation. All small-world numbers come from tiny models and artificial tasks; they say what CAN happen, not what the ARC model will do.


## 1. The design in one paragraph

A program gets a place for an operation beside the codes that are read from a demonstration. Five codes are read from the pair as today and stand in loop iterations 2 to 6; iteration 1 reads the blank, "nothing more to do". In about 28% of
the training sequences three sequences of a batch belong together and share one operation. The LENDER's demonstrations show the operation alone, on its own task's outputs. Its code 1 is lent: it is put into the operation's place of two borrowers, whose question is "your task's
rule, then that operation". One borrower's demonstrations do not show the operation at all, so the loss can fall only if the lent code does the same work in any task's program. The other borrower's demonstrations show rule and operation fused, so its own codes pay by being
the rule WITHOUT the operation. No loss is added; no code gets a label. At test time a program is found by explaining: run it on the demonstrations, take (what it gives -> the true output) as a new demonstration, read it, carry that out as well, and keep it only when more
demonstrations come out right. Execution feedback thus costs nothing in training. In a small world with a token-by-token executor (two seeds) one entry of the codebook then does its operation in 69 and 77% of all other tasks' programs, and in 55 and 63% of those it was never trained with;
the same data without lending give 2 and 1%, although there too the code can be read off (85%).
What I do not claim: that ARC tasks with a private rule become compositions of primitives, or that any probe of mine shows a higher ARC score.


## 2. Why the present codes cannot become operations (measured on the finished rules25 model)

1. Replacing any single step of a turned program by the step of another task with the same turn: 15 to 18% of the questions keep all tokens that tell the turn, the same as with a step from an unturned program (16 to 18%). Steps 2 to 6 of another task's turned
   program put into the unturned one: 13.3% against a zero line of 5.2%. 173 questions, epoch 300. [measured]
2. Same task, other turn: the same code in 28 to 32% of the steps. Other task, same turn: 1.5 to 1.8%. Other task, other turn: 0.6 to 1.0%. [measured]
3. The programmer sees the turn better when the task's own rule is out of the way: a linear reader on the vectors names it on new tasks in 54.8% when the pair is (task's output -> turned output), in 36.2% when it is (input -> turned output); chance 12.5%, 260 tasks.
   That something was turned at all: 97.1% and 84.3%. [measured]
4. The executor cannot do it either: turns alone on grids of other tasks are exactly right in 19.0% (left-right and up-down flips 58%, diagonal flips 8%, quarter and half turns 0%; 12 questions a turn). [measured]
So two things are missing: a reason for the code to be the same in another task, and a way to read an operation that is hidden behind a rule. 25% of the same kind of data gave neither.
The argument behind it: for a private rule that occurs in one task only, "the rule, then g" written as two codes is no shorter than one name, unless g's code has to be usable elsewhere. Lending is exactly that "has to".


## 3. Mechanism

SHAPES. Width W = 384, 6 loop iterations, P pairs in the microbatch, 512 codes of 32 dimensions, one write matrix for all places (as today).

    raw     = rms_norm(END state [P, W]) @ read [5, W, 32]              five codes a pair (today six)
    values  = nearest codes v1..v5, straight-through                    [P, 5, 32]
    place 1     = blank                                  (plain sequences, lenders, and EVERY path outside training)
                = v1 of the lender's pair @ write        (borrowers)
    places 2..6 = v1..v5 @ write
    program = [blank, place 1 .. place 6]                                [P, 7, W], read exactly as today: iteration t reads entry t
    lent [P] = the lender's pair, -1 for none; not given = -1 for all

THE GROUPS: three sequences of one microbatch and one operation g; 9 of 32 sequences = 28%.

    lender   demonstrations and question (y_B -> g(y_B)), y_B the outputs of its own task B      program: blank + its five codes
    plain    demonstrations (x -> A(x)) as they are, question x_q -> g(A(x_q))                   program: the lender's code 1 + its five codes
    whole    demonstrations (x -> g(A'(x))), question x_q -> g(A'(x_q))                          program: the lender's code 1 + its five codes
    the other 23 sequences: token for token as today                                             program: blank + their five codes

g is one operation of the library (stage 1: the 7 turns and the exchanges of two colours of output_rules.py; stage 2: the 26 kinds of varied_rules.py). It is chosen in the frame the model sees, after the sequence's own orientation and colours, so it is the
same operation for all three. It is used only if the lender's demonstrations tell it (the test of output_rules.told, for all three questions) and never if it is a turn kept back from a borrower's task.

WHY THE FIRST PLACE. The answer is written token by token. The first row of a turned answer is a column of the upright one, so a turn has to be known BEFORE the rule is evaluated at a cell; a change of colours can come at the end. I expected this from the real model's
errors (section 2, point 4), and the small world with a token-by-token executor shows it: turns and flips work from the first place (73 and 80%, two seeds) and hardly from the last (16%); a recolouring the other way round (21 and 31% against 85%).
The place is the order in which the executor uses the codes; in words the program still says "the rule, then g".

WHAT EACH PART IS FOR (whole-grid small world)
- lender: teaches pair -> code with no task in the way.
- plain: the operation can come from nowhere but another task's program. Without this borrower the lent code works in 67 / 57% of the programs (met / kept back) instead of 83 / 75%.
- whole: g is supplied already, so holding it in the own five codes as well would apply it twice. Without this borrower the program run on the demonstrations gives the rule's own output in 41 / 43% of the cases instead of 70 / 63%, and compositions are solved in 42 / 43% instead of 66 / 58%.

LOSSES. As today: answer tokens, exits (weight 0.3), codebook loss. Nothing added. A borrower's loss reaches the programmer through both sequences (checked in the draft).

WHAT LIMITS A STEP. One code of 512, chosen from a pair of another task, so it cannot hold anything about the task it works for. It is NOT limited in how many cells it changes: a turn changes nearly all, a recolouring few.
Rejected limits: small rank of the change, difference of states before and after, noise on codes. None of them says that the effect must be the same elsewhere, which is the thing wanted. Lending says that and nothing else, and the test of success is the same act: run code c on
other tasks' grids and compare.

THEORIZING AT TEST TIME (nothing is learned for it)

    program = read(demonstrations), place 1 blank;   z_i = answer decoded from x_i, for every demonstration i
    all z_i = y_i: done
    else r_i = read(z_i -> y_i);  two candidates:   (a) code 1 of r in place 1 of the program      (b) the finished grid z goes through a second run, with r as its program
         keep a candidate only if it makes more demonstrations right (cells break ties; (b) wins a full tie);   then answer the question the same way

"Done" is not learned, it is the fact z_i = y_i. The rest (z_i -> y_i) looks like what a lender shows, so the ordinary reading reads it.
Why this and not the built PROGRAM_WRITE=executed: there later codes see at most 16 wrong tokens with the true earlier output shown. If y is a turned grid, what the program would write after the first tokens of the TURNED answer is not the rule's output, and the rest is no operation any more.
A finished grid is needed; decoding grids in every training step is out of reach (hundreds of decoding steps a batch), and with lending it is not needed: in training the operation comes from the lender.


## 4. Worked example (the code numbers are invented)

Task A: "fill every closed shape with yellow". The answer asked is that, then a quarter turn to the right, a pair of task and turn never met in training.
1. Training, lender: task B is "keep the largest object". Its outputs are shown next to their quarter turns. The five codes read are (211, 211, 40, 211, 7). Code 1, 211, is lent.
2. Training, plain borrower: another visit of A. The demonstrations show filled shapes, upright; its five codes = (88, 88, 14, 88, 301), as today a name for "fill closed shapes yellow". Place 1 = 57, lent by a sequence that shows a flip. The target is the filled grid, flipped.
   If 57 meant "that other task, flipped", the answer would be wrong; the gradient changes the lender's reading and the executor until it means "flip what comes out".
3. Training, whole borrower: a task whose outputs are all turned a quarter; place 1 = 211. The own five codes learn to be the same as without the turn.
4. Test. The programmer reads (x -> filled and turned): (88, 88, 14, 88, 301), place 1 blank. Decoding the demonstrations gives filled grids, upright: 0 of 3 right.
5. The rest (filled grid -> filled grid turned) is read: (211, 211, 40, 211, 7). Candidate (a), the program (211 | 88, 88, 14, 88, 301): 3 of 3 right. Candidate (b), the finished grids through (blank | 211, 211, 40, 211, 7): 3 of 3 as well.
   A full tie goes to (b), which was the safer one in the small world; the tool reports both. The question is answered the same way.
6. A task of ARC that IS a quarter turn has the same pairs as a lender, so its first code is 211. This is the sharing with ARC tasks that the design gives.


## 5. Probe (CPU)

### 5.1 The small world
3x3 grids, 5 colours, 100 tasks: 24 ARE an operation, 36 END in one that is never shown apart, 40 have a private rule (random cell map and colour map). 12 operations: 7 turns and flips, 2 gravities, 2 wraps, 1 recolouring. Three are kept back from every task.
4 steps (3 codes read + 1 place), 128 codes, 2 demonstrations. Percentages are answers exactly right. "a / b": operation met with the task in training / kept back from it.

FIRST FORM, plain networks as reader and executor, 12,000 updates, seed 0: the idea and its rivals

| | plain tasks | composition, read from its demonstrations | code read from the operation alone, put after the plain program | plain program alone (zero line) |
|---|---|---|---|---|
| compositions + operations alone | 96.7 | 16.9 / 18.3 | 8.3 / 7.1 | 9.1 |
| + lending | 98.0 | 17.6 / 16.5 | 59.6 / 44.6 | 9.6 |
| + execution feedback in training, no lending | 95.1 | 28.0 / 24.1 | 30.5 / 20.7 | 9.0 |
| + lending + execution feedback in training | 96.0 | 52.9 / 47.5 | 75.6 / 72.0 | 9.7 |
| + lending + a loss that pulls a composition's program to the lent one | 95.9 | 10.0 / 8.4 | 10.1 / 5.6 | 10.1 |

Lending makes the code transportable, feedback makes compositions readable, only both do both. Feedback alone is a weak form of the same pressure. The extra loss hurt and is dropped.

THE FORM PROPOSED, but the operation's place last and a whole-grid executor (800 questions a number, +-3)

| | seed | plain tasks | composition, read once | composition, with the loop (a) | operation's code put into the plain program | zero line | code 1 tells the operation (new demonstrations) | codes an operation | its code in tasks that ARE it |
|---|---|---|---|---|---|---|---|---|---|
| same data, nothing lent | 0 | 99.1 | 19.8 / 16.2 | 18.6 / 15.0 | 10.1 / 6.4 | 10.9 / 7.0 | 90.2 | 2.8 | 46% |
| | 1 | 98.3 | 19.6 / 16.0 | 18.6 / 15.3 | 6.2 / 7.5 | 8.1 / 8.5 | 89.7 | 2.8 | 48% |
| LENT | 0 | 99.0 | 17.7 / 17.7 | 63.2 / 55.5 | 82.5 / 73.3 | 8.4 / 7.8 | 93.5 | 1.6 | 71% |
| | 1 | 98.6 | 21.0 / 18.1 | 68.9 / 59.9 | 84.1 / 77.0 | 11.5 / 8.4 | 93.5 | 1.7 | 75% |
| only plain borrowers | 0 | 99.4 | 17.5 / 18.4 | 41.7 / 43.1 | 87.9 / 81.5 | 9.3 / 9.7 | 92.0 | 1.4 | 85% |
| only whole borrowers | 0 | 98.9 | 20.7 / 17.2 | 68.9 / 60.4 | 66.5 / 57.4 | 12.3 / 7.5 | 94.2 | 1.8 | 72% |
| LENT, free vectors instead of codes | 0 | 99.3 | 21.3 / 19.0 | 75.5 / 67.9 | 87.7 / 81.4 | 12.1 / 7.9 | - | - | - |
| LENT, but the lender's question answered from code 1 alone | 0 | 98.1 | 13.8 / 14.1 | 46.6 / 35.6 | 65.8 / 53.5 | 11.0 / 9.3 | 93.5 | 1.5 | 81% |

THE FORM PROPOSED WITH A TOKEN-BY-TOKEN EXECUTOR, as the ARC model has one: a causal transformer that writes the answer cell by cell, two layers a step shared by all steps; 9,000 updates (400 questions a number, +-5)

| | seed | plain tasks | composition, read once | loop (a), inside the program | loop (b), second run | operation's code put into the plain program | the same, 7 turns and flips / recolouring, met | plain program, then the operation's own program as a second run | codes an operation |
|---|---|---|---|---|---|---|---|---|---|
| same data, nothing lent, place first | 0 | 98.5 | 21.0 / 18.0 | 13.2 / 14.5 | 21.0 / 21.8 | 1.5 / 1.0 | 2 / 0 | 90.5 / 88.5 | 4.5 |
| LENT, place FIRST (proposed) | 0 | 99.0 | 20.0 / 18.5 | 65.2 / 52.0 | 66.8 / 60.0 | 64.0 / 49.8 | 73 / 21 | 89.7 / 84.8 | 3.9 |
| | 1 | 99.5 | 19.8 / 19.2 | 65.5 / 53.0 | 68.3 / 60.5 | 71.2 / 61.3 | 80 / 31 | 93.0 / 90.2 | 2.8 |
| LENT, place last | 0 | 99.5 | 19.8 / 18.8 | 29.5 / 19.5 | 64.7 / 56.2 | 26.0 / 15.7 | 16 / 85 | 90.2 / 87.7 | 3.2 |
| LENT, place first, lender's question from code 1 alone | 1 | 100.0 | 12.5 / 8.5 | 46.3 / 24.8 | 52.2 / 48.8 | 4.5 / 3.0 | 5 / 6 | 71.5 / 65.5 | 2.4 |

ONE CODE = ONE OPERATION, asked directly: the commonest code 1 of each operation, one entry of the book, put into the operation's place of EVERY task's plain program.

| | tasks that met the operation | tasks that never did | no code |
|---|---|---|---|
| token by token, place first, lent, seeds 0, 1 | 68.8, 76.7 | 54.9, 63.4 | 9.3, 9.4 |
| token by token, place first, nothing lent, seed 0 | 1.8 | 0.8 | 9.3 |
| whole grid, place last, lent, seeds 0, 1 | 87.5, 88.6 | 80.6, 82.9 | 10.2, 10.2 |
| whole grid, place last, nothing lent, seeds 0, 1 | 9.3, 9.0 | 7.4, 7.2 | 9.9, 10.0 |

In all four lent runs the twelve operations have twelve different commonest codes. The code is added only when it explains more, so plain tasks stay where they were (98.6 -> 98.6, 99.8 -> 99.8).

### 5.2 The real model and the real data
- Section 2.
- lent_steps.py (draft) on 3,000 groups of the base setting's real sequences: an operation fits all three in 90.6% (46.1% turns, 44.5% exchanges), 4 ms a group, 4,019 tokens a group instead of 4,157; the grids "as seen" give the loader's own tokens in 9,000 of 9,000 sequences.
- neo_program_lent.py (draft of the changed Program, 22 new lines): switched off it has the same weights and the same reads bit for bit; switched on, the five codes read from a pair are unchanged, the operation's place is the blank or the lender's code 1, and a borrower's loss reaches exactly the lender's pair and its own;
  in all eight forms (codes or free vectors, step by step or all at once, place first or last).
- Nothing of this was trained on ARC.

### 5.3 What spoke against the idea
1. My first version (operation codes exchanged between two compositions, no lender) did nothing: 8.1 / 5.8, zero line 8.7. The part that stays behind had read the operation too.
2. Lending alone does not make compositions readable (17 to 21% in every run without the loop). Without the loop the design is worth nothing on compositions.
3. "Code 1 tells the operation" is reached WITHOUT lending as well (85 to 90%). A test that only reads codes would have passed the control. Only putting the code to work separates them.
4. The codebook is not what makes the step: free vectors do as well or a little better. Codes give nearly the same at 9 bits a step.
5. A lender that has to answer from code 1 alone, which I wanted because it is the purest form, made everything worse in both worlds. Dropped.
6. Tasks that END in an operation, never shown without it, do not use its code (0.0% in every run). They stay names.
7. In the token-by-token world one place does not suit every operation (turns first, recolouring last), and an operation still has 2.8 to 3.9 codes, not one.
8. A rival without lending: the "whole" demonstrations asked for the rule's own output, the rest done by a second run. It solves compositions about as well (60 / 52), but its codes are worse: 7.5 codes an operation, told in 56%, used in 24% of the demonstrations of tasks that ARE the operation (against 1.6, 93%, 71%). Whole-grid world, one seed.


## 6. Why codes become primitives, and which do not
1. A lent code meets a different task every time: over a base run about 150,000 lenders lend to twice as many programs, about 11,000 lenders for each turn. A code that holds anything of its own task is wrong there; one that holds only g is right everywhere.
2. One code: only code 1 travels, so g cannot be spread over a program (rules25: 50 codes in effect a turn).
3. Shared with ARC tasks: one reading function writes code 1 of every pair. In the small world tasks that ARE an operation have its code in 71 to 75% of their demonstrations (whole grid; 32 and 45% token by token, against 28% without lending), private tasks in 0.0 to 0.2%.
4. It is a step and not only a name: it works together with five codes of another task that it has never met.
WHAT STAYS A NAME, said plainly. The five codes of a task with a private rule. Nothing here splits a rule whose parts occur nowhere else. In the base setting 41 of 1,307 tasks are one library operation and 16 more are two; 170 of 391 ARC programs contain one as a step, 79 as the last step [read].
After this change the book holds real primitives for the library's operations, shared by all tasks in training and by the ARC tasks that are such an operation, beside names for the rest. A wider library and BARC (1,273 tasks that are a library operation [read]) widen the first part. That is stage 2.


## 7. Why the score should rise, and how sure I am
- No probe of mine shows a higher ARC score. For stage 1 my honest expectation is "no worse than NEO within the seed spread" [guess].
- For it: lending cost plain tasks nothing in the small world (99.0 and 98.6 against 99.1 and 98.3 for the same data without it), and the six free vectors trained with added operations scored 57.75 against 56.6 [read]. Against it: NEO itself fell to 48.5 with them, and its accuracy on training sequences from 88 to 66%.
- The loop will hardly change plain evaluation tasks: their demonstrations are in the training set and come out right already, so nothing is left to explain. It pays for compositions.
- The lever for the score is data: BARC gave Looped mdlARC 59.25 -> 67.5 in the base setting and nothing in the best one [read, without NEO parts]. Stage 2 joins lending, BARC and the 26 kinds in a 9 h run and gives the controls the same data. I would expect 55 to 60 for NEO there [guess].
- If it has to be the codes themselves that raise the score, this design does not promise it. It gives steps that work outside the task they come from, which is the condition for any search over programs to be worth its time.


## 8. Code changes
New copy of the tree, mdlARC_neo_next -> mdlARC_neo_lent. Lines are those of /data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_next/src today.
1. common.py after 128: LENT = float(env MDLARC_NEO_LENT, "0"), 0 to 0.5; needs PROGRAM != off, CROSS_TAIL = 1, OUTPUT_RULES = 0, one GPU. LENT_AT = env MDLARC_NEO_LENT_AT, "first" or "last". LENT_FROM = env MDLARC_NEO_LENT_FROM: "lender", or "none" for the control L2 (the same sequences, six codes read from
   the own pair as today, and the plain borrower's demonstrations show g too, since nothing else would tell it). GROUP_SEQUENCE_FORMAT (118): + f"_lent_{LENT_AT}" when LENT > 0 and LENT_FROM = lender, so that a checkpoint cannot be read in the other form.
2. lent_steps.py, new, from the draft in this folder: seen, fitting, rewritten, lent_rows. Uses alike, carried_out, kept_back of output_rules.py unchanged.
3. common.py, collate_examples (2129): first choose mapping and orientation of all examples as now, then build. With dataset.lent > 0: n = round(share * batch / 3) groups on the first 3n places (the sampler has shuffled them); pairs = seen(...), g = fitting(...), rewritten(...); tokens from
   encode_context(pairs[:-1], pairs[-1]), positions from compute_positions_3d, as in the last lines of build_training_sequence (1363). Everything else through build_training_sequence as today. Seed: schedule_seed(dataset.seed, task, pair, visit of the group's first example, "lent-v1"). No operation fits, or longer
   than max_seq_len: the three stay as they are. pair_identity has to be off (it is).
4. common.py, packed_prefix_layout_for_batch (2105): argument lender_of [sequences]; after build_code_once_plan: plan["lent"] = lent_rows(plan["pair_sequence"], lender_of), always there while training with lending (all -1 without a group), so nothing is compiled twice. _code_once_plan already moves every tensor of the plan to the GPU.
5. neo_program.py: the draft (constructor argument lent, new method places, forward(states, lent=None)); for PROGRAM_WRITE=each: finish(reads, steps, lent) builds the places from the stacked values the same way, so write_step has to hand back its value as well. count, restart, report see five steps.
6. tinytransformer.py: 1443 Program(config.d_model, (PROGRAM_LENGTH or config.loop_iterations) - 1, ..., lent=LENT_AT) when lending; _write_codes (1912) and _written (1951) take lent=None and hand it on; _programmer_codes passes plan.get("lent") at 2017. _pin_at needs no change: iteration t reads entry t.
   With each: _write_after (1940) says done after iteration 5.
7. build.py 574-579 and train.py 2042: dataset.lent for training only; "lent" stands in the checkpoint and is checked on resume, like output_rules.
8. mdlarc_neo_program_run.sh: LENT, LENT_AT and LENT_FROM among the switches.
THE FOUR PATHS. (a) Split training path, _forward_varlen 2824-2865, and (b) full reference path, 2902-2915, both hand plan["lent"] to _written; the pairs stand in the same order. (c) _forward_padded 2595 and (d) forward_generate 3227 hand nothing: nobody lends, the operation's place is the blank. Without a group in the batch all
four give the same program. The evaluation is that of today, 80 views, one reading. With MDLARC_NEO_LENT=0 every tensor, name and random draw is as today.
CONTROLS. PROGRAM=vectors and PROGRAM_READ=all need no further line: places() lends free vectors as it lends codes, and with all codes read at once the lent one is one more term with its own matrix.
CHECKS before the run (mdlarc_neo_program_check.py): off = bit-identical; four paths equal without groups; (a) = (b) with groups; changing a lender's demonstrations changes its borrowers' logits and no others; changing the operation in the plain borrower's TARGET only changes no code; compiled = not compiled.
TOOL (new, scripts/arc/mdl_lent_use.py, about 200 lines on top of mdl_operation_use.py): code 1 of (y -> g(y)) on evaluation tasks' outputs, table on half of the tasks; that code in entry 1 of code_pin (entry 0 is the blank outside the loop); the operation's own program as a second run on the finished grid; the loop with forward_generate on the demonstrations.
Exits: in my token-by-token runs with the first place the borrowers had no loss after the earlier steps; in the whole-grid world leaving it in made no difference (83.6 against 83.3). I would leave them as they are and save the change.


## 9. Cost
- Training: time and memory of NEO's base run, 3.5 h and 50 GiB: no new pass, no decoding, 1% fewer tokens [tokens measured, time a guess]. Loader: 4 ms a group, three groups a batch.
- Evaluation as today, 17 minutes [read in the log of rules25]. The tool: one view, up to three rounds of decoding all demonstrations, below an hour [guess].
- Writing: about 200 lines in the tree and 200 in the tool; two drafts exist and are checked. One evening for a person who knows the code [guess].
- Disk: below 10 GiB.


## 10. Runs, in order
Stage 0, two GPUs, 40 minutes: 60 epochs (a schedule of its own) with LENT_AT=first and LENT_AT=last; keep the one with the lower loss on the plain borrowers' questions, turns and exchanges counted equally. Only training questions are used for this choice.
Stage 1, base setting, seed 42, 330 epochs, share 0.28, four GPUs at once, 3.5 h + evaluation + tool:
  L1  NEO with lending
  L2  the same sequences, nothing lent (LENT_FROM=none): is it the lending or the operation-alone data?
  L3  free vectors with lending (PROGRAM=vectors): is a codebook needed?
  L4  codes without order with lending (PROGRAM_READ=all): is a program needed?
  Beside them, already there: rules25 48.5; vectors with rules25 57.75; NEO 51.6 / 49.4; six vectors 58.0 / 55.1; `each` 53.4; one vector 62.4 / 60.5.
  Look at epoch 60: lenders' questions right in fewer than 30%: stop, there are too few of them.
Stage 2, only if L1 meets criteria 1, 2, 3 and 5: L1 with seed 43 (3.5 h). Then 9 h: 40% plain base tasks, 18% BARC, 14% lenders, 28% borrowers, the library of varied_rules.py; for L1, L3, L4 and for plain NEO + BARC of the same length.


## 11. Criteria, fixed now
On evaluation tasks, one view, by the tool; the table from half of the tasks, everything read on the other half; turns and exchanges apart.
1. READING. Code 1 of (y -> g(y)) names the turn in at least 80% (always "nothing" 16; rules25, best step 36.7), at most 5 codes in effect a turn (rules25: 50). L2 may pass this; alone it proves nothing.
2. DOING, the direct test of one code = one operation. The one commonest code of an operation, put into the operation's place of another task's plain program, gives the exactly right changed answer in at least 40% of the questions whose unchanged answer is right (turns), at least 20 points above L2; the code of another
   operation in at most 5%. rules25 today: deciding tokens 2.3 -> 2.6. For exchanges the number is reported and the 40% may be met by the second run, because the first place does not suit them.
3. NEVER MET. The same for turns kept back from the task, at most 15 points lower (small world: 10 to 14).
4. THEORIZING. Changed evaluation questions answered from their own demonstrations with the loop: exact at least 15% for turns (rules25 3.1) and 30% for exchanges (16.4), and at least twice both the value without the loop and L2's value.
5. SHARED WITH ARC. Base tasks that are one turn, flip or exchange have that operation's commonest codes (at most 3) as code 1 in at least 50% of their demonstrations, all other tasks in at most 2%.
6. SCORE, stage 1. Below 46.9 (NEO's mean 50.5 - 3.6): the design costs score and stops. A rise is claimed only from 54.1 on and only if seed 43 repeats it.
7. SCORE, stage 2. At least 58 to say "higher than NEO"; at least 3.6 above plain NEO + BARC of the same length to say that lending raised it. Within 3.6: "primitives at no cost", in those words.
About the codes L1 succeeds with 1, 2, 3 and 5. For the user's wish it needs 7 as well.


## 12. What would show failure
- L1 = L2 in criterion 2 and in 4: lending does nothing in the real model.
- 1 met, 2 not: the operation has a name and no use, as in the small world without lending.
- L3 as good as L1: expected from the small world. The claim is then "discrete at no loss", not "better because discrete".
- L4 as good as L1: order is not needed for one operation. The next test would be two lent operations in both orders.
- Lenders' questions learned, borrowers' under 5% exact in training at epoch 100: the executor cannot join codes of two sequences. Then the second run on the finished grid remains, and the rival of 5.3 point 8 is the simpler way to get it.
- Score under 46.9.


## 13. Attack on my own design
1. IT IS A WEAK SUPERVISION. The generator knows that three sequences share an operation, shows it alone, and says which place is lent. It never says which operation, how many there are, or which code. Still, this is more than "data with many compositions", and a paper has to say so.
2. THE PRIMITIVES ARE THE ONES I PUT IN. The operations come from a library written by hand. The model finds codes for them; it does not discover what ARC is made of. For ARC's private rules the codes stay names (section 6), and the evaluation score is still made by names. Someone who wants "ARC tasks as compositions of learned
   primitives" will not find it in stage 1. I know of no pressure that gives it for rules whose parts occur once; the literature notes say the same (parts have to recur with at least two partners).
3. A SECOND RUN ON THE FINISHED GRID NEEDS NO LENDING. Without lending, the plain program followed by the operation's own whole program on the finished grid is right in 89 to 91%, better than the lent code inside the program (64 to 84%). What lending adds is a step INSIDE a program (1.5 -> 64 to 71%), cleaner codes, and the reading:
   without it the loop gets nowhere (16 to 22% against 60 to 68%). If the real executor refuses the step inside, only the reading is left as a reason for lending, and point 8 of 5.3 gives most of that more simply.
4. THE HARDEST SEQUENCES ARE THE WHOLE BORROWERS. rules25 had three times as many of them and did not learn its turned training sequences (8.3% exact, fewer than 30 questions). The lent code is meant to make them easier by taking the operation off the program's hands. That is an argument, not a measurement.
5. ONE PLACE FOR ALL OPERATIONS. First suits turns, last suits colours. A second place would mean telling the model which operation goes where. I leave colours to the second run.
6. LATE GAIN. In both small worlds lending starts to work only after plain tasks are learned: nothing at a third (whole grid) or half (token by token) of the run, half of the final value at two thirds to three quarters. NEO on ARC ends its base run at 88% of its training sequences. It may simply be too short; then stage 2's 9 h, not stage 1, would show it. This is the risk I fear most.
7. FEW EXAMPLES. About 11,000 lenders a turn, but only 1,700 for each of the 45 exchanges; the small world had 12,000 to 25,000 for each operation. The colour permutations help, since every exchange is the same rule in other colours; how much is not known.
8. FIVE CODES INSTEAD OF SIX for the rule. Code 1 alone carries 8.3 of 12.7 bits today and steps 3 to 5 can be replaced at little loss [read], so I expect no harm; not measured.
9. HOW I GOT HERE. About twenty-five small runs; form, place and the lender's program were chosen after seeing them. The main rows have two seeds, the token-by-token control and most variants one. 100 tasks, 12 operations, 9 cells.


## 14. Files (all in this folder)
world.py (first form), world3.py (with the pulling loss), world4.py (the form proposed, whole grid), world5.py and world7.py (token by token; way = causal_lent_atfirst is the proposal), world6.py, world6m.py (lender answers from code 1), world8.py, world8m.py (the rival without lending), look4.py to look8.py (checks after training),
w*.log and look*.txt (all outputs), lent_steps.py + check_lent.py, neo_program_lent.py + check_program.py, net.py with swap_real.py, comp_real.py, where_real.py (the real model on CPU) and their outputs.
