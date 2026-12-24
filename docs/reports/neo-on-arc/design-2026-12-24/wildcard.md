# Joined programs: the program of one reading followed by the program of another

Label: wildcard. 2026-12-23, CPU only. Nothing outside this folder was written, no foreign process was touched, no GPU was used.
In the text, "measured" means measured by me or in CONTEXT.md, "read" means taken from another note, "guess" means neither.

## 1. The idea in short
Today a demonstration shows the whole rule at once, so the programmer may write any name for "this task with this turn", and it does.
Here, in the quarter of the training sequences that gets an added operation, rule and operation are shown APART. One block of demonstrations shows the task alone. Another block shows an
operation alone, on grids of other tasks (or together with another task). The question asks for both. The executor gets one program:
the first codes of the first block's program, then the codes of the second block's program. The whole model is trained by the usual loss on the answer.
A code that means "a quarter turn, but only with task X" cannot answer such a question. A code that means "quarter turn" can.
So "program of A" followed by "program of B" has to be the program of "A, then B". That is the missing pressure, and it needs no new loss and no label of an operation.
Evaluation is unchanged. The change is written, applies as a patch to the present source, and passed a check on the CPU against a trained checkpoint.

What it is not: a shown rise of the ARC score. The toy speaks for codes that can be put together. For the score it speaks for added operations as such, not for showing them apart, and free vectors gain at least as much as codes (section 6).

## 2. What I found first (this changed the design)
1. Votes cannot be repaired with the program. Idea: a right candidate, put in as a demonstration, must give the program of the real demonstrations. Refuted. 141 questions of NEO base s42,
   6.4 candidates each: votes 84.4% right, program reproducing the demonstrations 50.4%, both together 79 to 82%. The right candidate beats the most voted wrong one in 45% (chance).
   Reason: the program is close to a name, and a wrong answer of the same task gets the same name.
2. Choosing or mixing programs does not help either. 30 questions, 16 candidate programs each: own programs of the view 56.7%, best by fit to the demonstrations 60.0%, best three 56.7%, 8 views' programs together 46.7%.
   One question is the whole difference. I drop every idea about selection at evaluation.
3. The run with 25% added operations (rules25, NEO) cannot carry out "task, then turn" even on its own TRAINING tasks: 40 tasks, untouched 82.5% exactly right, turned 5.0% for turns it met and 0% for turns kept back.
   The six free vectors: 82.5%, 0%, 0%. So first of all the executor never learned to do one thing after another. A test of the codes alone cannot come out well there.
4. Good news that I had not expected: codes DO name operations where the operation is the whole rule. Ten base tasks are exactly one turn or one exchange. In rules25 the code that a turn gets most often when it is shown
   alone on other tasks' grids (never trained) stands in the programs of the ARC tasks that are this turn: the half turn is code 411 in both half-turn tasks (3c9b0459, 6150a2bd), left-right is code 10 in 67a3c6ac, up-down is code 179
   in 68b16354. Over the ten tasks 44% own code against 2% for other operations' codes. In the base run without added operations 15% against 5%. (Ten tasks, one run each. Weak, but it says the names are names of RULES.)
   What is missing is not a word for the operation. What is missing is a sentence: the executor never had to run a word together with a program it did not know it with.

## 3. Mechanism
P pairs, 6 loop iterations, width 384. The programmer is untouched: every pair alone, end state, 6 vectors, nearest of 512 codes. It gives a table `read` of [P, 7, 384]: row 0 the blank, row t the code of iteration t.
New: one integer table `place` of [P, 7], made by the loader. The executor reads `read.gather(1, place)`: at iteration t pair p shows row place[p, t] of ITS OWN program. An ordinary pair has 0 1 2 3 4 5 6, which is today's model.

OUTPUT_RULES=0.25 already changes a quarter of the sequences: a turn or an exchange of two colours is drawn for them. JOINED=1 shows all of these apart, JOINED=0 is the run that exists (rules25), values between are possible.
So the comparison is clean: the same number of changed sequences, the same operations, only "together" against "apart". a (how many codes the task gets) is drawn from 3, 4, 4, 5; b = 6 - a. When nothing fits (one in ten) the sequence stays as it was.

| kind | share | first block | second block | question | program |
|---|---|---|---|---|---|
| after | 3/8 | the task's own pairs, x to y | the operation | x to op(y) | task 1..a, then the operation |
| before | 3/8 | the task's own pairs, x to y | the operation | op^-1(x) to y | the operation, then task 1..a |
| alone | 1/8 | | the operation | y to op(y) | the operation 1..b, then the blank |
| two | 1/8 | operation f | operation g | y to g(f(y)) | f 1..3, then g 1..3 |

In "after" and "before" the second block shows the operation in half of the cases alone, on 2 or 3 grids of any training tasks, and in the other half together with ANOTHER task.
Then the operation's codes are those at its end of that program: codes a+1..6 (after) or 1..b (before). This half asks the programmer to take a composed rule apart.
"before" builds the question's input so that the operation turns it into the true input. The answer is a true ARC output.

```
loader (joined_programs.py), for a changed sequence:
  kind, a = draw(); op = the drawn turn or exchange, never one kept back from this task
  second = pairs that show op, each of which tells it by itself
  demos  = task's pairs + second ; place = one row for every pair
  after:   task's pairs [0, 1..a, 0..0]     second [0, 0..0, 1..b]   (another task: [0, 0..0, a+1..6])
  before:  task's pairs [0, 0..0, 1..a]     second [0, 1..b, 0..0]
model (tinytransformer.py, _programmer_codes):
  read = write(pairs)                       # as today
  if place is given: read = read.gather(1, place)
  executor as today; loss as today, but the loss after every iteration is not asked of joined sequences
```

Trained by which loss: the answer's cross-entropy trains the executor, the blank, and through the straight-through step the programmer. The codebook loss and the restarts are as they are.
The loss after every iteration (weight 0.3) leaves joined sequences out, because after iteration 1 nobody can know what comes last. Asking for it would reward putting everything into code 1.
A turn kept back from a task is never joined with it in either order, so the present test of "known task, known turn, never met together" keeps its meaning.

What the model is told that it was not told before (weak supervision, to be named in a paper): which pairs belong to which part, and at which step one part ends. It is not told which operation it is, how many there are, or that two sequences share one.

## 4. One task step by step
Task 25ff71a9: everything moves down by one row. Drawn by the real code (grids as rows):
```
task      111/000/000 -> 000/111/000      place 0 1 2 3 4 5 0
task      000/111/000 -> 000/000/111      place 0 1 2 3 4 5 0
other     653/575/882 -> 552/878/683      place 0 0 0 0 0 0 6      (another task, its output then flipped up-down)
other     351/458/249 -> 249/485/381      place 0 0 0 0 0 0 6
question  000/010/000 -> 010/000/000                               (down by one gives 000/000/010, flipped up-down 010/000/000)
```
1. The programmer reads each pair alone. The first two write a program for "down by one". It does not matter that nobody split it.
2. The two others write a program for their own task and the flip. Only their code 6 will be read.
3. The executor runs codes 1 to 5 of the first two pairs, then code 6 of the others.
4. The answer is wrong unless code 6 says "flip up-down" and nothing about the other task, and codes 1 to 5 say "down by one" without expecting to be last.
5. In other sequences the same flip comes alone (drawn: 000/500/055 -> 055/500/000), before a task, or after an exchange of colours (drawn: exchange 0 and 1, then the flip). Each time its code has to work next to a stranger.
At evaluation nothing of this happens: each pair of an evaluation task gives its whole program, as now.

## 5. Why codes become primitives, and shared
- A name for (task, operation) is useless in these sequences: the operation's code is written by pairs that do not know which task it will follow. The number of partners is the number of tasks (1,307), and two partners already make a difference in the literature I read.
- The code must work at step 1 (before), in the middle and at step 6 (after). So it cannot be "the last step of a six-step name".
- In a quarter of the draws b = 1: the operation gets exactly ONE code and ONE loop iteration. That is the strict form of "one code = one primitive".
- The task's own program must work when cut after 3 to 5 codes and when it starts 1 to 3 iterations later. Codes 5 and 6 can no longer be copies that the executor counts on.
- Why this is different from idea A as it ran: there every pair saw rule and operation together, and a name of the pair was a perfect program. In the result 84% of all codes changed with the turn. Here that program fails.

## 6. Probe
A toy on the CPU (tiny3.py, tiny5.py): 48 base tasks on six cells, 20 of which contain one of ten operations without being told so; 40 more tasks like the evaluation tasks, with four pairs each and no more; 4 codes from a
book of 64 through the real Program class; three operations kept back from every task. All mixes have the same number of sequences. One seed unless said otherwise. Exact answers in %.

10,000 updates, a quarter of the sequences changed in every column but the first (two numbers: two seeds):

| | names only, no operations | together (idea A, JOINED=0) | half apart | **all apart, this design** | free vectors, half apart |
|---|---|---|---|---|---|
| base tasks | 89.8 | 73.5, 73.2 | 77.2 | 72.6, 74.4 | 89.1 |
| operation alone | 1.8 | 93.7, 92.8 | 95.7 | 96.5, 95.0 | 98.4 |
| task's first 3 codes, then the operation's own program; never paired | 8.0 | 6.8, 5.9 | 35.9 | 43.0, 45.6 | 66.5 |
| ONE code of the operation, then the task's program; never paired | 7.0 | 3.5, 2.1 | 22.4 | 33.8, 34.0 | 49.5 |
| two operations, each read alone, never joined | 0.4 | 8.5, 6.3 | 64.9 | 71.3, 72.5 | 81.3 |
| task's first 3 codes, then what ANOTHER task with the operation holds there | 8.1 | 7.3, 7.4 | 13.2 | 17.1, 17.6 | 24.7 |
| rule and operation shown together, kept back | 4.0 | 11.0, 10.4 | 10.4 | 5.1, 6.4 | 15.4 |
| an operation shown alone: share of its commonest first code | 27 | 76, 80 | 90 | 90, 91 | - |
|   the ten operations have so many different ones | 8 | 10, 9 | 10 | 10, 10 | - |
| in a composition one code tells the operation, best step, kept back (chance about 10) | 18 | 29, 27 | 28 | 31, 31 | - |
| the operation's code in base tasks that contain it / another operation's code | 41/34 | 21/11, 11/10 | 16/4 | 41/20, 42/33 | - |
| few-pair tasks on new inputs: made of two operations / arbitrary | 1.9/3.9 | 20/6.4, 18.6/3 | 11.9/2 | 12.1/1.6, 10.7/2.2 | 38.2/16.7 |

What speaks for the design
- A task's program and an operation's program, never seen side by side, give the right answer in 43 and 46% of the cases, against 7 and 6% when rule and operation were shown together. The task alone is at 73%, so this is about 60% of what is possible.
  One single code of the operation before the task: 34 and 34% against 4 and 2%. The base tasks do not suffer more than under idea A (73 and 74 against 74 and 73).
- An operation shown alone has one code: 90% of its demonstrations, and ten operations have ten different ones. (Idea A already has 76 and 80% here.)
- In an earlier version (tiny3.py, 12,000 updates, no few-pair tasks) the same picture: 57.5 and 74.2% for two ways of showing apart, 6.1% for together.

What speaks against it
- Reading a composition is NOT solved. When rule and operation are shown together, the best single step tells the operation in 31%, against 27 to 29% under idea A. In the earlier version one mix reached 45% against 37%.
  So the executor learns to put programs together, and the programmer still writes a composed rule largely as one name.
- Few-pair tasks, the nearest thing here to the ARC score: added operations help a lot (1.9 to 20.0 and 18.6 for tasks made of two operations), but shown apart they help LESS (12.1 and 10.7). Half and half did not repair it (11.9). 20 tasks, two seeds.
  The toy overstates the gain in any case: on ARC the added operations gave NEO nothing (48.50 against a mean of 50.5).
- Free vectors do everything better than codes, composing included. The codebook costs here what it costs on ARC.
- Showing operations takes 12 to 17 points from the base tasks of the code models in this short training, in all forms.

On the real model:
- Baseline of the direct test on rules25 (joined_use.py, 40 training tasks, a turn kept back from each): codes 1..a of the task followed by the turn's own program 0 of 40 for a = 3, 4, 5, with the turn behind another task 0 of 40, for NEO and for the free vectors. With ONE fixed code for the turn, behind the task 0 of 40 and before it 0 of 40 (NEO).
  The turn alone, asked alone, never trained: whole program 17 of 80, cut to three codes 6 of 80 (NEO); 24 and 10 of 80 (vectors). So the operation itself is half known and putting it together is not known at all.
- Shown alone, a turn's commonest first code covers 28% of its demonstrations and the ten operations have 8 different ones.
- The change itself (check_joined.py): one real epoch drawn with the real loader, 1,212 of 5,445 sequences joined at JOINED=1, tokens +3.3%, largest microbatch 69,254 tokens against 71,329. The packed forward of a trained checkpoint equals the same programs put together by hand
  to 1.3e-5 in the logits; ordinary sequences are untouched; gradients reach the codebook and the blank. 21,708 drawn sequences: the asked answer is always what the parts give one after the other, no kept-back turn is ever joined with its task. 0.5 ms a sequence.
  With codes chosen one at a time (`each`) the same code runs, ordinary sequences are bit for bit the same.
- With JOINED=0 the changed copy draws the same epoch as the present code: 5,445 sequences, 0 different in tokens, places or orientation (same.log).
- NOT checked: the GPU attention kernel, torch.compile, any training of the real model.

## 7. Code
`patch/joined.patch` (156 lines added, 13 removed) applies to /data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_next (`patch -p0` in the copy; dry run and byte comparison done). The changed files are also in `src_joined/`.

| file | function | change |
|---|---|---|
| joined_programs.py | new, 122 lines: `apart`, `alone`, `tells`, `rows`, `grids`, `undone` | draws the four kinds, returns demonstrations, question and places |
| common.py | switch JOINED beside OUTPUT_RULES (line 126); `build_training_sequence` (1363) becomes `build_training_parts` + a wrapper with the old result; `collate_examples` (2129) | 34 lines; adds `code_place` [pairs, 7] and `asked_early` [sequences] to `code_once_plan`, only when JOINED > 0 |
| tinytransformer.py | `_programmer_codes` (1984): two lines, the gather; `_loop_exit_loss` (1631) and `_forward_varlen` (2681): the mask | 11 lines |
| build.py, train.py | `build_model_and_data`, the checkpoint | 9 lines: switch it on, print it, store it, refuse to resume with another value |

The four compute paths: only the split training path (`_forward_varlen` with the packed plan) can receive `code_place`. The padded path, the full reference path and decoding (`_forward_padded`, `forward_generate`) never get it, because joined sequences exist in training only.
With JOINED=0 no key is added and the graph is the old one. Votes, views and filters are untouched. No change of the run script is needed: `MDLARC_NEO_JOINED` in the environment is passed on and written to `<name>.environment.json`.
Checks to run first on the GPU: `mdlarc_neo_program_check.py` and `mdlarc_neo_program_train_check.py` with OUTPUT_RULES=0.25 JOINED=1 (kernel, torch.compile, resume).
Measuring: `mdl_operation_use.py` as it is, plus `joined_use.py` and `sharing_real.py` from this folder (written, run on rules25).

## 8. Cost
Training: 330 epochs at 35 to 45 s when the GPU is free. The rules25 run took about 4 h on the shared machine. Tokens +3.3%. So 3.5 to 4.3 h and the same 51 GiB while training, 53.5 GiB while decoding. About 1.1 GB on disk a run.
Engineering: the change is written. What is left is the GPU check and copying the source.
Measuring codes: joined_use.py took 307 s on 4 CPU threads for 40 tasks.

## 9. Runs
All in the base setting, 330 epochs, seed 42, OUTPUT_RULES=0.25 MDLARC_NEO_JOINED=1, SOURCE=mdlARC_neo_joined (a new copy; the old one stays).

| # | run | compared with (exists or is running) | question |
|---|---|---|---|
| 1 | NEO, 512 codes, `end` | rules25 NEO 48.50; base 51.62 / 49.38 | do codes become operations |
| 2 | six free vectors (PROGRAM=vectors) | rules25 vectors 57.75; base 56.6 | is it the codebook or the training |
| 3 | codebook without order (PROGRAM_READ=all) | all6, running | does a program need an order |
| 4 | NEO, `each` | each 53.38; each-rules25, running | the best present form of NEO |
| 5 | seed 43 of the better one of 1 and 4 | | noise |
| 6 | only if 1 or 4 passes the code criteria: 9 h, the library of 26 kinds (data/varied_rules.py) in place of turn and exchange, BARC beside it, JOINED=0.5 so that few-pair tasks also meet whole compositions; the same for the vectors | the same data with JOINED=0 | the score |

In run 3 "all" means that iterations 1..a read the sum of the first block's codes and the rest the sum of the second block's: order between the parts, none inside a part.
If only two GPUs are free: 1 and 2 first. Look at run 1 at epoch 150 with joined_use.py. If the turn asked ALONE, three codes, is right in fewer than 30% of 80 questions (now 7.5%), stop: then the executor does not learn the operation itself and joining cannot work.

## 10. Criteria, fixed before the runs
Turns kept back from the task, 40 training tasks unless said otherwise. "Now" is rules25, measured.

| | what | now | pass | fail |
|---|---|---|---|---|
| A one name | commonest first code of an operation shown alone, share of 24 demonstrations; different codes for the ten operations | 28%; 8 | at least 70%; 10 | under 45% |
| B one code does it | codes 1..5 of the task + ONE fixed code of the book for the turn (the same for all tasks), and the same before the task: exactly right | 0 of 40 | at least 30%, and at least 5 times another turn's code | under 10% |
| C taken from a composition | codes 1..a of the task + the codes that ANOTHER task with the turn holds there | 0 of 40 | at least 20% | under 8% |
| D read in a composition | mdl_operation_use.py, one code tells the turn, on evaluation questions | 36.7% (k-means 37.2) | at least 50% and 10 points over k-means | under 40% |
| E shared with ARC's own tasks | the ten base tasks that are one operation: its code stands in their programs, against other operations' codes | 44% / 2% | at least 70% / at most 10% | under 44% |
| F score | Top-2 of 400 | 48.50; base mean 50.5 | codes only count if F is at least 48.5; "higher score" is claimed from 53.5 on, mean of two seeds | under 46.9 |
| G the book is worth it | A to E against k-means (512) on the vectors of run 2 | | NEO ahead on B and C | not ahead: composition is a gift of the training, not of codes |

B is the test the user asked for: a known operation, one code, the same in tasks never paired with it, and it does the operation there.

## 11. What would show that it is wrong
- A passes and B fails: the operation has a name, but the executor still cannot run a task's program and then a stranger's code.
- B passes and C, D fail: the executor composes, but the programmer still writes names for composed rules. Then ARC rules stay names too, and the joined part is only a trick of the training.
- Run 2 does B and C as well as run 1 (by k-means): the codes are not what makes it work.
- F under 46.9: the visits taken from ARC cost more than they give.

## 12. Attack on my own design
1. The easy case. Turns and exchanges on finished grids are whole-grid operations. ARC's own rules (find the largest object, fill what is enclosed) are not cut by this; 41 of 1,307 base tasks are one of the 266 operations and 170 of 391 ARC programs contain one.
   For the rest the claim is only: the task's program becomes something that others can follow. That is less than "every code is a primitive".
2. The split is given. The model does not find where one part ends. The other half of the second blocks (operation with another task) and test D are there for this, and in the toy it is hardly learned. I expect D to fail in run 1.
   If A and B pass and D fails, the next step is more second blocks with another task, not a longer run.
3. The executor may fail. rules25 did not learn "task, then turn" in a whole run. An autoregressive model writes the turned answer cell by cell, so it must know the turn before it knows the first cell, but the turn's code comes in the last iterations.
   That is why "before" is in the mix: there the operation comes first and the output is the ordinary one. I expect it to be learned earlier. This is an argument, not a measurement. The toy has no cell-by-cell output and cannot tell.
   If "before" works and "after" does not, the order in the program should become "last operation first".
4. The score. Nothing here shows a higher score from joining, and the toy's few-pair tasks point the other way. rules25 already lost 2 points against base (one seed), while the vectors lost none. The rise I would bet on comes from data (BARC, +8 in the base setting without NEO parts, read) and from `each` (+2.9, one seed); joining is there so that
   those can be used without the codes turning into names again.
5. Free vectors compose better than codes in the toy, in every row of the table. So joining is not an argument for a codebook. NEO's own claim then rests on A, B and E: a code can be listed, counted, fixed by its number and handed to any task. If the user wants the codebook to win on score as well, this design does not deliver that.
6. With JOINED=1 no training sequence shows a composed rule and asks for it whole, except the tasks that are composed by themselves. In the toy that may cost generalisation to few-pair tasks (20.0 and 18.6 with everything together, 12.1 and 10.7 apart).
   JOINED=0.5 did not repair it (11.9).
7. The toys are small, one or two seeds, and stopped before they were done.

## 13. Files (all in this folder)
patch/joined.patch, src_joined/ (the change); check_joined.py, check_apart.py, check_each.py and their .log (checks); joined_use.py, use_rules25_codes.log, use_rules25_vectors.log (direct test, baselines); sharing_real.py, share_rules25.log, share_base_s42.log;
tiny3.py, tiny5.py, table.py, t3_*.log, t5_*.log (toys); roundtrip.py, rt_*.json, rt_read.py and select_programs.py, sel_codes.log (the two refuted ideas about evaluation); ex.py (the example above); old/ (earlier versions).
