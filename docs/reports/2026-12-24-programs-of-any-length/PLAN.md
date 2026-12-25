# Plan: a program is a list of operations, as long as it needs to be

24 December 2026, 21:08 KST. Replaces DESIGN.md. It answers all 17 faults of attack_score.md and attack_meaning.md (section 9).
Marks: **[M]** measured by me today, **[C]** counted or calculated by me, **[R]** read in a file, **[G]** guess.
All my files are in `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/chain/plan`, called `P` below. The plan's run has not been started.

## In short

- **Structure.** A program is a list of operations of any length. After each operation the model writes a full grid, and the next operation starts from that grid. Nobody has to fill six places with six operations any more.
- **First run.** Today's all-six run, plus 12 short extra questions in every training batch. Each extra question shows ONE operation on grids of other tasks and asks for it on one more grid. Nothing is taken away. About 4 hours on one GPU.
- **Question it answers.** Does an operation that is practised alone become one fixed program that works in tasks that never met it, also for operations beyond turning and swapping colours? Today 12.3% on both seeds. Pass mark 75%.
- **What it cannot do.** It cannot raise the ARC score through lists. The hand count finds only about 10 of 400 training tasks that these operations write in two or more steps.
- **State.** The code is written and its tests pass. At 21:08 somebody had already installed it as `mdlARC_neo_bank` (not me) and was repeating the training test there; the installed copy equals the tested one [M]. The run itself had not been started. All four GPUs we may use hold trainings. The first to become free is GPU 1, when the control ends, at about 00:45 on 25 December [C].
- **One gate is still open.** Before we spend 4 hours, the control must show that the all-six form carries operations to new tasks (gate A in section 2). At epoch 150 it was at 81.0%, between my two marks (85 to start, 75 to stop). So I count it as not passed yet, and it is decided on the finished control.

## 1. The structure in plain words

1. **Operation.** One thing done to a whole grid, such as "cut out the figure" or "mirror left to right". The model knows it as a **program**: six code numbers that belong together and are read together. How many of the six really matter is the model's business.
2. **List.** A task's rule is one operation, or two, or five. The length is free.
3. **Grid in between.** After every operation the model writes a grid. The next operation sees that grid and its own program, nothing else.
4. **One network.** The same network carries out every operation. A longer list means running it more often, not building more.
5. **Thinking time.** The network goes round six times while it works on ONE operation. Those rounds are how long it thinks, not how many operations there are.
6. **Length one is today's all-six model** (55.7 points, two seeds [R]). So the new structure takes nothing away from tasks that stay in one piece.

### One worked example

Two real ARC training tasks. A dot is black.

**Task 7468f01a.** Input: a big black grid with one coloured figure. Output: the figure alone, mirrored left to right.

    input (part)          after operation 1       after operation 2 = output
    ..666366..            666366                  663666
    ..633366..            633366                  663336
    ..666636..            666636                  636666
    ..666636..            666636                  636666

**Task 28bf18c6.** Input: a black grid with a small figure. Output: the figure alone, twice side by side.

    input (part)          after operation 1       after operation 2 = output
    ...2....              .2.                     .2..2.
    ..222...              222                     222222
    ..22....              22.                     22.22.

As lists, with invented program numbers:

    7468f01a = [program 17, program 4]
    28bf18c6 = [program 17, program 31]

Program 17 is the same six code numbers in both tasks. That is what "shared between tasks" means here. Nobody tells the model that 17 is "cut out the figure"; we see it only by running it.

- **Changing one operation.** Put program 31 in place of 4 in the first list and the figure comes out twice instead of mirrored. Step 1 cannot be disturbed, because step 2 sees only the grid.
- **One new step.** If a task is "cut out the figure, then something never seen", program 17 still does its part. Only the second step has to be read new.
- **How the list is found.** The model runs programs it already has on the example inputs. Program 17 turns the big grid into the small figure. Then it reads the pair (small figure, output) as if that were a whole task, and gets the second program. A list counts only if it gives unseen examples exactly right.

## 2. The first run

**Name:** `neo_on_arc_base_spliced_off_bank_all6_s42`. Base setting, 330 epochs, seed 42.

**What is new.** Every training batch gets 12 more sequences. Each shows one operation in one to three pairs on grids of other tasks and asks for it on one more grid. There is no name, no mark that it is practice, and no hint that two questions share an operation.

- **Which operations.** 22 kinds, 379 operations [C]. A kind is, for example, "cut out the figure", "enlarge twice", "paint the figure's holes in some colour", "move one step". At least two of the 400 training tasks can use each kind, counted on lists that are also right on new grids.
- **Turns and colour exchanges** are practised as in the control. They stay out of the extra questions.
- **How much practice.** The kind is drawn first. That gives about 30,700 questions a kind over the run [C]. The design gave a middle kind 86 [R]. For comparison: a turn was right in 71% after about 13,600 sequences, 82% after 18,000 and 96% after 30,000 [M for the rates, C for the amounts; step-by-step model].
- **Never told, on purpose.** Five further kinds that ARC tasks share are never practised. They were drawn with a fixed seed before any run: join a grid with its mirror image, cut out the largest thing, paint the inside of things, join four mirror images, lay panels on top of each other.
- **Left out for some tasks.** One task in four never meets a given kind, so the kind can be tested where it was never seen.

**What the extra questions cost** [M on the real loader, C for time]

| | control | this run |
|---|---|---|
| batches and updates an epoch | 171 | 171 |
| the control's 5,445 sequences | all | all, token for token the same |
| extra sequences an epoch | 0 | 2,045 |
| tokens an epoch, millions | 7.51 | 8.57 (+14%) |
| share of the ordinary batch in the loss | 100% | 82% |
| time | about 38.5 s an epoch alone on a GPU | about 44 s, so 4.0 to 4.2 h plus 16 min evaluation |
| largest batch, tokens | 62,778 | 69,304 (memory about 54 GiB [C]; the launcher asks for 57) |

The 82% is the one real risk for the score: the loss is a mean over answer tokens, so extra questions make the ordinary ones weigh less.

**Control:** `neo_on_arc_base_spliced_off_all6_s42`, already training on GPU 1. It is the same run with 0 extra questions. That is the only difference. For the score there are also `neo_on_arc_base_all6_s42` (56.50) and `_s43` (54.88).

### Exact changes to the source

New tree `mdlARC_neo_bank` = the frozen `mdlARC_neo_spliced` + `P/mdlarc_neo_bank.patch`. The patch applies cleanly [M].

| file | function | change | lines |
|---|---|---|---|
| `src/common.py` | top of the file | switch `MDLARC_NEO_BANK` (0 unless set) and its check | 4 |
| `src/common.py` | dataset class | `bank = 0`, set for training only | 1 |
| `src/common.py` | `collate_examples` | adds the questions to the batch | 12 |
| `src/build.py` | `build_model_and_data` | loads the bank once, says so in the log, refuses to resume with another setting | 10 |
| `src/train.py` | `maybe_save_model` | the checkpoint records the bank | 3 |
| `src/bank_practice.py` | new | the 22 and the 5 kinds, `never`, `Practice.draw`, `sequence` | 91 |
| `src/bank.py`, `ops.py`, `kinds.py`, `bank_index.npz`, `fast.so` | copies from `chain/vocabulary` | the operations themselves | 935, unchanged |
| network, loss, learning rate, evaluation | | none | 0 |

The change that matters, in `collate_examples`:

    if getattr(dataset, "bank", 0):                      # each in the colours and orientation of one sequence of the batch
        from bank_practice import sequence
        for example, view in zip(batch[: dataset.bank], views):
            tokens, sep_index = sequence(dataset, example, *view)
            positions = compute_positions_3d(tokens.unsqueeze(0), torch.ones_like(tokens, dtype=torch.bool).unsqueeze(0)).squeeze(0)
            selected.append((example, tokens, positions, int(tokens.size(0)), sep_index, int(view[0] or 0)))
            places.append(None)
            asked_early.append(True)
        batch = [item[0] for item in selected]

Launcher `scripts/arc/external/mdlarc_neo_program_run.sh`: `P/launcher.patch`, 5 lines. It adds `BANK` to the two lists of switches and refuses a run whose name says "bank" without the switch, or the other way round.

### Start commands

    E=/data/minjun_dev/toy-NEO/arc/external
    P=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/chain/plan
    $P/install.sh $E/mdlARC_neo_bank                      # copies the frozen tree, applies the patch, compares with the tested source
    cd /home/minjun_dev/toy-NEO
    patch scripts/arc/external/mdlarc_neo_program_run.sh < $P/launcher.patch
    cp $P/mdlarc_neo_bank.patch scripts/arc/external/

    SOURCE=mdlARC_neo_bank BANK=12 SPLICED=0.33 SPLICED_PLACE=off PROGRAM_READ=all \
      scripts/arc/external/mdlarc_neo_program_run.sh neo_on_arc_base_spliced_off_bank_all6_s42 1 base codes

GPU 1 because the control ends there first. The launcher refuses a GPU that still holds one of our trainings or has less than 57 GiB free. /data had 72 GB free at 20:55 [M].

**Commit and push.** The user asked for pushes in between. I had nothing to push: the rules let me write only in the scratch folder, which is in no repository. Good moments for whoever installs this: after the install (both patches and the tools), after the start, after each measured result. The folder `P` must be copied into the repository then, because the scratch folder can be cleared.

### Tests before the start

| test | state |
|---|---|
| Patch applies to the frozen tree; the installed copy equals the tested one | passed [M] |
| Loader, two epochs, 12 questions: the control's sequences unchanged token for token, same 171 batches, no question a turn or an exchange would also answer, no question to a task that is to be left out | passed [M] |
| The project's own training test on a tiny model: loss, gradients, codebook, checkpoint, resume | passed with 2 questions a batch [M]; repeat with 12 on the installed tree |
| Launcher: right name accepted, three wrong ones refused | passed on a copy that starts nothing [M] |
| Gate A, below | **open**; 81.0% at epoch 150, decided on the finished control |
| First two epochs of the real run: log says "Bank: 12 questions", loss finite, under 57 GiB, under 60 s an epoch | after the start |

The two to repeat:

    cd /home/minjun_dev/toy-NEO && $E/venv_mdl211/bin/python -B $P/test_loader.py 12 $E/mdlARC_neo_bank
    mkdir -p $P/try && CUDA_VISIBLE_DEVICES=<free GPU> OMP_NUM_THREADS=4 MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes \
      MDLARC_NEO_PROGRAM_READ=all MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_PLACE=off MDLARC_NEO_BANK=12 MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8 \
      $E/venv_mdl211/bin/python -I scripts/arc/external/mdlarc_neo_program_train_check.py $E/mdlARC_neo_bank base $P/try

**Stop the run early** if the loss is not finite, if fewer than 100 codes are used evenly at epoch 10, or if exchanges are under 50% at epoch 100 with `early_gate.py` (the control had 67% [R]). For a checkpoint in the middle of training put `CKPT=tiny.epoch100.pt` before `./run.sh`.

### Gate A: does the all-six form carry an operation at all?

The chain results came from the step-by-step form. The new run uses the all-six form, so this had to be checked. Control at epoch 150, tasks that never met the operation [M]:

| how the operation's program is made | exchanges | turns 2, 4, 5 | another operation's program |
|---|---|---|---|
| the gate's tool: commonest code at each place, taken place by place | **81.0** | 70.5 | 0.5 / 0.3 |
| one whole program, chosen by running it on the other half of the tasks | 95.0 [91, 98] | 70.3 [64, 75] | 0.0 / 0.0 |
| step-by-step form at epoch 150, the gate's tool | 96.8 | 70.8 | |

- By the marks I had fixed before looking, the gate is **not passed**: 81.0 is under 85.
- The second row explains why it is low. In this form one operation is written in several spellings, and mixing them place by place breaks them. I changed to whole programs AFTER seeing 81.0, so the 95.0 is a reason to go on, not a pass.
- **Rule now, for the finished control:** start if exchanges reach 90% and turns 2, 4, 5 reach 80%, with whole programs. Under that, do not start; the step-by-step form would then have to be used. This costs no time, because no GPU is free earlier.

    cd $P && ./run.sh neo_on_arc_base_spliced_off_all6_s42 measure_operations.py 40      # 2 minutes, 2 GiB, GPU 0

## 3. How a list is written, after the run

No reader is trained first. Programs are tried by running them, and no step uses the name of an operation.

**Step 1, a library.** Many unnamed practice pairs are read. A program enters the library if it does the job on the most pairs that no other program in the library does yet. This already works today, also in the all-six form [M, about 2 minutes each]:

| | step by step, seed 42 | step by step, seed 43 | all six, epoch 150 |
|---|---|---|---|
| different programs written for 700 unnamed pairs | 248 | 230 | 384 |
| programs left in the library | 50 | 51 | 69 |
| pairs they explain | 93% | 93% | 83% |
| exchanges done by a library program on new grids | 43 of 43 | 42 of 43 | 43 of 43 |
| ... by exactly one | 43 | 42 | 28 (the other 15 by two) |
| turns 2, 4, 5, by exactly one | 3 of 3 | 3 of 3 | 3 of 3 |
| the four turns below | 0 of 4 | 0 of 4 | 0 of 4 |

"The four turns" are both quarter turns and both diagonal flips. The model still writes nearly the same codes for all four.

**Step 2, the list.** For a training task:
1. Run the library programs on the example inputs and write the grids.
2. Read what is left, (written grid, output), with the ordinary reader. Also peel from the end: if a library program can be undone, undo it on the outputs and read what is left at the front.
3. Go on up to three operations. This limit is for the search; the executor has none.

**Step 3, which list is believed.** Each training task has 16 grids no run was trained on: 8 judge, 8 measure. A list is accepted when
- at least 4 of the 8 judging grids are **exactly** right,
- every operation is needed: leaving it out loses at least 2 of the 8,
- a list with a private step also beats the task's plain one-piece program by at least 2 of 8.

If several pass: fewer private programs first, then the shorter list, then likelihood. There is no price in bits any more. On stored answers of today's model this rule accepts 2.7 of 389 tasks, 0.8 of them right on half of the measuring grids; the old price accepted 45 to 104, almost all wrong [C, R].

**Shared** means: the program stands in accepted lists of two ARC tasks with different rules. Practice does not count.

Cost: about 30 s a task, 3 hours for 400 tasks on part of a GPU [C, not tested]. Start with the 27 tasks of the hand count and 100 random others, about one hour.

| tool | state |
|---|---|
| `measure_operations.py`, questions 1 to 5 | works, run on two seeds and on the control at epoch 150 |
| `library.py`, `library_bank.py` (with the 22 kinds) | work |
| `ordinary_use.py`, ordinary tasks that one library program explains | works, run on two seeds |
| the list writer, from `executor/chain_greedy.py` | about 150 lines, **not written** |
| test with one unseen step, from `theorizer/built.py` | about 40 lines, **not written** |

The two missing tools can be written and tried on today's finished models during the four hours of training.

## 4. Criteria, fixed now

Percentages are right answers on grids no run was trained on, in tasks that never met the operation, with an interval over tasks. Every operation is tested with **one fixed program**: a whole program written by one pair of the other half of the tasks, chosen there by running it. "Today" is the finished step-by-step control, seeds 42 / 43, then the all-six control at epoch 150 [M]. The finished all-six control is the comparison that counts.

| question | today | pass | fail |
|---|---|---|---|
| 1. Exchanges | 100 / 100 / 95.0 | 95 or more | under 90 |
| 2. Turns 2, 4, 5 | 98.9 / 96.7 / 70.3 | 90 or more | under 80 |
| 3. **The 22 practised kinds** | **12.3 / 12.3 / 13.3** | **75 or more** | under 50 |
| 4. **New combinations of practised parts** (15 kinds, never practised as such) | 2.8 / 1.3 / 1.2 | 30 or more | under 10 |
| 5. **The 5 kinds never told**: program read from ARC task A, asked on grids of task B | 7.0 / 5.5 / 8.0 | 25 or more, lower end above 15 | 12 or less |
| 1 to 5 with another operation's program (without the four turns) | 0.0 to 0.3 | 5 or less | over 10 |
| 6. Practised operations that have exactly one library program | step by step: exchanges 44 of 45, bank 0 of 99 | 80% or more | under 50% |
| 7. **Ordinary tasks with an accepted list of two or more** that is right on 4 of the 8 measuring grids and uses a program that is shared (section 3) | about 1 by accident | 5 or more tasks | 2 or fewer |
| 8. Accepted lists of two or more that are right on 4 of the 8 measuring grids | 0.8 of 2.7 | half or more | under a third |
| 9. One unseen step: a task's own rule plus a practised operation it never met; counted where the rule alone is right | 82.2, by trying all 52 [R] | 60 or more, by the library | under 30 |
| 10. Score | all six 55.7 | see below | under 52.2 |

**Reported without a mark**
- The four turns (11.9 / 17.9 / 3.3 today). 50% would be a clear gain.
- Results of question 3 by kind, and against the number of questions a kind got.
- Tasks that ONE library program explains: 6 / 5 of 297 today [M]; the hand count says 35 are possible. A whole rule in one practised operation shows no composition, so it gets no pass mark.
- How often such a task's own reading writes exactly that program: 39 / 7% of its readings today [M].
- **The ceiling for question 7:** the hand-found lists of the 10 tasks, run with the library's programs. If the ceiling is 3 tasks, 3 found lists are a perfect result, and the mark of 5 says nothing about the programmer.
- Long chains and swapped operations. These follow from running a network twice. They check the machine and prove nothing about codes.

**Score rule.** Compare task by task with `neo_on_arc_base_all6_s42`. One comparison is uncertain by 3.5 points.
- Under 52.2: practice costs score. Stop this line until that is repaired.
- "Nothing lost" may be said only with two seeds and a lower end above -2.
- "The score rose" may be said only with two seeds and a lower end above 0. Then give the 5 evaluation tasks apart that one practised operation solves by itself (1.25 points at most [C]).

## 5. What each outcome means

| outcome | meaning | next |
|---|---|---|
| 1 and 2 fail | the extra questions disturb what already worked | fewer questions a batch; nothing else can be read from the run |
| 3 fails, 1 and 2 pass | these operations are harder than a colour swap, or need more practice | look at the rate against practice by kind; keep the kinds that rise |
| 3 passes, 4 fails | a code is the name of one whole operation, not made of parts | try separate codes for the act and for the thing or colour |
| 3 passes, 5 fails | sharing comes only from being told what to practise | reuse before new (section 6); do not claim that the model discovers operations |
| 5 passes | codes also become shared where only ARC tasks showed the operation. The strongest result this run can give | second seed at once |
| 3 and 6 pass, 7 fails under a good ceiling | the operations are there, the programmer does not find them | work on the programmer only, no new 4-hour run |
| 3 and 6 pass, 7 fails with a low ceiling | the steps are too weak on new grids | the RE-ARC setting |
| 7 passes, 9 fails | known lists work, a new step still breaks the task | practise "known operation, then unknown rest" |
| 10 under 52.2 | too much weight taken from the ordinary tasks | 6 questions a batch, or ordinary visits put back |
| a result between the two marks | undecided | second seed before anything is claimed |
| all pass | unnamed operations, practised alone, are shared programs that write some ARC tasks | section 6 in order |

**What may be claimed if it works:** "An unnamed operation that is practised alone becomes one program that works in tasks that never met it." Not: "NEO found the operations of ARC." We chose the 22 kinds, by counting on the 400 training tasks with hand-written material.

## 6. What comes second, in this order

1. **Seed 43** of the same run (last argument 43).
2. **The same run without a codebook,** if questions 3 to 5 pass. Use `vectors` in place of `codes` and the name `neo_on_arc_base_spliced_off_bank_all6_vectors_s42`. A run with vectors but without the extra questions, `neo_on_arc_base_spliced_off_vectors_s42`, has been training on GPU 3 since 20:48; I did not start it. If free vectors pass questions 3 to 7 as well, the codebook gets no credit for them.
3. **Reuse before new.** The step that puts pressure on ordinary tasks. If a library program explains an ordinary pair when it is run, teach the reader to write that program instead of a private one. The target is chosen by running, never by name. The trained reader for longer lists learns in the same way.
4. **Lists on evaluation tasks,** the only way lists can touch the score. A list needs examples the network was not trained on, and evaluation tasks have only their demonstrations. So train two networks, each on the demonstrations of one half of the evaluation tasks, and let each judge lists for the other half. It costs two runs and uses no answers.
5. **The RE-ARC setting,** where NEO scores 67.5 against 50.5 here [R]. In the base setting a private step is right on only about 17% of new grids [R], and I expect it to be more there [G].
6. **A free number of codes in one operation, and of rounds.** Not in the first run, because it would be a second change. For the all-six control at epoch 100, exchanges are right in 66, 66, 62, 60 and 58% with 5, 6, 7, 8 and 10 rounds [M], so six is already not a fixed need. The six codes are added up before the network sees them, so it does not count them either.

## 7. What this does not solve

- **Few ARC tasks can be written this way.** With these operations the hand count gives 35 tasks with one operation and 10 with two or three. For 17 more exactly one step is missing. [C]
- **The score.** This run cannot raise it through lists. A gain could come only from practice helping ordinary reading, and I do not expect one [G].
- **One operation still has six code places.** Several can be redundant, but the number is not chosen by the programmer.
- **We chose what is practised.** Only questions 4 and 5 say something about operations we did not give.
- **Nothing in this run pushes ordinary tasks** to use shared programs. We only measure whether they do. The push is point 3 of section 6.
- **Only a grid is handed on.** 181 of 400 hand-written programs would also need a selection, a value or the original input at some cut [R].
- **The four turns** stay mixed up, most of all on large grids.
- **Rules with several colours,** NEO's largest loss [R], are not touched.

## 8. What I am unsure of

1. Whether 30,700 questions a kind are enough for kinds with many operations. "Repeat twice" is one operation; painting in "some colour" has 10 to 100, so one of them gets about 3,000 to 300 questions [C].
2. Whether the all-six form gives ONE program for each operation. At epoch 150 it had two for 15 of 43 exchanges. If that stays, question 6 may fail although every operation works. Then the step-by-step form is better for sharing and the all-six form for the score, and we must choose.
3. The marks in questions 4, 5 and 7 are my judgement of what would convince, not derived from a test.
4. The library tool explains 6% of the bank's pairs today, because the model does not know those operations. That it will build a good library of about 400 programs is an extrapolation from 50.
5. The hand count uses our operations. The model may find other lists, or fail on some of these.
6. All-six numbers come from one seed in the middle of training.

## 9. Answers to the faults

### attack_score.md

| fault | answer |
|---|---|
| 1. No list can raise the score | **Accepted, said plainly.** Not repaired in this run: holding a demonstration out would be a second difference from the control. Section 6, point 4 gives the way with two networks. |
| 2. Most bank operations get about 8 questions | **Changed.** 22 kinds in place of about 750, kind drawn first, about 30,700 questions a kind. Results by kind. |
| 3. The price accepts wrong lists | **Changed.** No bits. Exactly right grids decide, 8 judge and 8 measure, and question 8 asks that half of the accepted lists are right. |
| 4. Gate B cannot be passed by reading | **Dropped.** No reader is trained before the run. The library is found by running and already works on two seeds. A list counts when it runs right, whichever step came first. |
| 5. The score may fall unnoticed | **Changed.** No plain visit is removed; the ordinary batch is the same token for token. Stop under 52.2, two seeds for "nothing lost". One cost stays and is stated: 82% of the loss. |
| 6. Question 1 can pass where lists cannot | **Changed.** Pass mark 75%, and the ceiling is reported beside the lists. |
| 7. Practice without glued sequences was never tested | **Changed.** The glued sequences stay exactly as in the control. |
| 8. Errors in the start plan | **Changed.** The name passes the launcher [M]. The checkpoint records the bank and the tools print it. A question that a turn or an exchange would also answer is never asked [M]. Gate A was looked at in epoch 150, was not passed by its mark, and is decided on the finished control. |

### attack_meaning.md

| fault | answer |
|---|---|
| 1. "Shared" because we practised it | **Changed.** Shared means used by accepted lists of two ARC tasks with different rules. |
| 2. A whole rule hides in one operation | **Changed.** Length one has no pass mark. The mark is on lists of two or more. |
| 3. The price does not find true splits | **Changed,** as score fault 3, with 8 judging grids and a rule that every step is needed. |
| 4. Composition is true by construction | **Changed.** Chains and swapped operations are machine checks without a mark. |
| 5. No criterion looks at a code | **Changed.** One fixed program for each operation, a whole one; "the same" is decided by running; question 6 asks for exactly one program each. |
| 6. The reader is told the operation | **Changed.** No told reader anywhere. Later readers learn from targets chosen by running. |
| 7. Ordinary tasks still stay names | **Partly changed.** The glued sequences stay, and the use of library programs is measured (6 / 5 tasks today). The push itself comes second, so that this run differs from its control in one thing only. |
| 8. The bank is a hand-made language | **Partly changed.** Five shared kinds are kept out and tested, the claim is limited, the run without a codebook comes second, and the 5 evaluation tasks are shown apart. The 22 kinds are still ours. |
| 9. Smaller ones | **Prices:** gone. **Private rule first:** peel from the end; only 2 tasks of the hand count need it. **Near copies among the kept-back:** 15 combinations stay after dropping those a practised operation answers in over 75% of cases. **Random number of rounds:** not now, reason in section 6, point 6. **One unseen step:** question 9. A practised plus a never-told operation is reported without a mark. |

## 10. Rules kept

No answer of an evaluation task was used. Their demonstrations were used once, to count that one practised operation solves 5 of them; nothing was chosen by it. Hand-written RE-ARC programs were used to count, to choose the 22 kinds and to make practice data, never as labels of codes. I used GPU 0 only, at most about 3 GiB, stopped nobody's process, and changed nothing in the repository, the frozen trees or the runs.
