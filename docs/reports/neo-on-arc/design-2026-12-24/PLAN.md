# NEO on ARC: one plan for the next 24 hours (from 24 December, 09:45 KST)

Written by the planning step from CONTEXT.md, the four designs (variety, arguments, theorizing, wildcard) and the two judgements (codes, score).
Marks: **[measured]** in a run or probe of ours, **[read]** taken from code or a document, **[guess]** neither.
`D` = `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/design/primitive`, `E` = `/data/minjun_dev/toy-NEO/arc/external`.
Nothing here has been started on a GPU, and nothing in the project was changed.

## 1. The question, in one paragraph

The user's condition is that a code is one primitive and is shared between tasks; the score comes after that, never at its price. All evidence so far says that the six codes of a pair are a NAME of its rule: with an operation added to 25% of the training sequences, 84% of all codes of the program change at once, and no single code carries the operation [measured]. One single code a pair scores 49.50% (seed 42, finished 08:45 KST) against 51.62% for the program of six at the same seed [measured]: read one an iteration, six codes buy next to nothing over one name. The second try with added operations, `each` + rules25, ended at 50.00% against 53.38% for `each` without them (seed 42, finished about 08:55 KST) [measured; what its codes do with the added operations is not read yet]. A name is the cheapest solution whenever the demonstrations show the rule that is asked, because then the six codes only have to point at it. So the central claim, "a composed program is cheaper than a name once rules cannot be named", is only tested when **no demonstration shows the rule that is asked**. The plan builds that situation and nothing else.

## 2. What is done first: spliced programs

The smallest change that tests the claim. It is `theorizing`'s lending, built with `wildcard`'s table of places and `variety`'s safeguards.

A share of the training sequences of the KNOWN tasks (all answers in the training files, so no evaluation task) becomes one of three kinds:

| kind | share of the changed | shown | asked |
|---|---|---|---|
| apart | 3/8 | the task as it is, and 1 to 3 pairs that show one operation ALONE, on small grids of other tasks | the task's rule, then the operation |
| whole | 3/8 | the task with the operation on every output, and the operation alone as above | the same |
| alone | 2/8 | the operation alone, 2 or 3 pairs | the operation, on an output of this task; an ordinary sequence |

In "apart" and "whole" the executor is handed ONE program: the operation's code 1 stands in iteration 1, the task's own codes 1 to 5 stand in iterations 2 to 6. Everything else of both programs is left out.

- In "apart" there is nothing to name: no pair shows the asked rule. The loss can fall only if one entry does the operation inside the program of a task it was not written for.
- In "whole" the operation is handed over already, so the task's codes pay for being the rule WITHOUT it. This is what is meant to pull the operation out of the name.
- Operations: the 7 turns and the 45 exchanges of two colours that `output_rules.py` already has. No library, no labels, no new loss, no new parameter.
- The operation stands FIRST for all operations. The answer is written cell by cell, so a turn has to be known before the rule is worked out at a cell. In the corrected toy one lent entry in the first place gives 70.1 / 74.7% on tasks that never met the operation, 0 to 3% with nothing lent, and recolouring works from the first place too (74 / 87%) [measured, two seeds].

NEO stays what it was: a programmer reads each pair alone, codes come from one codebook learned from scratch, the executor carries out one code an iteration, and at test time the program is found by explaining the demonstrations. Evaluation is untouched; every ordinary sequence keeps codes 1 to 6 in iterations 1 to 6.

**What has to be said openly.** This is weak supervision. The model is told, in these sequences only, which pairs show the operation and that its code stands first. It is not told which operation it is, how many there are, or that two sequences share one. No code is labelled.

**Why this is not a repeat of rules25.** There, the operation was put on all outputs, demonstrations included, so the pair (task, operation) could be named, and was. rules25 is therefore the finished "shown together" partner of this run, and needs no new GPU time.

A checked draft exists in `D/plan/code/src` (356 lines of diff in `D/plan/spliced.patch`; new file `spliced_programs.py`, 97 lines).

## 3. The second line: score without touching the codes

`each` (code t chosen after iteration t) scores 53.38 and 50.75 (seeds 42, 43); the same 512-entry codebook read without order ("all6") scores 56.50 at seed 42, and its share of votes on the right grid is 2.9 points higher [1.5, 4.3] than that of `each` [measured]. The codebook costs nothing against six free vectors (56.6); what costs is that iteration t sees one code only, while the exits ask it for the whole answer. `PROGRAM_PAST=1` lets iteration t read code t plus, through one matrix that starts at zero, the sum of the codes BEFORE it. Order stays: code t is unknown before iteration t. About 15 lines, ported out of the `arguments` folder without its other parts. No new data.

## 4. Runs

About 4 GPU hours for a base run (3.5 training, 0.3 evaluation, the rest measuring), 9 for the best setting [measured]. One run a GPU, GPUs 0 to 3. The queue `queue_neo_codebooks.sh` ended at 09:03 KST; GPUs 1 and 2 are free. `neo_on_arc_base_executed_rules25_s42` on GPU 3 is NOT in that queue, so it has to be measured by hand when it ends, about 12:20 [read]. Times are estimates.

**Slot 0, 09:45 to 11:00.** Install, the checks of section 8, the two-epoch run.

**Slot 1**

| run | GPU, start | what | compared with |
|---|---|---|---|
| **L1** `neo_on_arc_base_spliced_s42` | 1, 11:00 | NEO, codes written at the END, `SPLICED=0.33` | base s42, rules25, L2 |
| **P1** `neo_on_arc_base_each_past_s42` | 0, 11:00 | `PROGRAM_WRITE=each PROGRAM_PAST=1`, no new data | `each` s42 (53.38; votes 34.9), all6 (56.50; votes 37.8) |
| **L1e** `neo_on_arc_base_each_spliced_s42` | 2, 11:00 | L1 with `PROGRAM_WRITE=each` | L1, `each` s42 |
| **L2** `neo_on_arc_base_spliced_off_s42` | 3, 12:30, after `executed` | L1's sequences word for word, `SPLICED_PLACE=off`: every pair hands over its whole program as usual | L1. The control of the mechanism |

**Slot 2, about 15:30 to 21:30.** Decided by L1's gate (section 5).

| if L1 passes or is partial | if L1 fails |
|---|---|
| L1 at seed 43 | P1 at seed 43 |
| **L3** six free vectors, `SPLICED=0.33`: is the codebook needed? | L1 with `SPLICED=0.6`, only if "alone" is learned (over 60% right) and "apart" is not |
| **L4** `PROGRAM_READ=all`, `SPLICED=0.33`: is order needed? | all6 at seed 43, the partner the score line lacks |
| P1 at seed 43; or L1 + PAST if P1 is adopted | nothing more: free the GPU |

**Slot 3, about 21:30 to 06:30, best setting (9 h each).**

- **B1** the better of L1 and L1e with `SPLICED=0.33`, seed 42. Partner for L1: NEO 67.50 (exists). Only if the gate is passed at seed 42 and not lost at seed 43.
- **B2** `each` + PAST, seed 42, only if P1 is adopted. Its partner **B3**, `each` without PAST, runs beside it; without B3 the number cannot be read.
- If neither condition holds, no 9-hour run is started.

Total at most 16 + 16 + 27 = 59 GPU hours, about 15 GB on /data (83 GB free). Results of everything by about 08:00 on 25 December.

## 5. Criteria, fixed now

All comparisons at the same seed. Seed 42 lies 2.9 points above seed 43 on average, one run has a standard deviation of 2.1 points [measured]. Nothing is chosen on the evaluation tasks; each finished run is evaluated once.

**Gate 1, put-in (decides the main line).** `D/plan/code/measure.py`. ONE fixed book entry for each operation: the commonest code 1 of pairs that show it alone, on grids of the other half of the tasks. It stands in iteration 1, the task's own codes 1 to 5 behind it. Counted: operations this task NEVER met in training, RE-ARC grids never trained on, only questions whose plain answer is right and which the operation changes, at least 300 questions for turns and 150 for exchanges, from at least 30 tasks each. L2 and rules25 are counted at the BEST of four places: first; the operation's last code, or last two, behind the task; its six codes on a pair beside the task's own program, the form L2 is trained in.

| | turns and exchanges, each |
|---|---|
| passed | at least 40% right (exchanges 47%, see below), another operation's entry at most 5%, at least 20 points above L2 and at least 15 above rules25 with the same tool |
| partial | from 15% up to the pass mark, or only one of the two kinds passes |
| failed | under 15% |

**Gate 2, edit of unmodified ARC tasks (decides what may be claimed).** 35 of the 391 usable hand-written programs of the ARC-1 training tasks end in a turn (23) or an exchange (12); in 10 of them that step IS the whole task, so 25 count [measured, `edit_list.py`]. One code of the task's own program is replaced by another operation's entry; right is what the hand-written program gives with its last step changed. The best place is chosen on one half of the tasks and counted on the other. It is asked on the tasks' OWN pairs, the asked one taken out of the demonstrations: on unseen grids only 5 to 10% of the plain answers of these tasks are right, too few to change [measured]. The changed answer was never trained in either case. "ARC tasks are written in shared primitives" may be claimed only from 20% on, with the lower end of the 95% interval above 5% and at least five times the wrong entry. **Expected: near 0** (0.0% in the toy, although the same entries work there when lent [measured]). Otherwise the claim is only "the book holds codes of added operations that work inside tasks which never met them".

**Zero lines with the same tool** (CPU, 110 tasks, 8 unseen grids each). A test that rules25 or base passes does not count.

| right, of questions whose plain answer is right [95% over tasks] | rules25 | base s42 |
|---|---|---|
| its fixed code first (the arm of gate 1), turns never met | 0.0% (157 questions, 60 tasks) | 0.0% (157, 63) |
| the same, exchanges | 0.0% (181, 64) | 0.0% (178, 64) |
| its last code behind the task, turns / exchanges | 0.0% / 10.5% | 0.3% / 2.8% |
| its last two codes behind the task, turns / exchanges | 0.0% / 11.0% | 0.6% / 3.9% |
| its six codes on a pair beside the task's program, turns / exchanges (smaller sample) | 1.8% / 1.6% | not run |
| another operation's code first | 0.0% | 0.0% |
| the changed task's own program, turns / exchanges | 5.0% / 17.1% | 0.3% / 2.3% |
| the operation shown and asked alone, turns / exchanges | 21.9% / 34.6% | 4.5% / 5.4% |
| commonest code 1 of an operation shown alone covers, turns / exchanges | 23.5% / 33.6% | 19.6% / 32.5% |
| edit test, best place, 15 to 17 tasks that END in the step | 2.6% [0.0, 7.2]; 3.8% [0.0, 8.8] with the asked pair taken out | 0.0% |
| edit test, wrong entry | 1.4%; 0.0% with the asked pair taken out | 0.0% |

From the second row on, met and never met operations are counted together (316 to 317 turned and 178 to 181 exchanged questions). In rules25 the "never met" exchanges had in fact been met (it kept back turns only), which favours it. With entries taken from CHANGED tasks instead of the operation shown alone, the codes judge got more out of rules25 for exchanges: 21.4% with one entry behind the task and 31.6% with two (117 questions) [measured]. Its best number by either tool counts, so **exchanges need 47% to pass, turns 40%**. So the arm of gate 1 starts from exactly zero: even 15% would show a mechanism that no present model has, while 40% asks for more than any present model reaches on a turn shown and asked ALONE (21.9%). That is why "partial" is its own row. The plain answer is right on 19.1% of the unseen grids in both models; the final sample (400 tasks, 16 grids) is therefore needed for the counts above. The edit rows without a remark were taken while the asked pair still stood among the demonstrations; the tool now removes it, and all rows are taken again with the final sample.

**Reported, no gate.** Share of the commonest code 1 of an operation shown alone (aim 70%); number of different commonest codes for the 7 turns and 45 exchanges; the operation asked alone; L3 with the mean vector put in; Top-2, vote share, shuffled codes for every run.

**Score.** L1 below 46.9 Top-2 (base s42 minus 4.7, about 1.6 standard deviations of a difference) stops the line even if gate 1 is passed. P1 is adopted if its vote share is at least 1.5 points above `each` s42 with an interval above 0, Top-2 is not below 53.38, and shuffling the codes still costs at least 20% of the right answers (28% in `each`): a better score bought with an unordered program is refused. "Higher score" is written only with two seeds.

**Early stops** (own runs only). Loss not finite. Fewer than 100 evenly used codes at epoch 10. Exact training accuracy under 5% at epoch 40. "Alone" right in under 10%, turns and exchanges averaged, at the epoch-150 checkpoint (base s42, which never saw an operation, reaches 5%). The put-in is NOT judged before epoch 250: in the toys lending took hold late [measured].

## 6. What each outcome would mean

| outcome | meaning | next |
|---|---|---|
| L1 passes, L2 and rules25 do not | The claim holds: once the asked rule cannot be named, one entry carries the operation and works in foreign programs | seed 43, L3, L4, B1; then more operations |
| L1 = L2, both pass | Showing the operation apart is enough; the splicing does nothing. Simpler, and better | drop the place table, keep the data |
| L1 = L2, both fail | The model does not learn to carry out an operation from one code at this rate, or names again | look at "alone" and at code 1 of one live pair (same tool): if both are good, 45 exchanges on a few entries are the problem; if "alone" is bad, it is too little practice |
| live code 1 works, the fixed entry does not | Composition without a shared primitive: the operation is spread over many entries | fewer entries, or longer training; not a success |
| L3 (free vectors) as good as L1 | Composition comes from the training, not from the codebook. The codebook then has to earn its place by having ONE entry an operation | say so in the paper |
| L4 (all codes at once) as good as L1 | Order is not needed for one added operation | the claim is about shared codes, not about programs |
| gate 1 passed, gate 2 near 0 | The expected case. Added operations are primitives; the ARC rules themselves remain names | ask the user about splitting real tasks (section 7) |
| L1 passes but scores lower | Codes come first: keep it, and look for the score in PAST | L1 + PAST |
| P1 gains and order survives | The cost of the program was the lost past, not the codebook | B2, B3 |
| P1 = `each` | What costs is elsewhere: the exits, or choosing one code at a time | keep `each`; stop looking for score in the reading |

## 7. Where the judges disagree, and what is dropped

1. **Which line leads.** The codes judge puts lending first, the score judge puts PAST first and objects that theorizing has no code. Decision: lending leads, because the user puts codes before score, and because it is the only proposal in which naming is impossible rather than merely unlikely. The objection no longer holds: a draft exists and passed the CPU checks. PAST gets GPU 0 at once, since it costs the main line nothing.
2. **Data alone or data plus wiring.** "More compositions in the data" without wiring was tried (rules25) and the programs still became names. L2 is that road once more, now with the operation also shown alone, so the plan does not simply assume the answer.
3. **`end` or `each` as the first writer.** `end`: the lending toys use it, rules25, base and the 67.50 of the best setting exist as partners, and code 1 is chosen after the whole pair was read. `each` runs beside it as L1e, since it has the better score.
4. **Taken from the score judge:** known tasks only; the old token count under the exit loss; vote share beside Top-2; training-task gates.

| dropped | why |
|---|---|
| `variety` as a run of its own | nothing in it asks a code to work in a FOREIGN program; its safeguards and its library are kept for later |
| `arguments` (colours as slots, R4) | it takes the only codes that demonstrably work across tasks, colours, out of the book; its author's own ceiling is about 2 points; fragile |
| the operation BEFORE the task's rule | the same place would then mean two things |
| programs of two and three operations, the library of 26 kinds, BARC | too many variants for 512 entries at this rate; first one operation, then more |
| the 40-minute trial "first or last place" | the corrected toy answers it: first |
| a blank first iteration for ordinary tasks | costs every ordinary program one code |
| "tasks that ARE one operation" as evidence | rules25 already passes it (56% against 0.2%), so it separates nothing |

**Needs the user's word, not started:** splitting real ARC tasks at a step of their hand-written program. It would aim directly at gate 2, but it hands the model the programs' intermediate grids, a much stronger supervision than anything here.

## 8. Implementation brief

### 8.1 Install (about 10 minutes)

```
diff -rq -x __pycache__ $E/mdlARC_neo_next/src $D/plan/code/src
    # must name exactly build.py common.py neo_program.py tinytransformer.py train.py as different and spliced_programs.py as new; else rebase with D/plan/code/make_patch.py
rsync -a --exclude runs --exclude assets --exclude __pycache__ $E/mdlARC_neo_next/ $E/mdlARC_neo_spliced/
rsync -a --exclude __pycache__ $D/plan/code/src/ $E/mdlARC_neo_spliced/src/
```

`mdlARC_neo_next` stays as it is: the running jobs and the finished runs refer to it. In `scripts/arc/external/mdlarc_neo_program_run.sh` add `SPLICED SPLICED_PLACE PROGRAM_PAST` to BOTH `for V in PROGRAM_READ ...` lists (the first refuses a copy that does not know the switch, the second exports it), and beside the existing guard for names with "rules" one that refuses a name with "spliced" when SPLICED is unset, and the reverse. The switches land in `specs/neo/<name>.environment.json`, where the measuring scripts read them.

### 8.2 Switches (defaults leave present behaviour bit for bit)

| switch | default | values |
|---|---|---|
| `MDLARC_NEO_SPLICED` | 0 | share of the known tasks' training sequences; refuses OUTPUT_RULES, PROGRAM_LENGTH, CROSS_TAIL other than 1, CODE_PASSES other than split |
| `MDLARC_NEO_SPLICED_PLACE` | first | `first`, or `off` = the control L2 |
| `MDLARC_NEO_PROGRAM_PAST` | 0 | 1 adds one matrix width x width, zero at the start; part of the checkpoint's format name (`_past`) |

### 8.3 What the draft changes

- `spliced_programs.py` (new). `spliced(dataset, task, shown, target, visit_seed, share, iterations, place)` returns `(demonstrations, asked pair, rows of places or None, early)` or None for "leave alone". Rows: task pairs `[0,0,1,2,3,4,5]`, operation pairs `[0,1,0,0,0,0,0]`; column 0 is the blank, column t is iteration t, the number is the row of the pair's own program. `shown_alone` takes grids of at most 150 cells from OTHER tasks and only pairs that tell the operation by themselves. `known` keeps evaluation tasks out. Kept back in every run alike: one kind of turn from every task (the same as in rules25), and all exchanges from one task in five. Draws use a private seed.
- `common.py`. `build_training_parts` (with `build_training_sequence` as a wrapper of the old signature); `collate_examples` adds `plan["code_place"]` [pairs, 7] and `plan["exec_layout"]["early"]` to every batch when SPLICED > 0, so nothing is compiled twice.
- `tinytransformer.py`. `_programmer_codes` ends in `read.gather(1, code_place)`. The losses after iterations 1 to 5 skip "apart" and "whole" (the program is not complete there) but are still divided by the OLD number of tokens, so ordinary sequences weigh what they weighed. Both places where a layer picks its code go through `program.so_far`.
- `neo_program.py`. Parameter `past` and `so_far(reads, step)`. Signatures of `forward`, `write_step`, `finish` unchanged. Do NOT take `D/arguments/src_new` for PAST: it changes the return values of `write_step` and breaks the present checks.
- `build.py`, `train.py`. Switched on for training only, printed at the start, stored as `checkpoint["spliced"]`, resuming with another value refused. In the best setting only RE-ARC sequences change, since they are never enlarged.

### 8.4 Checks

Passed on the CPU by me [measured]:

| check | result |
|---|---|
| switches off, one real epoch from the loader | 5,445 sequences, 0 differ |
| switches off, logits of a small network, for `end`, `each`, vectors, read-all | bit-identical |
| packed against dense path, six forms, PAST with a filled matrix among them | at most 4e-15 apart |
| a spliced batch against the same programs put together by hand | at most 4e-15; the ordinary sequence beside it unchanged |
| loss parts, gradients | reach exactly the codes that are read |
| compiled against uncompiled (CPU, stand-in for the attention kernel) | `end` + SPLICED, 4 batches: equal, no recompiling. `each` + PAST: one batch only |
| real loader, SPLICED=0.33, epoch 7 | 23.2% of all sequences changed (30.9% of the known tasks'), 0 violations, tokens +1.8%, largest batch 58,927 against 58,111 |

Must pass before L1 and P1 start (GPU, about 40 minutes):

1. `D/plan/code/same.sh` and `check_paths.py <new copy>/src full` once more on the installed copy.
2. `mdlarc_neo_program_check.py <copy>/src` for: nothing set; `PROGRAM_WRITE=each`; `PROGRAM_WRITE=each PROGRAM_PAST=1`; `PROGRAM_READ=all`; vectors. With PAST=1 and the zero matrix, check 3 holds up to rounding only; with a filled matrix its expected value has to go through `program.so_far`.
3. `mdlarc_neo_program_train_check.py <copy> base <empty folder>` for: nothing set; `SPLICED=0.33`; `each` + PAST. Its outside sum of the exit loss needs the `early` mask for SPLICED. It covers resuming.
4. `mdlarc_neo_output_rules_check.py dump <copy> base ... 7` with SPLICED=0.33 for the seeds of the real run; evaluation tasks: 0 sequences changed.
5. A run of 2 epochs with `VIEWS=2` through the whole chain; read the start line "Spliced programs: ...", the seconds an epoch, the peak memory (expected about 1.5% above the partner's 45 to 51 GiB [guess]), and that `measure.py` loads the checkpoint.

Any failure: that run does not start; the other line goes on.

### 8.5 Start

```
S="SOURCE=mdlARC_neo_spliced"; R=scripts/arc/external/mdlarc_neo_program_run.sh
env $S SPLICED=0.33                                 bash $R neo_on_arc_base_spliced_s42       1 base codes
env $S PROGRAM_WRITE=each PROGRAM_PAST=1            bash $R neo_on_arc_base_each_past_s42     0 base codes
env $S PROGRAM_WRITE=each SPLICED=0.33              bash $R neo_on_arc_base_each_spliced_s42  2 base codes
env $S SPLICED=0.33 SPLICED_PLACE=off               bash $R neo_on_arc_base_spliced_off_s42   3 base codes
env $S SPLICED=0.33                                 bash $R neo_on_arc_base_spliced_s43       1 base codes 512 32 1 330 0 "" "" 43
env $S SPLICED=0.33                                 bash $R neo_on_arc_base_vectors_spliced_s42  <gpu> base vectors
env $S SPLICED=0.33 PROGRAM_READ=all                bash $R neo_on_arc_base_all6_spliced_s42     <gpu> base codes
```

The run script refuses a GPU with too little memory (57 GiB); another job holds about 34 GB on GPU 0 and 24 GB on GPU 3, so 64 and 73 GB are left. Freeze the copy once L1 has started; every later run uses the same one. In L4 an operation pair hands over the sum of all its codes, since a model that reads everything at once has no place 1; say so beside its number.

### 8.6 Measuring

After each finished run: `mdlarc_neo_program_measure.sh <run> <gpu> codes 512` (use and shuffling), `D/judge_score/votes.py` with the run's name added (vote share, paired over tasks), and

```
$E/venv_mdl211/bin/python D/plan/code/measure.py <run> <checkpoint> <out.json> cuda 400 16      # or cpu 110 8, about 30 minutes
```

`measure.py` and `edit_list.py` are drafts, run on the CPU only (results in `D/plan/code/out`); the GPU path is untested, and its batch limit (60,000 tokens) should be lowered if another job shares the card. Move them into `scripts/arc/` under the project's own names. Run them on L1's checkpoints of epochs 150 and 250 while it trains (CPU), and with 400 tasks on rules25, `each` + rules25 (the partner of L1e), base s42, the free vectors and all6 before L1 ends, so that the zero lines of the final sample stand before the result is seen. In the best setting take only RE-ARC pairs that are not in its `rearc_challenges.json`.

### 8.7 Before slot 3

Count with the real loader in the best setting what share of the sequences changes (`stats.py` with that setting; wanted 15 to 25% of all) and that enlarged sequences never do. Not yet done.

## 9. Risks, plainly

- **Turns are hard to carry out.** rules25 got turned questions fully right in 3.1% against 32.5% unturned. If turns fail and exchanges pass, the result is "partial" and is reported so.
- **45 exchanges, about 2,700 spliced sequences each in a whole run** (27,000 for each turn) [scaled from two epochs]. Exchanges may share entries by colour. The tool therefore prints how many different entries the 45 have.
- **Iteration 1 may become a reserved place** for added operations, with the ARC codes behind it still names. Gate 2 exists to say so.
- **Fewer plain visits:** known tasks keep about 69% of them, evaluation tasks all.
- **One seed until the evening.** The first claim on codes rests on gaps of 20 points, not on a second seed; the claim on score does not.
- `PROGRAM_PAST` could turn a program into a bag of codes. The shuffling condition in its criterion is the guard.
