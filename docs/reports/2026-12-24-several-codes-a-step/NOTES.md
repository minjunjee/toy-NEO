# Several codes an iteration (slots), 2026-12-24

`MDLARC_NEO_PROGRAM_CODES=n`, default 1. With n > 1 iteration t of the loop reads n codes. The pair's end state gives n vectors an iteration, each through a read matrix of its own. Each is replaced by the nearest code of the one shared codebook. Every slot has a write matrix, the same in all iterations. The n written vectors are added and normalised as today. Iteration t reads the codes of iteration t and nothing else.

Nothing outside this folder was changed. The tree is `mdlARC_neo_slots`, the patch against the frozen tree `slots.patch` (92 lines added, 18 taken out), the patch of the tools and the launcher against the repository `tools.patch`.

## To use it

1. Copy the tree: `cp -r <this folder>/mdlARC_neo_slots /data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_slots`. The launcher looks for SOURCE there.
2. The base run with 3 codes a step, G a GPU from 0 to 3 with 57 GiB free:

   `SOURCE=mdlARC_neo_slots PROGRAM_CODES=3 bash <this folder>/tools/mdlarc_neo_program_run.sh neo_on_arc_base_slots3_s42 G base codes`

   With spliced programs: `SPLICED=0.33` in front and `neo_on_arc_base_slots3_spliced_s42` as the name.
3. `cd toy-NEO; patch -p1 < tools.patch` changes the launcher, the two check scripts and the four measuring tools in `scripts/arc`. The measuring wrappers need no change: they read the switches a run wrote down.
   `tools.patch` is made against the repository of 2026-12-24 12:55, commit b9be955, with its new switch BANK in the launcher and "one kind of code" in `mdl_one_code.py`. If one of the seven files changes again, the patch stops there. Then merge by hand; do not copy a file from `tools/` over a newer one.

**The repository's present launcher must not be used for this.** It does not know PROGRAM_CODES and says nothing: it would train ONE code under a name that says slots3. Use the one in `tools/`, or apply `tools.patch` first.

Not to be mixed up with `PROGRAM_SLOTS`, which in mdlARC_neo_exec is the number of tokens a code reads.

## What works and what is refused

Works: PROGRAM=codes and vectors, PROGRAM_WRITE=end, PROGRAM_READ=step, spliced programs, base and rearc. Output rules change only which tasks are shown, so nothing in them depends on n; they were not run with n > 1.

Refused when `common.py` is imported, for n > 1: PROGRAM=off, PROGRAM_READ=all, PROGRAM_WRITE=each, PROGRAM_PAST=1, CROSS_TAIL other than 1. Also n < 1. `Program` refuses the same by itself. The launcher refuses them before it makes a run.

Spliced programs: the operation hands over all n codes of its iteration 1, the task's codes follow one iteration later.

## Scaling

No factor. Every write matrix starts with the same spread as today's single one. The sum is sqrt(n) longer, and the normalisation behind it takes that off again, so a factor 1/sqrt(n) on the sum would change nothing. What an iteration reads starts as today (width 384, 512 codes of 32): root mean square 1.0000 for n = 1 to 4, mean size 0.7978, 0.7987, 0.7982, 0.7986, codebook loss 0.03821, 0.03828, 0.03829, 0.03828. At one seed slot 1, the blank and the codebook start with the very numbers of n = 1.

What does change, measured at the start for n = 2, 3, 4:

- the gradient of the answer on a read or write matrix is 0.71, 0.58, 0.50 of today's (1/sqrt(n))
- the pull of the codebook loss on a vector is 0.50, 0.33, 0.25 of today's (1/n), because the loss is a mean over all codes of a program. Its weight in the loss does not grow, but against the answer each vector is held to its code by 1/sqrt(n) less.

## Parameters, time, memory

Full size: width 384, 8 layers, 6 iterations, 512 codes of 32 dimensions, 19,057,866 parameters today.

| n | program | more than today | network | running means |
|---|---|---|---|---|
| 1 | 102,784 | 0 | | 6 x 32 |
| 2 | 188,800 | 86,016 | +0.45 % | 12 x 32 |
| 3 | 274,816 | 172,032 | +0.90 % | 18 x 32 |

A slot is 6 read matrices of 384 x 32 and one write matrix of 32 x 384.

Training step, compiled, 4 sequences of ARC (5,800 tokens), the three networks taking turns on GPU 1 beside other jobs, 40 turns: n = 2 takes 0.998 of today's time (middle half of the turns 0.96 to 1.05), n = 3 1.000 (0.95 to 1.08). So no cost that can be seen; one below about 5 % would not show. Peak memory of a step 4,096 MiB for all three, 0.02 MiB more a slot. The parameters with gradient and optimizer state add about 1.3 MiB a slot (reckoned, not measured). Decoding was not timed.

## Changes in the tree, by file and line (new lines)

- `src/neo_program.py`
  - 19-24, 82 what slots are, in the texts at the top and of `forward`
  - 43, 45-46 argument `slots`, and what it refuses
  - 54 running means for every code of a program
  - 59-67 the further read and write matrices, drawn last. `steps` is iterations x slots from here on, in the order iteration 1 slot 1, iteration 1 slot 2, .. So the codebook loss (a mean), `count`, `restart` and the running means go code by code without a change
  - 99-100 the sum of an iteration's written codes
  - 121-122 `write_step` refuses
  - 179-201 `report_steps`: with n > 1 `told` asks the same slot of the iteration before, `told` and `agree` are means over the slots; new `told_by_slot`, `agree_by_slot`, `told_inside`
  - 212-237 `report`: with n > 1 `evenly_by_step` and `shared` count the slots of an iteration together; new `shared_within_slots`, `evenly_by_slot`, `shared_by_slots`
- `src/evaluate.py` 484-486, 914-916 the cache of speculative decoding is one block longer (see "After the review"). Only `inference_speculative: true` is touched, that is rearc
- `src/common.py` 122-128 the switch and its refusals; 134-135 the sequence format ends in `_slots<n>` for n > 1
- `src/tinytransformer.py` 57, 1443, 1446, 1916 hands n to `Program`; two texts
- `src/build.py` 20, 587 one word in a message
- `src/spliced_programs.py` 15-16 one sentence in the text at the top
- `src/ablation_validation.py` 12, 18-33, 68 the preflight of a launch, only for PROGRAM=codes and n > 1: see "A preflight that failed"

Not changed because they work on what an iteration reads, or code by code: `train.py`, the rest of `evaluate.py`, `checkpoint_io.py`, the gather of the spliced programs. A checkpoint with another n is refused by the sequence format, and its weights do not fit either.

New in the log line of the codebook, for n > 1 only:

- `shared_within_slots=a/b` the figure for "are codes shared between iterations": of the b pairs of a slot and a code in use, a are in use at two iterations or more, where the executor reads the same vector. `shared=a/b` also counts a code that slot 1 uses in iteration 1 and slot 2 in iteration 2, which it reads as two unrelated vectors. So `shared` rises with n by itself: never compare it with a run of one code
- `evenly_by_slot` as if so many codes were used evenly, by slot
- `shared_by_slots=a/b` of the b codes in use, a are in use in two slots or more. Near 0: each slot has a part of the codebook to itself, as an act and an attribute would
- `told_inside` how often a slot's code is the one that most often stands beside the code of the slot before it. Near 1: the slots repeat each other
- `told_by_slot`, `agree_by_slot`

## Tools (`tools/`, all with the same meaning as before for one code an iteration)

- `mdl_programs.py` a reading of a run with n > 1 says `slots`; one that does not say has one code. Figures by step are by code, "code 1" is all codes of iteration 1, `--slot k` looks at one slot alone. New: how well slot 1 tells the other slots of the same iteration, use by slot, pairs of a slot and a code used at two steps or more. Existing readings give the same files, byte for byte (compare, steps, parts, ranked).
- `mdl_program_use.py` a step is all n codes of its iteration. New conditions: one slot of one step replaced, one slot replaced in all steps, slots exchanged, slots 2.. told by slot 1. About twice as many rounds of questions for n = 2 (90 against 46). Old runs give the same file.
- `mdl_primitives.py` "its code first" puts in all n codes of the operation's iteration 1, the edit replaces a whole iteration. New: the edit with one slot alone, listed apart ("one slot alone") so that the first figure stays comparable with runs of one code; n times as many more questions. Old runs give the same answers, every single one.
- `mdl_one_code.py` (section 13 of the design: does one code decide the operation?) what one code is to an old run, all n codes of an iteration are here: "iteration 3" is put in as a whole, and "chosen" is chosen among whole iterations. Every code is also asked for alone, as place 3.2 (slot 2 of iteration 3), under "one slot alone". "one kind of code" looks for a code in its own slot of every iteration, because each slot reads the codebook with a matrix of its own, and for all n codes of an iteration side by side. For the claim that ONE code decides, read the figures under "one slot alone". Old runs give the same figures.
- `mdlarc_neo_program_run.sh` PROGRAM_CODES in both lists, the checks and the last line. The name must contain `slots<n>` exactly when PROGRAM_CODES is set. It forgets every MDLARC_NEO_ switch of the calling shell first. The name guard and the switch BANK of the repository are in it; the slots tree does not know BANK, so the two together are refused. The seventh argument is called "programs a pair" now, which is what it is.
- `precision_of_evaluation.py` (new, stays here) answers the evaluation tasks of one finished run with the evaluation's programs and with those of the 32-bit network.
- `mdl_model.py`, `mdl_edit_list.py` are links to the repository's.
- `mdlarc_neo_program_check.py`, `mdlarc_neo_program_train_check.py` extended, see below.

The repository's unchanged tools on a run with n = 2, tried: `mdl_programs.py` takes its 12 codes for 12 steps without a warning, so do not use the old one there. `mdl_primitives.py`, `mdl_operation_use.py`, `mdl_one_code.py` (through `mdl_primitives.py`) and `mdl_program_use.py` with --reading stop with an error. `mdl_program_use.py` without --reading works and replaces whole iterations. `mdl_kmeans_book.py` refuses a run whose format does not end in its vectors (read, not run). `mdl_operation_use.py` and `mdl_kmeans_book.py` were not extended.

## Checks

Logs in `logs/`. Small networks (width 96, 4 layers, 3 iterations) unless said otherwise.

One code an iteration against the frozen tree, unset and set to 1, everything the same to the last digit:

| how | forms | |
|---|---|---|
| `equals_frozen.sh`, CPU, 32 bits: start, random state, outputs, gradients, three updates, counts, moves, log texts, caches | codes and vectors, end; each; all; one code; each and past; spliced; tail 2 | same, 682 to 927 tensors and texts each |
| `train_equals_frozen.sh`, GPU 1: compiled training as the trainer does it, 48 updates, two checkpoints with optimizer state, the log | vectors; codes with spliced programs; codes | same, 2,354 to 2,372 entries and 17 to 21 lines each; the frozen tree run twice agrees with itself as well |

`mdlarc_neo_program_check.py` (items 1 to 11 as before; 21 the reading is the sum of its own codes and starts as today; 22 a vector moves the reading of its own iteration and no state before it; 23 spliced; 24 CPU, 32 bits) and `mdlarc_neo_program_train_check.py` (loss, gradients, means, moves, every logged figure counted again by hand, resuming), GPU 1:

| | n = 1 | n = 2 | n = 3 |
|---|---|---|---|
| check, codes | pass | pass | pass |
| check, vectors | pass | pass | |
| training, base, codes | pass | pass; spliced 0.5 pass | pass; spliced 0.33 pass |
| training, base, vectors | | pass | |
| training, rearc | | codes pass, vectors pass | codes pass |
| codes written each, codes read all: check and training | pass | refused | refused |

- fast forms against the plain one, 32 bits: programs written by a loop over single pairs within 3e-6, dense, full and split form within 3e-6, a padded batch against the tasks alone within 3e-6, 99 tokens decoded one by one in a padded batch against the full pass within 3e-6
- 16 bits on the GPU: packed against dense within 0.0625, compiled within 0.086
- the gradient of the answer reaches all 6 (9) read matrices and all 2 (3) write matrices, in every update of the training check
- spliced: 60 of 173 pairs' programs were put together from other iterations, each within 1e-6 of a plain loop
- resuming: the first batches after it are the same to the last digit
- `mutants.sh`: six wrong versions (order of the codes, exchanged or shared write matrices, shifted iterations, a slot left out ..) are all caught
- `refusals.sh`: 20 combinations and checkpoints refused, 2 right ones taken
- `launcher_guards.sh`: 32 names and settings, all taken or refused as they should be; and 3 runs set up from a shell with four switches of another run left over: each gets its own switches and no others
- `speculative_cache_check.sh`, `speculative_answers.py`: see "After the review"
- the tree's own tests of decoding (`tests/`, five files, GPU 1): 184 pass and 19 fail, the same ones in the frozen tree
- `chain.sh`: the whole launch in a sandbox with a network of width 96 and 512 codes, the tree put there by `cp -r`, the launcher started from an empty environment: n = 3 plain (the command above but for the width, the epochs, the batch and 2 views) and n = 2 with spliced 0.33. Data, preflight, two epochs, evaluation, submission file. Then `chain_measure.sh`: three changed tools on each run
- tools on old runs, the same figures as the repository's: `old_readings_unchanged.sh`, `old_primitives_unchanged.sh`, `old_one_code_unchanged.sh`, `use_checks.sh`
- tools on runs with several codes: `slots_reading_check.py` (a reading made so that the answers are known), `slots_use_check.py` (35 rounds for n = 2, 44 for n = 3), `slots_primitives_check.py` (3,410 programs for n = 2, 4,420 for n = 3), `slots_one_code_check.py` (5,776 programs for n = 2, 7,600 for n = 3). The last three work out again, code by code, what the executor was handed

All of this was run again on the final tree on 2026-12-24 after the review: `run_checks.sh`, `old_forms.sh`, `rest_of_checks.sh` and the CPU scripts. The repository's launcher and `mdl_one_code.py` changed during that. After their changes were merged into the two copies, what depends on them was run once more: `launcher_guards.sh`, `slots_one_code_check.py` for n = 2 and 3, `old_one_code_unchanged.sh`, `chain.sh 3` and its measurement (`logs/after_the_merge.txt`). The chain with 2 codes and spliced programs ran with the launcher from before the merge.

## After the review

Two reviews named six defects. All six were seen again here first.

| defect | what was done |
|---|---|
| speculative decoding writes behind its cache (rearc only; older than the slots) | fixed in `src/evaluate.py`. A row can hold up to `width - 2` tokens more than its limit when it is done, and goes on writing blocks of `width` behind them until the last row is done, so `2 * width` slots are needed and not `width`. `speculative_cache_check.py` gives two answers that never end: the frozen tree writes to slot 128 of 128, the slots tree stays inside at 17 limits with the largest overhang there can be (6 slots), and its answers are those without speculation. On the GPU the two trees give the same 85 of 85 answers of neo_on_arc_rearc_s42, also at limits where their caches differ in size |
| `shared` in the log counts codes that no iteration reads as the same vector (n > 1) | new figure `shared_within_slots`, counted again by hand in the training check for n = 2 and 3, and on made-up counts. `mdl_programs.py` had the same gap: two new entries under "use" |
| evaluation in 16 bits exchanges some codes | real, and left as it is: see below |
| `mdl_one_code.py` reads a run with n > 1 without a word about slots | extended, a copy is in `tools/` and in `tools.patch` |
| a switch left over in the shell passes the launcher's guards | the launcher forgets all MDLARC_NEO_ switches first. No finished run was hit: every environment file under mdl_work holds only what its name says |
| the launcher's last line contradicts itself | "1 program a pair" |

**16 bits in the evaluation.** The program is computed in 32 bits, but the end states it reads are rounded to 16. `precision_of_evaluation.py` answered the 400 evaluation tasks in 4 views, once as the evaluation does and once with the programs of the 32-bit network, everything else the same:

| run, one code an iteration | programs with another code | same answer | right, as evaluated | right, 32-bit programs | right only the one way / only the other |
|---|---|---|---|---|---|
| neo_on_arc_base_s42 | 12.4 % | 1,594 of 1,676 | 33.00 % | 33.17 % | 4 / 7 |
| neo_on_arc_base_spliced_s42 | 9.4 % | 1,625 of 1,676 | 34.90 % | 34.73 % | 6 / 3 |

Together 10 answers one way and 10 the other: no loss that can be seen. With 2 or 3 codes more programs will be hit (about two and three times as many, reckoned). The evaluation was not changed, because every finished run was scored this way and a change for the slots alone would make them incomparable. To be sure for a run with slots, score it both ways once it is trained: about 25 minutes, 5 GiB,

`<the run's MDLARC_NEO_ switches> <venv>/bin/python -I <this folder>/tools/precision_of_evaluation.py --code <run>/src --checkpoint <run>/tiny.pt --out x.json`

## A preflight that failed

The first launch of the whole chain stopped in `ablation_validation.py`: compiled and dense form 0.58 apart, 0.1 allowed. Cause: one vector of its untrained network lay almost halfway between two codes (0.0028 in cosine), and the compiled graph's rounding took the other one. Of 30 such networks (`preflight_margins.py`) the 27 in which both forms chose the same codes lay at most 0.051 apart, the 3 in which one code differed at least 0.21. The frozen tree fails in the same way with one code and that codebook (64 codes of 8 dimensions). With 512 of 32 it passed for n = 1 to 3 and failed for n = 4, because more codes mean more vectors near a middle. Now, for n > 1 only, the preflight draws its test codebook until no vector is nearer than 0.005 to a middle. It passes for n = 2 with 64 to 2,048 codes and for n = 3 and 4 with 512. For n = 1 it is as it was, so an unlucky codebook size can still stop a launch there. This never touches the codebook of the run.

## Failures of my own checks on the way

- The decode check failed once for n = 2 with a message about disagreeing tokens. No token disagreed: the untrained network had ended one answer after a single unclear token, and the check demanded a clear one in every task. It now demands eight over the three tasks.
- The check of what spliced programs hand over failed by 0.0012 against 0.001 allowed. Training rounds products of matrices to 10 bits (TF32). With that off inside the check the distance is 1e-6, and 1e-5 is allowed now.

## Not checked

- No run was trained for long, so nothing here says whether slots help, or whether they part into act and attribute. Nothing pushes them to: they start alike and share the codebook. `told_inside` and `shared_by_slots` will show it.
- n > 1 at full size was run for the cost measurement (126 steps on 3 batches) and by the reviewers (n = 2, 360 updates; n = 3, one epoch), never with the full batch of 32.
- What the 16-bit evaluation does to a trained run with n > 1.
- `mdl_operation_use.py` and `mdl_kmeans_book.py` for n > 1.
- Several codes together with the bank: `mdlARC_neo_bank` and this tree are two trees, neither has the other's change.
- Output rules together with n > 1, a launch at full size, and training on several GPUs.

## This folder

- `mdlARC_neo_slots/` the tree, `slots.patch`, `tools/`, `tools.patch`, `logs/`
- `fresh_tree.sh` makes the tree again from the frozen one (`edit_tree.py` holds the change) and writes slots.patch; `tools_patch.sh` writes tools.patch and tries both patches
- `env.sh` the switches of a small check; it lets nothing start on GPU 1 with less than 25 GiB free
- `out/` what is left of the checks; the large folders were deleted, the scripts make them again. `out/t_codes2/` is a small trained network with 2 codes an iteration, which some of the checks read. `use_checks.sh` has to run before `chain_measure.sh`, `chain.sh` too, with the same words. `run_checks.sh "train_base codes 2" "train_base codes 3"` has to run before `rest_of_checks.sh`
- `review_model.md`, `review_chain.md` the two reviews
