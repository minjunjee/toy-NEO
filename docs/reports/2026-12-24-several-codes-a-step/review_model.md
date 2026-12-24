# Review of the model part of MDLARC_NEO_PROGRAM_CODES, 2026-12-24

Scope: the module, the loss, count, restart, evaluation precision, compile, resuming, decoding. Own checks, not the builder's. The tools and the launcher were not reviewed.

**Nothing here blocks a base run with 2 codes.** I found no defect in the change itself except one log figure that says too much (2). Two older weaknesses of the frozen tree matter for such runs: 1 (rearc only) and 3.

## Findings

### 1. Speculative decoding can write past its cache and abort the evaluation (in the frozen tree too; rearc only)
`src/evaluate.py` line 914 gives the split cache `token_limit + width` slots. A row that runs into the token limit has up to `token_limit - 2 + width` keys, and every further pass, made while other rows of the batch go on, writes `width` more from there. So up to `token_limit + 2 * width - 2` slots are needed.

- Seen: evaluating a full-size n = 2 network after 360 updates (limit 160, 32 rows a batch) aborted twice with `index out of bounds` on the device. The abort is no OutOfMemoryError, so `_generate_with_oom_splitting` does not catch it.
- Cause shown: with 4 more slots, set from outside, the same evaluation ran through, and 987 of 988 answers were the same as without speculation.
- Not from the slots: `evaluate.py` is the frozen file. The frozen commit step alone, with every draft accepted, reaches slot 935 of 934 at the default limit 930.
- When: a row that never ends (a loop of repeated tokens). In random runs of the arithmetic 44 % of such rows went over. A 30 by 30 answer has exactly 930 tokens and can do it only if drafts behind its end token are accepted.
- Who: base has `inference_speculative` false. rearc has it true. The two finished rearc logs that used it show no such error, so it is rare in a trained network. The checkpoint is saved before the evaluation, so only the evaluation is lost.

Fix: `decode_slots=token_limit + 2 * width`. It changes no answer.

### 2. `shared=a/b` in the log counts codes that the executor never reads twice (n > 1)
`src/neo_program.py` lines 221 to 226 add the slots of an iteration before asking whether a code is in use at two iterations or more. A code used by slot 1 of iteration 1 and by slot 2 of iteration 2 counts as shared. But the two write matrices turn it into two unrelated vectors (mean absolute cosine 0.04 at the start, 0.08 after 220 epochs of a small run).

- Made-up case: every code used by exactly these two places. The log says `shared=512/512`; (slot, code) pairs in use at two iterations: 0 of 1024.
- Small trained run: 64 of 64 by the log's rule, 97 of 111 pairs.
- So the figure goes up with n by itself and must not be compared with the `shared` of a run with one code. It is the figure closest to the question whether codes are shared. The text of `report` says that slots are added, the log line does not.

Fix: add the count by slot, for n > 1 only: in use = `in_use` of `counts` by (iteration, slot), then how many (slot, code) pairs stand at two iterations or more.

### 3. Evaluation in 16 bits exchanges some codes, and twice as many programs are hit with n = 2 (older than the slots)
The program itself stays in 32 bits (checked, equal to the checkpoint). But the end states it reads come from 16-bit weights, and a trained network's vectors differ little from their mean, so rounding is enough to pick another code.

Programs with at least one code other than in training's form (32-bit weights, autocast, packed):

| network | n | programs changed |
|---|---|---|
| small, 220 epochs | 1 | 2.5 % |
| small, 220 epochs | 2 | 5.1 % |
| full size, finished run neo_on_arc_base_spliced_s42 | 1 | 14.7 % (last iteration alone 5.9 %) |
| full size, 360 updates only | 2 | 7.5 % |

At the full-size rate for one code (2.7 % a place on average), 12 places would give about 28 %. That is reckoned, not measured. Even two 16-bit forms (padded and packed) disagree in 13.7 % of the programs of the finished run. The harm looks small: 952 of 988 of its answers were token for token the same as in training's form. Its effect on the score was not measured.

Fix, if wanted: run the pairs' pass of the evaluation with 32-bit weights under autocast. Do it for one code as well, or runs with 1 and 2 codes are no longer compared alike. At least: compare the score both ways once on a finished run.

## What was checked and is right

- **Module**, against a loop over pairs, iterations, slots and codes in 64 bits, n = 1 to 4, codes and vectors: outputs, loss and codes within 7e-7, every gradient (states too) within 3e-7 relative. Second write matrix 0 gives the one-code program exactly. Exchanging the slots everywhere changes nothing.
- **count** by hand over 7 batches, also with accumulation: table by place, shares and means right, shares add up to 1.
- **restart**: vectors of all places are drawn in proportion to the squared distance (4,000 draws, off by what chance gives), none twice, only codes under the threshold move.
- **Loss** in the whole model: output + 0.3 mtp + 0.3 exit + codebook loss, each once.
- **One code** against the frozen tree, own training of 6 epochs with spliced programs and dropout: 192 tensors of model, optimizer and random state identical, log identical.
- **Resuming**, small network, dropout on, codes being moved, 3 + 3 epochs against 6: identical to the last bit for n = 2, n = 3, vectors n = 2, and n = 2 with spliced 0.5. Only the CPU random state differs, with one code too, and nothing in the result depends on it. This holds with deterministic operations. Without them two equal runs already part, because the GPU adds up the codes' gradient in changing order (1e-8 at first, with one code too), so do not expect two runs of one seed to be equal.
- **Compile**, scopes model and blocks, 24 batches of 1 to 15 pairs, with codes, means and weights changed after each: the compiled graph always uses the present ones; loss within 0.3 % and gradients within 1.3 % of the plain form, as with one code. Graphs and breaks are as many as with one code (21 and 14; 6 and 0).
- **Decoding**, small network trained to clear answers, 696 questions: token by token against one pass in 16 bits, 11 of 9,519 tokens differ, all within 0.03 of a tie. Padded and packed form choose the same codes in all 2,728 programs. Speculative, and without CUDA graphs: all 696 the same.
- **Full size**, base setting, 512 codes of 32, n = 2, spliced 0.33, real data without the largest 30 % of the tasks, 2 sequences a batch: 360 updates, two moves, checkpoints, resuming and greedy evaluation ran; everything finite.
- **Checkpoints** with another n are refused both ways. The finished one-code run loads as before with n = 1.

## Not checked

Long training at full size, the full batch of 32 (45 GiB), a rearc launch, output rules with n > 1, several GPUs.

GPU 1 only. One full-size attempt reached 11.1 GiB in all, over the 10 GiB allowed, before it stopped at my own cap (9.5 GiB of tensors); it was repeated with smaller batches at under 5 GiB. My scripts and small runs lay outside this folder and were removed, as was a `__pycache__` that my runs had left in `mdlARC_neo_slots/src`. No source file was changed.
