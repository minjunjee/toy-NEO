# Review of the chain around the slots: launcher, environment, format, tools, cost. 2026-12-24

Nothing found that has to stop a launch. Three small defects, all outside the network. No file of the slots folder, the repository or the frozen tree was changed; this file is the only one left behind.

## Defects

1. **`mdl_one_code.py` reads a run with n > 1 without a word about slots.** It was committed at 08:08, after NOTES.md, which does not name it. It is the tool of section 13 of the design (does one code decide the operation?). On the run with n = 3 below, `mdlarc_neo_one_code_measure.sh` ended with exit 0 and reported "place 1" to "place 18". Place 7 is slot 1 of iteration 3, which nothing in the result says. The whole of an iteration is never exchanged, only one code, or two neighbours if they are equal; those two can lie in different iterations. The single swaps themselves are right. Fix: name the places t.k as `mdl_programs.about` does and add whole iterations to `place_sets`, or refuse `net.slots > 1` until then.
2. **A switch left over in the shell passes the guards of the launcher.** With `MDLARC_NEO_PROGRAM_CODES=2` in the environment (`env.sh` exports it) and PROGRAM_CODES unset, a run called `rev_leak_s42` was set up with 2 codes an iteration, and the last line of the launcher does not show it. The environment file does. Older switches have the same gap. Fix: `unset ${!MDLARC_NEO_@}` before the exports. The builder's own `chain.sh` starts the launcher from such a shell, so it did not show that the launcher itself hands n over; the launch below did.
3. **The last line of the launcher contradicts itself**: "512 entries of 32 dimensions, 1 a step; .. codes an iteration 3". Say "programs a pair" for the seventh argument, or leave it out when it is 1.

## What was run

| what | result |
|---|---|
| `tools.patch` on today's repository (HEAD 39141d6), `slots.patch` on the frozen tree | both apply and give `tools/` and the tree |
| whole launch in a sandbox, tree put there by a plain `cp -r`, empty environment (`env -i`), n = 3, spliced 0.33, width 96, 2 epochs, 2 views | data, preflight, training, decoding, submission file; environment file has PROGRAM_CODES 3 and SPLICED 0.33; format ends in `_program_codes512x32_slots3` |
| launcher with n = 2 and 3 together with SPLICED_PLACE=off, and with OUTPUT_RULES=0.25 (not in `launcher_guards.sh`) | taken, environment files right; not trained |
| real size (width 384), n = 3, spliced 0.33, batch 4 times 16, one whole epoch through the launcher | ends normally, losses finite, log line complete |
| reading of the n = 3 run (`mdl_programs.py read`) worked out again from the weights in 64 bits | 8,118 codes the same; what the executor reads within 1.6e-6 |
| `steps` and `compare` on it, counted again | same: slots told inside a step, told by iteration 1, use by slot. Told by the code before differs by 0.1 in 3 of 15 because the tool, old and new alike, counts a code never seen in the fit as code 0 |
| `slots_use_check.py`, n = 3 | 74 rounds under 38 conditions right |
| `slots_primitives_check.py`, n = 3 | 9,248 programs right |
| program and primitives wrappers on that run, unchanged apart from paths (fewer tasks and views) | read the environment file, exit 0 |
| operation wrapper (`mdl_operation_use.py`) on that run | stops with an error, as NOTES.md says |

Old runs, repository's tools against the changed ones, runs the builder had not used:

| tool | runs | result |
|---|---|---|
| `mdl_programs.py` steps, parts, compare, ranked | each, all6, k128, one, base s43 | files and screen output the same, byte for byte |
| `mdl_program_use.py` | all6, each (40 tasks) | every figure the same |
| `mdl_primitives.py` | all6, each, spliced_off | every figure and all 5,874 single answers the same |
| `mdl_one_code.py` on the changed `mdl_primitives.py` | spliced_off | every figure the same |

## Memory and time at the real size

Batch 32 was not run: it needs about 51 GiB and the rule allows 10. The figures of today are from the logs of the finished runs, the difference was measured.

| | today | n = 3 more | from |
|---|---|---|---|
| peak of a training step, 4 sequences, 2,900 / 5,800 / 7,900 tokens | 1,985 / 3,792 / 5,247 MiB | 0.04 to 0.05 MiB | measured, compiled, 60 turns |
| time of these steps | 1 | 1.002 / 0.996 / 1.007, middle half within 0.98 to 1.03 | the same; the GPU was shared |
| the program alone, 220 pairs, there and back | 2.3 ms, 13.6 MiB | 0.6 ms, 1.8 MiB | measured, uncompiled, fastest turn |
| training, batch 32 | 50.3 to 50.5 GiB; 206 ms a batch at best | below 0.02 GiB; about 0.3 % | reasoned |
| training, 330 epochs | 3.5 to 5.5 h, by what else runs | a minute or so | logs, reasoned |
| decoding, 80 views | 53.5 GiB, 15 to 25 minutes | nothing: the program is written once, before the first token, and what is handed over has the same shape | logs, code read |

- So the launcher's 57 GiB is still right for n > 1. At 09:12 GPUs 0 to 3 had 18, 30, 44 and 20 GiB free, so a launch would be refused now.
- With batch 4 the trainer peaked at 10.3 GiB, because it puts long sequences together. The 4.1 GiB of NOTES.md is for sequences of about 1,450 tokens.
- `mdl_program_use.py` asks 46 rounds for n = 1, 90 for n = 2, 113 for n = 3.

## Not checked

n > 1 at batch 32, decoding with the large network at n > 1, a run with n > 1 that has learnt something (every answer of the small one is wrong, so the shares of right answers in the tools were only seen as 0), the launcher's rearc branch with n > 1, several GPUs.

## Two slips of mine

The real size epoch reached 10.3 GiB (10.8 reserved), a little over the 10 GiB allowed; the same epoch for n = 1 was stopped for that reason and replaced by the smaller measurement above. For about a minute my working folder lay beside `slots/` instead of in it. It is deleted, and none of my processes is left.
