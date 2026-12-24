# The next pressure to train on ARC (24 December 2026)

[M] measured by me today. [R] read in the project's files or in this round's other folders. [G] guess.

**Turn**: one of 7 rotations and flips. **Exchange**: two colours swapped. **The four turns**: the two quarter turns and the two diagonal flips.
**Alone**: the demonstrations show only the operation, and only the operation is asked. **Joined**: a task's rule, then the operation.
**Never met**: a task and an operation that no training sequence had together. **Side by side**: the task's pairs and the operation's pairs each hand over all six codes (`SPLICED_PLACE=off`).

## 1. The pressure

**Master the operation alone first. Join it to tasks only after that.**

It has two parts. In the small world neither works without the other (section 2):
1. **Practice.** One short extra sequence for every ordinary one. It shows one operation alone on small grids.
2. **Order.** For the first 100 of 330 epochs, every changed sequence is an operation alone. After that they are the same mix as in the finished controls.

Everything else stays: network, codebook, losses on codes (none new), side by side form, 33% changed sequences.

**Why this one.** In both finished controls exchanges carry to tasks that never met them, and so do the flips with a program of their own. The four turns do not, and they nearly share one program [M, from the runs' own answers]:

| never met, fixed codes, whole answer right | seed 42 | seed 43 | another operation's codes |
|---|---|---|---|
| exchanges | 61.5 | 51.8 | 0.0 / 0.0 |
| left-right and up-down flip | 45.2 | 46.0 | 0.0 / 0.0 |
| half turn | 13.7 | 18.0 | 0.9 / 0.0 |
| **the four turns** | **4.3** [1.9, 7.0] | **3.8** [1.9, 5.9] | 2.3 / 1.6 |

By my count a control shows each turn alone about 2,200 times by epoch 100. This run shows it about 48,000 times.

**What it will not do.** It does not take ARC's own rules apart, and I do not expect a clearly higher score [G]. See section 7.

## 2. Evidence from the small world [M]

160 tasks with 4 fixed pairs each, side by side, 10,000 updates. Never met, fixed codes, whole answer right. One number a seed.

| data | joined from | turns | exchanges |
|---|---|---|---|
| as in the finished controls | start | 0.3, 0.5 | 86, 91 |
| + practice, no order | start | 0.4, 0.7 | 95, 93 |
| order, no practice | 20% | 0.9 | 93 |
| both | 20% | 15.3, 0.5 | 89, 89 |
| both | 30% | 98.5 | 99 |
| both, joined once mastered | 21, 73, 82% | 80.6, 10.4, 1.3 | 95, 53, 26 |
| **both, twice the practice, joined once mastered** | 14, 18, 15, 38% | **96.9, 100, 99.9, 20.6** | 99, 100, 99, 81 |

One thing separates all 22 runs: were the turns mastered alone at a quarter of the run?
- 88% or more right alone by then: never met turns 44 to 100, in 9 of 9 runs.
- 37% or less by then: 0.3 to 21, in 13 of 13 runs. If joining began before mastery, the joined pairs themselves were stored (met up to 100, never met about 15 or less). If it waited for a late mastery, too little time was left.
- Twice the practice brought mastery forward in the two slow seeds, from 73 to 18% and from 82 to 38% of the run. So the ARC run uses one practice sequence for every ordinary one, not a half.

The judge's version (only joined questions that hide the rule, half of all sequences) gives 43.7, 99.2, 98.4 and 5.3. It follows the same split. So its other data is not needed, and leaving it out keeps the finished controls exact.

Weak points: I arrived at the recipe and at this split after seeing these runs. The recipe itself fails in 1 of 4 seeds, and the gate is there to stop such a run. Tasks here are random maps, not ARC rules. In the small world joining waits for mastery; on ARC it starts at a fixed epoch and the gate checks it.

## 3. The run

| | |
|---|---|
| name | `neo_on_arc_base_spliced_off_practice_s42` |
| setting | base, 330 epochs, seed 42, NEO that reads one code an iteration |
| switches | `SPLICED=0.33 SPLICED_PLACE=off SPLICED_FROM=100 PRACTICE=1 PRACTICE_WEIGHT=4` |
| control | `neo_on_arc_base_spliced_off_s42` and `_s43`, both finished. From epoch 100 on, the ordinary sequences are the same token for token [M, epochs 100 and 200] |
| cost | about 4 and a half hours on a GPU of its own [G]: 5% more tokens before epoch 100, 18% after [M] |
| memory | the largest batch I saw is 12% above the control's in the same epoch [M]; the control reserved 49 to 51 GiB [R]. Ask for 62 GiB free [G] |

Second seed (43) only if seed 42 passes or lands in the middle (section 5).

## 4. The change to the code

New copy `mdlARC_neo_practice` of `mdlARC_neo_spliced`. Patch: `scripts/arc/external/mdlarc_neo_practice.patch` (84 lines in, 13 out). Apply it with `patch -p1` in the new copy. No new parameter.

| file | function | change |
|---|---|---|
| `src/common.py` | switches at the top | `PRACTICE`, `PRACTICE_WEIGHT`, `SPLICED_FROM`, `SPLICED_KINDS` (this run leaves the last at its default, 3,3,2) |
| `src/common.py` | the call of `spliced(...)` where a training sequence is made | passes on whether this visit is before `SPLICED_FROM` |
| `src/common.py` | `collate_examples` | adds the practice sequences to the batch and marks their tokens as `practice` |
| `src/spliced_programs.py` | new `practised(dataset, seed)` | 2 pairs shown, 1 asked, grids of at most 64 cells and at least 3 colours, turns and exchanges half and half. Each pair alone tells the operation. An operation that a task keeps back is not practised on that task's grids |
| `src/spliced_programs.py` | `spliced`, `recorded` | `only_alone`; the checkpoint records the new switches |
| `src/tinytransformer.py` | loss of the packed forward pass | ordinary loss and token count without practice; plus 4 times the summed practice loss over the ordinary token count |
| `src/build.py` | `build_model_and_data` | two printed lines |

Launcher `scripts/arc/external/mdlarc_neo_program_run.sh`: add the four names to both `for V in ...` lists, and raise the memory it asks for.

**Checked [M]:** with the new switches off, epoch 7 is token for token the frozen copy's. With this run's switches: 5,445 practice sequences an epoch, all 7 turns, all 45 exchanges, none ambiguous, none on a grid that belongs only to tasks which keep the operation back; nothing joined in epoch 99, 931 joined in epoch 100. On a tiny network the ordinary loss is unchanged by practice beside it, and the gradient reaches the codebook.
**Not checked:** training on a GPU, resuming, the launcher, the real memory peak.
The patch and the measuring tools of section 5 are in the repository.

**Repaired on 25 December, 00:36 KST, before the run.** The patch as first written added the practice loss to the loss of the forward pass only. The trainer builds the loss again from its parts, because the weight of the loss on later tokens fades, and would have dropped the practice loss without a word: the run would have been the control. The training check (`mdlarc_neo_program_train_check.py`) failed on it. Now the forward pass returns `practice_loss`, the trainer adds it, and the check asks for it. It passes, with resuming.

## 5. Pass mark and stop rule, fixed now

**Stop early** if the loss is not finite, or if fewer than 100 codes are used evenly at epoch 10.

**Gate at epoch 100**, on `tiny.epoch100.pt`, about a minute: `scripts/arc/practice/gate.py <run> <checkpoint>`. Each turn is shown once and asked on 60 unseen grids of other tasks.

| right alone | control 42, epoch 100 / 330 | control 43, epoch 100 / 330 | mark at epoch 100 |
|---|---|---|---|
| the four turns | 0.0 / 12.1 | 0.4 / 13.8 | **70 or more** |
| turns whose commonest program no other turn has | 5 / 4 of 7 | 5 / 4 of 7 | **7 of 7** |

Miss either one: **stop the run.** In the small world no run recovered from joining before mastery, and joining later left too little time.

**At epoch 330**, with `mdlarc_neo_primitives_measure.sh` and then `scripts/arc/practice/by_turn.py`, never met strictly, all six fixed codes beside the task's:

| | mark | controls |
|---|---|---|
| 1. the four turns | **pass 30 or more, fail under 15**, between: undecided | 4.3, 3.8 |
| 2. another operation's codes, the four turns | 5 or less | 2.3, 1.6 |
| 3. exchanges | 40 or more | 61.5, 51.8 |
| 4. score on the 400 evaluation tasks | 49.6 or more; "higher" only from 56.6 and only with a second seed | 52.50, 53.75 |

30 is two thirds of what the two flips with programs of their own reach. I do not use the pooled number for all turns: at 40 for the four it would still show only about 36.
Chances [G]: gate 3 in 4. Mark 1, once past the gate, 1 in 2.

## 6. How to read each outcome

| outcome | meaning | next |
|---|---|---|
| gate missed | much practice does not give the four turns programs of their own on ARC. The executor can use distinct codes (section 8), so the suspect is how the programmer writes and picks a code | one try with another way of picking codes, not with more data |
| gate passed, mark 1 passed | the pressure was missing, the network was not the limit for operations | seed 43. Then the same order for parts of real rules (section 7) |
| gate passed, never met under 15, met 30 or more | joined pairs are stored | more tasks for each operation, new grids |
| gate passed, never met and met both under 15 | one pass cannot do a rule and then one of these turns | write the grid between operations. **The claim is then wrong for the one-pass form** |
| mark 1 passed, exchanges under 40 or score under 49.6 | practice takes room from the rest | half the practice after epoch 100 |
| between 15 and 30 | not decided | seed 43, then judge the mean by the same marks |

If it passes, one more run says which part did it: the same switches with `PRACTICE=0`.

## 7. What this pressure leaves open

- **ARC's own rules stay whole.** Changing only the last step's code gave the changed answer in 3 of 36 and 0 of 37 questions on the controls [R]. No pressure tried in this round does better than 9% in a small world [R].
- The pressure for that is parts of real rules that return with many partners. `docs/decisions.md` (22:32 KST today) records that you allowed this data, analysis first [R]. It serves your goal more directly than this run. This run costs one GPU for an evening and tests the order that data would need too: practise a part alone until mastered, then join it. If only one GPU is free and that data is ready, take that data first [G].
- The queued run with 22 practised operations (`..._bank_all6_s42`) leaves out turns and exchanges on purpose and uses the model without an order of codes [R]. It does not answer this question.

## 8. "Not a limit of the architecture": what it rests on

**For it**
- Same network, same size, base setting, only the data differs: never met exchanges 61.5 and 51.8 with operations shown alone, 8.4 without [R].
- With a distinct first code GIVEN to each turn, the trained network did all seven turns alone in 71 to 77% of unseen grids after 1,200 steps. Joined to a task it had never met, 28.2%; another turn's code 0.0% [R, 32 small tasks, one seed]. So the executor can tell the four apart, and it can do a rule and a turn in one pass, at least sometimes.
- In the small world the same network goes from under 1 to 97 to 100 on never met turns, in 3 of 4 seeds, when only the data and its order change [M].

**Against it**
- Rules that name two or more colours, best setting, same data: NEO 34%, one free vector 63%, without NEO 77% [R]. More pressure of this kind does not address that. The suspects are the codebook and reading one code an iteration.

So the claim is **supported for operations, open for the four turns on ARC, and doubtful for rules that need several values at once.**

**What would show it wrong**
1. The gate is missed although given codes work: this points at the way codes are written and picked. One missed run is a strong hint, not a proof.
2. The four turns are right alone, but joined stay under 15% even for pairs that met: one pass is a limit.
3. `neo_on_arc_base_spliced_off_vectors_s42` (same data, no codebook, training now) carries the four turns at 30% or more while NEO with this pressure stays under 15: the codebook is a limit.
4. `neo_on_arc_rearc_all6_s42` (all six codes in every iteration, training now) reaches 48.9% or more on the colour rules, 15 points above NEO: reading one code an iteration is a limit. That mark is the project's own [R].
