# MANY and FEW under attack

Work from 02:18 to 02:43 KST, 26 December 2026. **[m]** measured or run by me, **[c]** counted by me, **[r]** read in code, a log or a report, **[g]** guess.
"Finished runs" are `neo_on_arc_base_spliced_off_bank_all6_s42` and `_s43`. "Up to turns and colours": equal after one of 8 turns and one renaming of the colours, which is what the training does to every question.

## Verdict

1. **Data and code hold. MANY can be started as built.** No test of an evaluation task is in the pool, and of the demonstrations only trivial pairs of two tasks; the ordinary batches are those of the finished run, checked inside real trainings.
2. **The marks do not hold as they are.** PART SHARE passes a model that only splits off the colour, and moves by as much inside one finished run as the limit asks for. Repaired: `fixed/decide.py`.
3. **Start MANY alone, not both.** Every likely outcome of MANY settles the next step without FEW. FEW is needed only if MANY passes.

> **Example, real tasks.** `barc06911` draws grey crosses round green cells. Four codes from another task, `barc09387`, make it draw blue crosses [r, MARKS.md]. That is a shared colour. "Erase the smallest thing" and "paint the smallest thing maroon" have no code in common that says "the smallest" [r]. A model that gets better at the first and never learns the second scores 64 on PART SHARE (pass: 45) and 50 on PART EXCHANGE (pass: 30) [c]. Only the side condition "which and what is done: 10 or more" stops it, and MARKS.md then calls it "undecided" and asks for a second seed of both runs, about 15 to 23 more card hours.

## 1. Leaks

| question | result |
|---|---|
| Test pairs of the 400 evaluation tasks in MANY or FEW, up to turns and colours | **0** [c, own keys, all 979,886 pairs] |
| The same, each grid with a renaming of its own (stronger than the training) | 2 tasks of MANY; one is not a trivial pair: `h012042` meets `fc754716` (a frame round a grid) |
| Demonstrations of evaluation tasks | 2 evaluation tasks, 9 tasks of MANY, all trivial pairs (one colour, or under 20 cells) |
| Input and output exchanged | 0 tests |
| Seeds the pool was written from | 160 ARC training tasks and 15 names that are no ARC task (ten looked at, library functions); **no evaluation task** |
| Lists | do not overlap; FEW is inside MANY; the 2,721 never-trained tasks are the ones the marks use |
| Same program but for names and colours, held-out task against MANY | 0 of 2,721 and 3 of 9,278 |
| The same with numbers ignored too | 24 (0.9%) and 49 (0.5%); FEW 0 and 1. Control: among the tasks thrown out as near copies the same search finds 329 and 495 |

**One hole.** The marks' list of 428 tasks to leave out was made with exact equality. Up to turns and colours it is **1,493 tasks of MANY and 12 of FEW** that hold a pair the marks show or ask. They touch 427 of the 2,400 squares (18%) and 368 of the 2,721 never-trained tasks. FEW touches 9 squares and 15 tasks, so this favours MANY.

```
never-trained barc00284 (h000290)      s086321 in MANY, not on the list of 428
. . . . . . 5  ->  . . . . . . .       . . . . . . 7  ->  . . . . . . .
. . 6 6 . . .      . . 5 5 . . .       . . 3 3 . . .      . . 7 7 . . .
. . 6 6 6 6 .      . . 5 5 5 5 .       . . 3 3 3 3 .      . . 7 7 7 7 .
```

**Do not drop the 428 from the pool.** The launcher asks for 100,000 tasks in many.txt and exactly 1,000 in few.txt and would refuse 99,721 and 998 [r]. `decide.py` leaves the squares and tasks out when the marks are counted, in all runs. That costs nothing: the finished runs give 12.3 and 15.7 instead of 12.1 and 15.8 [m]. The tasks left out are the easy ones (25% right against 13.5%).

Same *rule*, other grids stays as DATA.md says: most never-trained tasks have their rule in MANY. A higher "never-trained tasks right" shows more rules met and nothing about sharing.

## 2. Do the arms differ in anything else?

- **Against the finished run** [m]: three trainings through `launch_run.py` with a tiny network, 3 epochs each: finished run's own folder, MANY, FEW. A fingerprint of every batch as the training loop got it: 510 ordinary batches, 0 different; 255 learning rates, 0 different. (330 epochs were compared outside a training by the builder; I read that test and it is sound.)
- **MANY against FEW over all 330 epochs** [c]: 1,320,000 questions each, 47 or 48 an update, same numbers of shown pairs and turns. FEW has 1.07% more tokens and 1.39% more answer tokens. In 12 properties (size, colours, plain operations, seeds ..) FEW lies inside what random draws from MANY give.

What does differ, and cannot be repaired here:

1. **Different pairs, not only different tasks: 979,886 against 9,758.** "Each time with other pairs" holds only for the first three comings. From the fourth on, the asked pair has always been seen before, as shown or asked: 78% of MANY's questions, 99.8% of FEW's [c]. The pool keeps 10 pairs a task, the raw rows have 30 (median). If MANY wins, "many tasks" and "many grids" are not told apart. I would not repack for it.
2. **FEW's questions will be learned by heart**, their gradient shrinks, and the ordinary tasks then get more of every step than in MANY [g]. About four in ten BARC tasks have no findable rule [r]; FEW can only memorise those. So compare MANY with the finished runs too, not only with FEW.
3. Dropout differs from the finished run, because the extra questions use up random numbers. Harmless.

## 3. The code

| claim | checked |
|---|---|
| Stop and go on gives the same questions | stopped in epoch 3 by its pid, gone on from the checkpoint of epoch 2: 340 batches and parts, 0 different; loss 0.6645 against 0.6612, the known dropout difference [m] |
| Memory | tiny network: peak 8.35 GiB with, 8.34 without the extra questions [m]. **Full size not measured** (9 GiB limit) |
| Switched off = original | read: every added line sits behind the switch |
| Marks run on such a checkpoint | yes, `marks.py` read the tiny MANY run to its end in 53 s [m] |
| Seed 43 | the finished runs of seeds 42 and 43 differ in seed and name only [c], and the launcher sets just those [r] |
| Refusals of the launcher | **read only, not tried**: the permission check of my session blocked the command, because one call could have started a real training had its refusal failed |

**Time.** The finished runs needed 4.5 and 7.1 hours of training as it really went, with neighbours on the card [r]. Times 1.63 (the builder's figure, worked out from tokens): **7.3 to 11.6 hours a run, 15 to 23 card hours for both.** "About 15" is the lower end.

I found no bug in `build/tree` and changed nothing there.

## 4. The marks

Made-up programs with known sharing on the real squares, 35% slips in reading [c, `planted.py`]:

| programs | PART SHARE (pass 45) | on "colour" / "what is done" squares | PART EXCHANGE (pass 30) | colour / which and where / which / done |
|---|---|---|---|---|
| private name for a task; name for a whole rule | 0 | 0 / 0 | 0 | 0 / 0 / 0 / 0 |
| **colour apart, all the rest one name** | **63** | 100 / 27 | **42** | 84 / 86 / 0 / 0 |
| a code for every part | 100 | 99 / 100 | 83 | 83 / 83 / 83 / 83 |
| a code for every part, at other places in every rule | 16 | 17 / 14 | 0 | 0 / 0 / 0 / 0 |

- **Private names cannot pass.** That claim holds.
- **Sharing at changing places would fail both.** In NEO every place has a writing matrix of its own, so a code at another place does something else, and this is fair here. It would not be fair for a model that carries out its codes one after another.

The finished runs at every kept epoch, seeds 42 / 43, clean squares [m, eight new measurements]:

| epoch | 50 | 100 | 150 | 200 | 250 | 330 | seeds apart (rms) |
|---|---|---|---|---|---|---|---|
| PART EXCHANGE | 6.8 / 3.5 | 6.4 / 5.7 | 6.0 / 9.4 | 6.8 / 12.4 | 9.0 / 10.1 | 12.3 / 15.7 | 3.3 |
| its colour part | 8 / 8 | 20 / 16 | 18 / 30 | 24 / 33 | 28 / 31 | 43 / 45 | 6.6 |
| "which" and "done" | 2.7 / 2.0 | 0.0 / 1.5 | 0.0 / 0.5 | 0.0 / 1.1 | 1.4 / 0.6 | 0.3 / 1.6 | 1.0 |
| **SAME THINGS** (new) | 2.4 / 2.6 | 0.9 / 1.4 | 0.9 / 0.9 | 1.1 / 1.1 | 1.1 / 0.7 | 2.3 / 1.8 | **0.4** |
| PART SHARE | 35 / 34 | 31 / 27 | 30 / 28 | 31 / 31 | 33 / 31 | 32 / 32 | 1.9 |

- **PART SHARE is no mark.** It is highest at epoch 50, when the runs can do least. Its swing of 5 to 7 points inside one run is as large as the "7 above FEW" it asks for.
- **PART EXCHANGE grows with training alone**: +4.8 and +8.9 from epoch 150 to 330 on common squares, same tasks. Two seeds lay 8.7 apart at epoch 200. "5 above FEW" is inside this, "10 above" is about two seed distances.
- **What cannot be reached by luck, colour or training time** is "which" and "what is done": 0 to 2.7 in all 12 readings.

**Repaired rule, set before MANY exists** (`fixed/decide.py`; its five verdicts tested on planted results):

- SAME THINGS: two tasks that take the same things and do something else with them; codes in common, in % of what two demonstrations of one task have. A colour of its own gives 0. One place of six that names the things gives about 17.
- **Passes**: "which" and "done" 10 or more on average, SAME THINGS 10 or more, exchange 30 or more and 10 or more above FEW.
- **Fails**: exchange 20 or less, or "which and done" under 5 with SAME THINGS 5 or less. Only colour and place moved: a failure with a name, no second seed.
- PART SHARE is printed and decides nothing.

```
cd .../many_tasks/measure && ./marks.sh <run> <1 or 2>         # as before
/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B ../attack/fixed/decide.py out/marks-<FEW>.pkl out/marks-<MANY>.pkl [finished runs]
```

Before FEW exists, give a finished run in its place. How large a pass must be stays a choice.

## 5. Is it worth the hours?

| MANY ends with | next step | does FEW change it? |
|---|---|---|
| only colour, or nothing (most likely; I give a pass 10 to 15% [g]) | stop adding tasks; codes carried out one after another | no |
| shared "which" and "done" | FEW, then second seeds, then the best setting | **yes** |
| score 4 or more above 56.5 (seed luck is 1.7 [r]) | BARC in the best setting, reported as outside data | no |
| never-trained tasks up, sharing flat | same as the first line; it has met more rules | no |

- **MANY alone: 7 to 12 card hours in place of 15 to 23.** Worth one run, because it also answers what 100,000 outside tasks do to the score of NEO, which nobody has measured.
- **No look at epoch 50 or 100 decides it.** The colour is the only part that ever came to be shared. It had 19% of its final value at epoch 50, 46 and 35% at 100, 42 and 66% at 150 (seeds 42 and 43).
- **A look at epoch 150 can stop it** (2.5 minutes, 45% of the hours): a part that ends at 10 should be at 4 or more by then. If "which and done" and SAME THINGS are both under 3, sharing has failed; go on only for the score. This leans on one part in two seeds, so it can stop a run that would have turned late [g].

## Not checked, failures

- Full-size time and memory. The refusals of the launcher (blocked, see 3). The full 330 epochs of ordinary batches inside a real training: I did 3.
- Whether the real ceiling of SAME THINGS is near 17 for one place: worked out, not seen in any trained model. No model that shares parts exists to test the marks on.
- Synthetic tasks with the rule of an evaluation task and other grids: not searched for.
- The literature report was read, not checked.
- My first three short trainings stopped at once through a wrong setting of mine (no GPU time to speak of). My first `planted.py` drew reading slips anew for every reading, which wrongly made perfect sharing fail; corrected before use.
- GPU: about 33 minutes on GPU 1 and 2, under the locks, at most 9 GiB. Nothing was written to /data, the repository or another agent's folder. Only my own test training was stopped.

Files: `leak.py`, `leak2.py`, `seeds.py`, `same_program.py`, `squares_met.py`, `arms.py`, `alike.py`, `real_make.sh`, `real_go.sh`, `real_compare.py`, `resume.py`, `planted.py`, `clean.py`, `noise.py`; results in `out/` and `marks/out/`; repairs in `fixed/` (`decide.py`, `test_decide.py`, `met_by_the_pools.json`).
