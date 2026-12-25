# A colour beside every code: the repaired long run

25 December 2026, finished at 23:46 KST. **[m]** measured by me, **[c]** counted by me from logs or files, **[r]** read in a colleague's report, **[g]** guessed. Brackets are 95% intervals over tasks.
Training tasks and new grids of them only. Finished evaluation scores appear in mark 9 and under "What to expect of the score"; they chose nothing.

## Verdict

**Ready to start as soon as a card has 57 GiB free.** None has now (54 GiB on card 2, 52 on card 1, 18 on card 0, 9 on card 3, at 23:45 KST).

- The run begins at epoch 100 of the finished run `neo_on_arc_rearc_s42`, and what all demonstration pairs have in common is taken off before a place asks for its colour. Everything else is as before. It takes about 6.4 hours.
- What it will most likely show: a colour that has moved from the codes to a place of its own.
- What it will most likely not show: a better score. I expect 0 to 2 points **[g]**, and two runs on 400 tasks cannot tell 2 points from 0.

## What died, and why

Each of a program's six places holds a code and, beside it, one of the ten colours or "none". The long run `neo_on_arc_rearc_colour_carried_s42` named nothing at any place from epoch 5 on and was stopped in its 43rd epoch.

**One example.** Task 00d62c1b fills the holes of green rings with yellow. Task a5313dff fills closed black areas with blue. The place has to say yellow for the first and blue for the second.

1. What the programmer hands on for a pair is almost the same for every pair: 0.98 of it is common to all **[r]**, 0.97 to 0.98 in my own count over 400 tasks **[m]**. For the yellow and the blue task the two vectors have a cosine of 0.985 **[m]**, epoch 40.
2. So the place asked the same question for both tasks. In a repeat of the first epochs every place named one fixed colour for 82 to 100% of all pairs, the right one in 4 to 16% of them, which is chance **[r]**.
3. A colour that is right one time in ten does not help the answer. Naming one costs a little (0.001), always in the same direction, and the optimizer turns small steady pushes into full steps. "None" won.
4. Then the ten colours had become one direction, exactly opposite to "none". The slope there is zero, and there was no way back **[r]**. At epoch 40 every place says "none" for all pairs of both tasks, and what place 6 asks for the two has a cosine of 1.000 **[m]**.

## What the repair does

Three small things in the part that names the colour, and another start:

| | what | why |
|---|---|---|
| 1 | the running mean of what all pairs hand on is taken off first | this is the repair. The codes always did so, the colour place did not |
| 2 | the mean of the ten colours is taken off them | the ten colours can no longer become one direction. That closed the way back in the dead run |
| 3 | every place has one vector of its own that does not depend on the pair | lets a place stay silent when it has nothing to say |
| start | epoch 100 of the finished run, as if that run had simply gone on | the part that writes answers can already use a named colour there, so the right one pays from the first update **[r]**. From nothing, 12 epochs were not enough **[r]** |

**The example again**, with the network of the short trial at epoch 115 **[m]**:

1. The demonstrations are read in a colouring where yellow is called 3 and blue is called 7. The two pairs hand on vectors with a cosine of 0.978. With the common part taken off it is 0.588, so place 6 can ask something else for each.
2. Place 6 gives 0.84 to colour 3 for the yellow pair and 0.83 to colour 7 for the blue one, and nothing to "none". It is right in all six pairs of the first task and all four of the second. Where yellow is called 7 it says 7.
3. New grids are asked in the ordinary colouring. The table says that 3 is called 4 there, so the named 3 becomes 4. Then 11 of 16 grids are right. Without the translation 0 of 16.
4. With red put in for yellow by hand, 10 of 16 answers are right with the holes in red. So the executor paints with the named colour.
5. It is not finished: in the first pair of both tasks the sixth code is 417 when the painted colour is called 3 and 505 when it is called 7. The code still says the colour as well, and with all places silenced 8 of 16 are still right.

The same task with the start but without the three pieces: every place names nothing, and 2 of 16 grids are right **[m]**.

**What the critic found and what I did**

| fault | now |
|---|---|
| "Names the right colour in 97%" holds only where the colour is new in the answer | the two kinds of pairs are reported apart, everywhere |
| The trials' "gain" of 2.6 points compared different epochs | no gain is claimed. Epoch 150 gives the first comparison at the same epoch, on the same 6,400 grids |
| The codes have not let go of the colour | watched at 150 and 200, with a consequence written down (below) |
| One limit would have stopped a good run | mean of three epochs, and only from epoch 105 on |
| A run that crashed could not go on | a script for it, `mdlarc_neo_go_on.sh`, tried |
| The reason given for piece 2 was wrong | kept, reason corrected in the code |

I also took three switches out of the tree that the trials had shown to be useless. Two new ones remain: `ARGUMENT_CENTRE=1` (pieces 1 to 3) and `ARGUMENT_START=<checkpoint>`. The second without the first is refused.

## What the model is told, and what not

Told, or given by us:

- There are ten colours, and a place can point at one of them or at none. Naming costs 0.001.
- In training only: how the demonstrations' colours are renamed for the question. A named colour is translated with that table, a code is not. That is what makes the colour leave the code.
- At the start all places are silent. We set that.

Not told:

- Which colour is right, for which rule, at which place, or how many places should speak. The marks know it from hand-written solutions; training never sees it.
- In evaluation: nothing. There is one colouring and no table.

To say beside every result: that code and colour are two things is given, not found. The first 100 epochs were learned without the place, so the codes begin with colours in them. A colour beside a code never counts as something two tasks share.

## Marks

Seed 42, finished run, 16 new grids for each of ARC's 400 training tasks (232 rules name no colour, 106 one, 62 two or more). Marks 1 to 9 and their limits are those of the first design, unchanged. 3b and 10 are new, with a reason each. Limits are guesses.

| mark | finished run without the place | the short trial, epoch 115 | pass from | fail under |
|---|---|---|---|---|
| 1. rules with two or more colours, right (%) | 32.0 [25, 40] | 15.6 | 47 | 39 |
| 2. rules without a colour, right (%) | 77.6 [73, 82] | 40.4 | 75 | 75 |
| 3. demonstrations read in one colouring, asked in another, as % of one colouring; one colour | 22.4 [16, 30] | 101 | 90 | 70 |
| 3b. the same, right (%). *New: the dead start has a share of 84% because it has forgotten these rules* | 16.5 [12, 22] | 46.9 | 68 | 50 |
| 4. two painted colours exchanged by hand: both come out exchanged (%); at most 16 tasks | not possible | 39.4 [10, 66] | 70 | 40 |
| 5a. rules without a colour, every place silent: still right (%) | not possible | 99.7 | 97 | 90 |
| 5b. the same with another rule's colours (%) | not possible | 84.0 | 90 | 70 |
| 6. codes that stay when only the painted colour changes (%) | 59.8 [58, 62] | 75.3 | 92 | 75 |
| 7. tasks written in parts of two other tasks | 9 | not measured | 20 | 13 |
| 8. A's program does A's rule on B's grids (%) | 4.6 [1, 10] | not measured | 30 | 10 |
| 9. score, 400 evaluation tasks | 67.50 | - | two seeds of each, 3 points and an interval above 0 | 64 is harm |
| 10. names the colour that is new in the answer (%), 82 tasks. *New: the place works there and hardly elsewhere* | not possible | 98.2 (chance 11) | 95 | 90 |

All **[r]** except mark 10 **[m]**. The trial had 15 epochs of its own, so its marks 1 and 2 are those of an unfinished network.

**The run without the place at the same epoch** is the comparison that counts before the end. It saw the same questions in the same order. On the same 6,400 grids, right in %:

| epoch | all rules | no colour | one colour | two or more | one colour, asked in another colouring (3b) | codes that stay (6) | told apart |
|---|---|---|---|---|---|---|---|
| 100 | 33.9 | 34.8 | 44.8 | 12.2 | 10.1 | 55.9 | 424 |
| 150 | 39.6 | 42.8 | 47.2 | 14.5 | 9.9 | 58.4 | 431 |
| 200 | 44.4 | 47.2 | 54.2 | 17.3 | 13.7 | 56.6 | 435 |
| 250 | 46.0 | 49.5 | 54.8 | 17.6 | 11.6 | 61.6 | 404 |
| 300 | 59.2 | 64.9 | 64.3 | 29.1 | 14.2 | 60.5 | 402 |
| 330 | 69.4 | 77.6 | 73.3 | 32.0 | 16.5 | 59.8 | 378 |

Rows 200 to 300 **[m]**, the others **[r]**. How much is chance: a second healthy run (`neo_on_arc_rearc_s43`) differs from this one at epoch 150 by -0.4 points over all rules [-2.3, 1.6], by 0.3 where no colour is named, -0.8 with one and -2.2 with two or more; at epoch 100 by up to 4.4 with one colour **[m]**. So under about 3 points over all rules, and 5 in one group, nothing is shown.
The second trial at epoch 108 and the first at 115 have no partner at their own epoch, so I compare nothing there.

**Mark 6 alone proves nothing.** The dead run keeps 85% of its codes and the dead start 78%, because their codes have forgotten the colour and nothing else says it **[m]**. It counts only together with 3b and 10.

At the end the same comparison is printed grid by grid with an interval, and the score also for the 107 evaluation tasks whose demonstrations all show an output colour that no input shows. If the score rises but not there, the colour place is not the reason.

## Looks during training

`watch.sh` does all of them by itself and only reads (commands below). The learning rate stays full until epoch 264, so what died in the first run could die until then.

| when | what | the two healthy trials | look closer if | **stop if** |
|---|---|---|---|---|
| 3 minutes after the start | the log's lines on the start | see "Start" | anything else stands there | an error |
| every epoch, log | place 6: share of "none"; two pairs of a task name the same | .70; .72 | above .85, or under .55, two epochs running | |
| every epoch from 105, log | whole answers less the finished run's, mean of three epochs | -0.6 to +0.2 | under -1.5 | **under -4** |
| 110, 120, ... 150, then every 20 | names the colour that is new in the answer | 98 to 99% | under 90 | **under 50 in two looks running** |
| the same | one new colour, demonstrations in another recolouring, right | 42 to 48% | under 35 | |
| the same | ordinary colouring, places silenced, of those right before | 15 to 55% | above 60: the colour is back in the codes | |
| the same | codes that can be told apart | 395 to 418 | under 300 | |
| 150 | mark 3b | 46.9% at 115 | under 40 | **under 30** |
| 150 | rules without a colour, less the finished run at 150 (42.8%), same grids | | under -3 | **under -8** |
| 200 | codes that stay when only the painted colour changes | 65, 73, 75% at 105, 110, 115 | under 85 | does not stop the run, see below |

"Look closer" means `example.py` (the example above, on this run) and the next look ten epochs later; one value alone decides nothing. Nothing stops the run by itself: the launcher prints its pid.

Where the limits come from:

- **-1.5 and -4 points.** Without the three pieces the start lies 6 points under the finished run at once **[r]**. Two healthy runs with different seeds lie up to 2.7 apart (seed 43 less seed 42, three-epoch means, epochs 105 to 187) **[c]**. So -1.5 is a reason to look, not to stop.
- **Codes that can be told apart** fell from 418 to 395 in ten epochs of the trial **[m]**; the finished run stays between 402 and 435 until epoch 300 and ends at 378. Some fall is what we want: "paint yellow" and "paint red" should become one code. Under 300, look at rules without a colour first.
- All other limits lie between the trials and the dead start, which gives 0% named, 6% right in another recolouring and 100% with the places silenced **[g]**.

## What each outcome means

| outcome | meaning | next |
|---|---|---|
| stopped because naming died | the repair holds for 15 epochs, not for the full learning rate | the same start with price 0, which also passed the short trial **[r]** |
| 3, 3b, 10 pass; 6 at 92 or more | the colour has left the codes | second seed |
| 3, 3b, 10 pass; 6 under 85 at epoch 200, or between 75 and 92 at the end, and mark 1 no better | the place works, but the codes still carry colours they learned in the first 100 epochs | no second seed. A run from nothing with pieces 1 to 3 and price 0, longer than 12 epochs, is the next trial |
| 3, 3b, 10 pass, whatever 6 says, and mark 1 at 47 or more, or two or more colours better on the same grids with an interval above 0 | having the place helps the rules it was made for | second seed, then the score |
| 3, 3b, 10 pass; mark 1 under 39 and no difference on the same grids | a cleaner way to write, no better solving | keep it for the reading of programs, stop looking for score there |
| mark 2 under 75 | the place or the harder reading costs the other rules. One unlucky seed can do this, the limit is 2.6 points under the finished run | compare on the same grids before believing it |
| score under 64 | harm | stop this line |
| score 64 to 70.5, or one seed only | nothing can be said about the score | |
| mark 7 at 12 or fewer and mark 8 under 10 | no road to operations that tasks share, whatever the rest says | practise parts with many partners, with the colour beside them |

I expect that naming holds, mark 6 ends between 75 and 92, mark 1 between 32 and 45, and marks 7 and 8 stay where they are **[g]**.

## What to expect of the score

- NEO is 6.6 points behind the model without a codebook **[r]**. Evaluation tasks with a new colour hold 2.5 of them [0.6, 4.6] **[r]**. I counted again with one seed of each, 5.75 points apart: there are 107 such tasks, NEO right in 63.6% of them and the other model in 72.4%, which is 2.4 of the 5.75 points [0.6, 4.3] **[c]**. That is the most a perfect colour place could bring.
- The place works only for these. Where the pair's input already shows the colour it names it in 18% of the pairs (26 rules) **[m]**. Two new colours are both named in 47% **[m]**.
- In the trial, rules asked in the ordinary colouring were not measurably better. The colour moved from the code to the place at no cost, and that is all.
- Two runs that both score 67.50 have an interval of 3 points on either side **[c]**. Even the full 2.5 points would stay under the limit of 3 set for a claim. So the score cannot make this run a success, only harm can be seen.
- What the run is good for: whether a code can mean one operation without its colour, which is the aim behind it. That is marks 3, 3b, 6 and 10.

## Install and start

I installed and started nothing. `/tmp` may be cleared at a restart, so the last lines copy what is needed later to a lasting place.

Once:

```
F=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/final
rsync -a --exclude __pycache__ $F/tree/ /data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_argument_centred/
cd /home/minjun_dev/toy-NEO
git apply $F/launcher/mdlarc_neo_program_run.patch
cp $F/launcher/mdlarc_neo_argument_centred.patch scripts/arc/external/
mkdir -p docs/reports/2026-12-25-colour-argument/centred
cp -r $F/DESIGN.md $F/marks $F/checks docs/reports/2026-12-25-colour-argument/centred/
```

The patch changes `mdlarc_neo_program_run.sh` and adds `mdlarc_neo_go_on.sh`. It applies to the repository as it was at 23:45 KST. The first tree and the dead run's folder stay as they are.

Start, `<GPU>` 0 to 3:

```
cd /home/minjun_dev/toy-NEO
SOURCE=mdlARC_neo_argument_centred ARGUMENT=colour ARGUMENT_CARRY=1 ARGUMENT_CENTRE=1 \
ARGUMENT_START=/data/minjun_dev/toy-NEO/runs_mdlarc/neo-on-arc-rearc-s42-d384-e330/pretrain/tiny.epoch100.pt \
bash scripts/arc/external/mdlarc_neo_program_run.sh neo_on_arc_rearc_colour_carried_centred_from100_s42 <GPU> rearc codes
```

The name says what is on: `colour_carried`, `centred` (pieces 1 to 3), `from100`. The launcher refuses a name that says less or more than the switches.

Three minutes later:

```
grep "ARGUMENT_START\|^Argument\|Error" /data/minjun_dev/toy-NEO/runs_mdlarc/neo_on_arc_rearc_colour_carried_centred_from100_s42.log
```

It has to say, among other things: both data files are the same; `the seed is the same`; `goes on after 100 epochs and 12000 updates`; `has 0.98 of a state's length`; `at first none=1.00` at all six places. In the trials place 6 stood at .84 to .86 after the first epoch and at .72 after the second **[r]**. Whole answers fall by 4.7 points in the first epoch and are back after four; that is no fault.

The looks, by themselves, beside the training on the same card (at most 2.3 GiB, 1 to 3 minutes each):

```
cd /home/minjun_dev/toy-NEO/docs/reports/2026-12-25-colour-argument/centred/marks
nohup ./watch.sh neo_on_arc_rearc_colour_carried_centred_from100_s42 <GPU> > out/watch.log 2>&1 &
```

By hand: `python3 log.py <run>` (the log beside the finished run's, a second), `GPU=<GPU> CHECKPOINT=tiny.rolling.pt ./run.sh <run> look.py`, `GPU=<GPU> CHECKPOINT=tiny.epoch150.pt ./run.sh <run> marks.py`, then

```
PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python
$PY -B report.py neo_on_arc_rearc_colour_carried_centred_from100_s42 150
```

At the end: `marks.py`, `look.py`, `whole.py` and `parts.py` without `CHECKPOINT` (`parts.py` again until it says done), then `report.py <run>` without an epoch for all marks with verdicts.

If the training stops, it goes on from its newest checkpoint, at most ten epochs back:

```
bash scripts/arc/external/mdlarc_neo_go_on.sh neo_on_arc_rearc_colour_carried_centred_from100_s42 <GPU>
```

**Second seed**, only if the first is past epoch 200 without a stop and mark 6 is at 85 or more there. `neo_on_arc_rearc_s43` has its checkpoint of epoch 100 and is its comparison:

```
SOURCE=mdlARC_neo_argument_centred ARGUMENT=colour ARGUMENT_CARRY=1 ARGUMENT_CENTRE=1 \
ARGUMENT_START=/data/minjun_dev/toy-NEO/runs_mdlarc/neo-on-arc-rearc-s43-d384-e330/pretrain/tiny.epoch100.pt \
bash scripts/arc/external/mdlarc_neo_program_run.sh neo_on_arc_rearc_colour_carried_centred_from100_s43 <GPU> rearc codes 512 32 1 330 0 "" "" 43
```

## Time, memory, disk

- **Time.** 230 epochs. The finished run took 5.98 hours for the same ones **[c]**; the place costs 2 to 3% more **[r]**; evaluation 15 minutes. About 6.4 hours with the card alone. Beside other jobs the trials took 1.2 to 2.4 times as long **[r]**.
- **When.** The log of the repository plans card 0 for this run. Its training `neo_on_arc_rearc_all6_s43` was at epoch 155 of 330 at 23:44 and takes 85 to 130 seconds an epoch, so it ends between about 04:00 and 06:30 KST **[g]**. Two paused programs of somebody else keep 33 GiB there; that leaves 62.7 GiB, so a small job of more than 5 GiB beside it would make the launcher refuse.
- **Memory.** 36.5 GiB at most in the trials at full size **[c]**, 39.2 in the finished run **[c]**. The launcher asks for 57 GiB because the evaluation with 80 views needs more than the training **[r]**.
- **Disk.** 0.3 GB for two copies of the tree and 0.15 GB for each of seven checkpoints **[c]**: about 1.4 GB. `/data` has 55 GB free.

## Tests on the final tree

| test | result **[m]** |
|---|---|
| both new switches off, against the tree in use: 4 settings, CPU, full precision | 1,476 outputs and gradients, none different; the data and the random numbers are the same |
| both on, against the tree of the trials: the real network from epoch 100, two epochs cut to 3 updates each | every weight, every optimizer entry and all losses the same to the last digit |
| the start against the finished run simply resumed | 124 weights and 108 optimizer entries the same, new ones at zero; learning rate the same at every half epoch until 330; questions and answers of 24 sequences the same, only the demonstrations renamed |
| stopped after epoch 101 and resumed | the same to the last digit as not stopped |
| training check of the repository, extended, 12 settings on a card | all pass. One stopped at first on a limit of mine that was too tight for the card's fast multiplication; I mended the test, not the tree |
| launcher: 19 names | 7 accepted, 12 refused, as wanted |
| whole path with a small network through the launcher | trained, begun from epoch 2, a start with another seed refused, killed, gone on by the new script, evaluated. The script refuses a run that is alive or finished |
| the patch of the tree | applied to the tree in use it gives the final tree, file for file |
| the ordinary evaluation at full size with the trial's network | 20 of 24 training tasks solved (10 of 12 that paint a new colour, 10 of 12 without a colour), chosen because the marks had them right on 13 or more of 16 new grids; 4 views, 1.8 GiB |
| marks on the trials and the dead run | `look.py` gives 98 to 99% named for the two healthy trials and 0% for the dead run and the dead start; it repeats the trials' own value of mark 6 (75.3) and of the codes told apart (395). `watch.sh` did one round on the second trial. `report.py` and `log.py` work from a copied folder |

## Failures

- Twelve checks failed at once because I had pointed them at the wrong test file; nothing had run, I repeated them.
- One look (the finished run at its end) failed on a setting left over from the line before in my own script; repeated.
- One of my commands hung on an empty input and was stopped after two minutes.
- Two copies of the whole-path test ran into each other in one folder; I stopped both and ran it once alone.
- `/tmp` paths stand in the trial checkpoints' records, so those can be measured but not resumed with the final tree.

## Not checked

- More than 15 epochs of the repaired place at full size, and a second seed of the whole training. That is what the run is for.
- A start at full size through the launcher. Tried were the launcher with a small network and the full-size network without the launcher.
- The ARC score with this place, and memory of the evaluation with 80 views; I take it to be that of the finished run.
- Marks 7 and 8 on a trial with all 400 tasks. On 40 tasks both scripts run through with the new place (1 minute); their values say nothing at that size.
- The comparison in which demonstrations and question are recoloured alike. The critic judged fifteen epochs of it enough and six hours not worth it; I agree. The launcher knows it (`..._colour_recoloured_centred_from100_s42`, `ARGUMENT_WHOLE=1`).
- Whether `watch.sh` slows the training; measured was only that a look takes 69 to 113 seconds beside another training.

## Files

All in `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/final`:

- `tree`, the final tree; `launcher`, both patches and both scripts as they will be
- `marks`, everything above that measures; earlier results lie in its `out`
- `checks`, the tests; `logs`, what they said; `work`, the scripts that made the tree
