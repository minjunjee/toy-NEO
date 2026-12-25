# The chosen repair under attack: START at epoch 100 plus CENTRE

25 December 2026, 22:06 to 22:47 KST. **[m]** measured by me, **[c]** counted, **[r]** read, **[g]** guessed. Brackets are 95% intervals over tasks.
Training tasks and new grids of them only; one seed. Paths without `/` in front are under `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/judge`.

## Verdict

**Start the long run as chosen.** I found no fault that speaks against it. The switches do what they say, a resumed run repeats the uninterrupted one to the last digit, and the named colour is the painted one and is what the executor paints with.
Three statements around the trial have to be corrected (faults 1 to 3), and one limit for the long run would give a false alarm (fault 4).

**One example** [m]. Task 00d62c1b fills holes with yellow. Where yellow is called 3 all five demonstrations name 3 at place 6; where it is called 7 they name 7; where it is called 4 they name 4. Across the 49 tasks I could test this way, I exchanged the named colour by hand for one the question does not show: the answer was then painted in that colour in 90% of the cases.

## 1. Do the switches do what they say? Yes

My own test (`resume.py`, `compare.py`): the real build and training function, full width, the real checkpoint of epoch 100, on the CPU in full precision so that nothing is left to chance. Epochs 101 and 102 were cut to 3 updates of 4 sequences each.

| question | result [m] |
|---|---|
| optimizer state after START against the control simply resumed | 108 tensors, every entry the same (averages, step count, step size, weight decay). The four new tensors: averages 0, step count 12000, step size 0.00072 |
| weights and buffers | 124 the same; new: ask, key, none, lean, usual |
| learning rate, every half epoch from 100 to 330 | the same. It stays at full size until epoch 264 and then falls to 0 |
| random state before the first batch | the same |
| order of the data | 24 of 24 sequences: same task, same question and answer token for token; only the demonstrations are renamed |
| the begun run resumed from its own epoch 101 | all six losses of epoch 102 equal to the last digit; afterwards 129 weights and buffers (the running mean among them) and all optimizer entries equal |
| patched launcher, in a sandbox copy | reaches the first batch: epoch 101 of 330, batch 48000, 480 batches, step size 0.004. Its settings differ from the control's in the name only |
| 16-bit cast of the evaluation | 229 of 231 pairs keep all six colours; 100 against 101 of 168 questions right |

Not tested by me: the compiled network on the GPU in this test (the other part's check does that with a small network), and a whole evaluation with CENTRE.

## 2. Does it name the right colour? Yes, but one easy kind of right

My own lists (`tasks.py`), from the raw tasks and not from the hand-written solutions: every changed cell gets one and the same colour in all pairs. 56 tasks where no input shows that colour, 19 where some input does. Each pair in two random renamings of all ten colours [m].

| 56 tasks, colour new | epoch 115 | second draw, 108 | START alone, 105 |
|---|---|---|---|
| names the painted colour (another task's pair: 10.6, 10.8) | 99.6% [99.1, 100] | 99.6% | 0% |
| names it and nothing else | 96.6% | 95.8% | 0% |
| names the background | 0.4% | 0.4% | 0% |
| names the colour painted over | 0.6% | 0.4% | 0% |
| renamed otherwise, the same number again (a constant, or a name for the task) | 0 of 360 | 0 of 360 | - |
| only the painted cells changed to a colour d: names d | 100% of 227 | 99.6% of 227 | - |

What the executor does with it, 449 questions of these 56 tasks [m]:

| right, % | trial, 105 | trial, 115 | second draw, 108 | START alone, 105 | without the place, 100 / 150 |
|---|---|---|---|---|---|
| one renaming for all | 53.9 | 56.6 | 58.1 | 12.5 | 54.8 / 55.0 |
| demonstrations in another renaming | 52.8 | **57.9** [48, 67] | **55.7** | 8.7 | **5.6 / 6.2** [4, 9] |
| the same, places silenced by hand | 4.0 | 5.6 | 4.0 | 8.7 | - |
| the same, colours not translated | 5.6 | 4.9 | 5.3 | 8.7 | - |
| named colour exchanged by hand for d: painted in d, of those right before | 94.7 | 90.4 | 92.4 | 0 | - |
| ordinary colouring, places silenced: still right, of those right before | 59.3 | **25.7** | 39.8 | 100 | - |

So it is not the background, not a constant and not a name for the task. The last line shows the colour leaving the codes: without the named colour fewer and fewer answers survive.

## 3. Faults

**Fault 1. "Names the right colour in 97%" holds for one kind of rule.** Over the 106 rules whose hand-written solution names one colour, split by the pair itself [m] (`seen_in_input.py`):

| | the pair's input does not show the colour (82 tasks, 630 pairs) | it shows it (26 tasks, 192 pairs) |
|---|---|---|
| names it, epoch 115 | 99.5% | 16.1% [5, 30] |
| names nothing | 0.5% | 77.6% |

- *Why it matters.* The place has learned "the colour the answer shows and the input does not". That is a simple thing to see. A mean over all rules hides it, and rules like "extend the green line" are not helped.
- *Said already?* TRIALS.md notes at its end that less is named there (78.3% over all 106 rules). That mean hides that it is nearly all or nearly nothing.
- *What softens it.* The silent rules mostly do without: questions whose pairs mostly name nothing are right in 28.9% in one renaming and 26.3% in another [m]. Their colour can be read off the question.
- *Repair.* No change of the training. Report the two groups apart, and call the mark "names the colour that is new in the answer".

**Fault 2. There is no gain yet in answers; the table picks a kind window.** TRIALS.md compares the last three epochs (27.85 against 27.66). Over all epochs from 105 to 115 the trial is 0.05 points *below* the run without the place (11 epochs), the second draw 0.26 below (4), price 0 0.24 below (4) [c].
- *Fair?* Yes in the log: same questions, same epoch, and the trial has the harder demonstrations. On new grids the tasks and grids are the same 6,400, but the epoch is not: 38.3% at 115 stands between 33.9% at 100 and 39.6% at 150. The "+2.6" rests on a straight line between those two; if the control rises faster at first, it is too large.
- *Why it matters.* What is shown is a colour moved from the codes to its place at no cost, not a better score.
- *Repair.* Say so. Epoch 150 of the long run gives the first exact comparison on new grids.

**Fault 3. The codes have not let go of the colour.** Only the painted cells changed: 66% of the six code numbers stay at epoch 105, 74% [70, 77] at 115, 67% in the second draw at 108 [m]; the trials' own measure has 75.3% with copies counted as one, and DESIGN.md asks for 92. Beginning at epoch 100 inherits codes that had learned colours.
- *Why it matters.* One code = one operation is the aim, and "paint yellow" and "paint red" still differ in one or two codes of six.
- *Repair.* Watch it at 150 and 200; it rises. If it stands still under 85 at epoch 200, the next trial should be the run from nothing, not another start from the finished one [g].

**Fault 4. The limit "whole answers under 26.4% at epoch 110" would stop a good run.** It is 1.0 point under the control in one epoch. The second draw, which passed everything, was 1.29 under it at epoch 106 and 1.03 over it one epoch later [c].
- *Repair.* Take the mean of three epochs, and look when it is more than 1.5 points under the control's. The dead arm is 6 points under, so nothing is missed. Only from epoch 105 on: right after the start the mean of three is -2.1 in a healthy run (`epochs.py`).

**Fault 5. After a crash the launcher cannot go on.** It refuses because the folder exists [r]. Deleting the folder and starting again would begin at epoch 100 once more.
- *Repair.* By hand: in `mdl_work/<run>` add `"checkpoint": "<its tiny.rolling.pt>"` to the spec, export everything in `specs/neo/<run>.environment.json` (ARGUMENT_START included, or it refuses), and call `launch_run.py` with that spec. At most ten epochs are lost. The kind of resume is tested (section 1), this exact path of the launcher is not.

**Fault 6. CENTRE's second piece is called "not shown to be needed"; there is a reason to keep it.** With the mean of the ten colours taken off, the ten keys add up to zero before they are brought to length 1. So they cannot all come to point the same way, which is how the first run closed its way back (cosine 0.99 to 1.00 between them [r]). In all six checkpoints I looked at, their mean cosine is -0.11 [m].
- *Repair.* Keep it, and correct the sentence.

## 4. Could it vanish later, as in the first run?

Not in the same way, as far as I can see. It cannot be excluded for 215 more epochs.

| place 6, 112 pairs, colour new [m] | 105 | 110 | 115 | second draw 105 / 108 |
|---|---|---|---|---|
| pairs in which the right colour is ahead of none | 100% | 100% | 100% | 100 / 100% |
| cosine of what is asked to the right colour, to none | .74, -.30 | .72, -.44 | .70, -.36 | .74, -.14 / .76, -.18 |
| what naming saves the answer, in prices of one place (median of 56 tasks) | 61 | 66 | 70 | 78 / 75 |

In the first run the named colour was a constant and saved nothing. Here it saves about 70 times its price, because the code cannot say the colour in the question's naming.
The places at risk are 1 to 5. There the price meets a smaller use, and rules with two colours need them: in the 16 tasks that paint two new colours 46% of the pairs name both, over all 62 rules with two or more colours 18.5% [r].
The first run died within two epochs, under a full learning rate. That rate lasts until epoch 264 here, so looks are needed until then.

**Looks, cheapest first** (limits are guesses, taken from the trials):

| when | what | alive | look into it if |
|---|---|---|---|
| every epoch, log | `none=` at place 6, `same_colour=` at place 6 | .69, .70 | none above .85 or same_colour under .55 in two epochs running |
| every epoch from 105, log | whole answers, mean of three epochs, less the control's | -0.6 to +0.2 | under -1.5 |
| every 10 epochs, `./look.sh <run> tiny.rolling.pt <GPU>` (2 minutes, under 1 GiB) | names the painted colour, 56 tasks | 99.6% | under 90% |
| the same | demonstrations in another renaming, colour new | 58% | under 45% |
| the same | places silenced, still right | 59% at 105, 26% at 115 | rising again: the colour goes back into the codes |
| epoch 150 and 200 | `marks.py`: codes that stay; codes that can be told apart | 75%; 395 | under 75%; under 300 |

`look.sh` is tried on the dead run: 0% named, 2.0% in another renaming [m]. Look at 110, 120 and 130 at least, not first at 150.

## 5. Is another control needed? Not for six hours

The control in question: the same start, the whole sequence renamed, nothing carried (ARGUMENT_WHOLE=1).

- *For "the colour has left the code"* the trial answers by itself (silencing, exchanging, another renaming), and START alone shows that renaming without a named colour only destroys these rules (12.5% right instead of 55%).
- *For "carrying is what does it"* the control would be needed. My guess is that it names nothing within a few epochs, since its codes already hold the colour and naming costs. Fifteen epochs answer that: 23 minutes of a free card [c] plus the marks.
- *For the score* it would only separate the extra renaming from the colour place, and only matters if the score rises.
- **Better use of six hours: the second seed.** `neo_on_arc_rearc_s43` has a checkpoint at epoch 100 (at 150 too since 22:36) and goes on by itself, so START works there with its own exact control. DESIGN.md asks for two seeds before any claim about the score.

## 6. Simpler repairs that are not ruled out

| | state | worth a trial? |
|---|---|---|
| the running mean alone (CENTRE without its pieces 2 and 3) | names right after two epochs, but 85% of all programs name something [r]; nobody ran it longer | no: saves two lines and loses the guard of fault 6 |
| let the place ask from the code's own centred vectors, no new mean | not tried by anybody | no, unless the tree is rewritten anyway |
| from nothing, CENTRE without a price, longer than 12 epochs | above chance for the first time at epoch 12 (55 against 42) [r], not refuted | **yes, later**: the only one that begins with codes that never learned colours (fault 3) |
| START at 50 | works, three epochs | only if fault 3 does not heal |
| price 0 | passes | no: names more that is wrong |

START alone, price 0 without CENTRE, drawing, and "none" barred are ruled out by the trials; I agree with that reading.

## Failures and what I did not check

- GPU 3 was not free: a training of 58 GiB had begun there. I worked on the CPU and ran one measuring job at a time (under 1 GiB) on GPU 2 when it had no other. No large trial was run, so nothing here is new training.
- The first start of `resume.py` failed on a missing data path (repaired). I stopped six of my own slow CPU jobs, four of them because the card gave the same numbers faster. For the epoch 115 checkpoint both exist and agree (58.8 and 59.0% right).
- In my CPU test an update had 4 sequences, not 64, and attention was a plain one. So it proves the bookkeeping, not the speed or the compiled kernels.
- Not checked: ARC score, a second seed, more than 15 epochs, sharing of codes between tasks, rules with two or more colours by my own code, a real start on a card through the launcher.
- Nothing of mine runs any more. Nothing was written to `/data` or the repository.

## Files

`resume.py`, `compare.py` (start and resume), `launch/sandbox.sh`, `launch/dry.py` (launcher), `tasks.py`, `name_gpu.py`, `seen_in_input.py`, `stand.py` (right colours), `margin.py` (how firmly), `cast.py`, `epochs.py` (log against log), `look.sh` (for the long run), results in `logs/`.
