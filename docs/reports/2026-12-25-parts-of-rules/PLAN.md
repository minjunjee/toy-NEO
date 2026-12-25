# Plan: halves of real rules, practised apart, with the chosen cells written down

25 December 2026, 10:50 KST. Replaces `DESIGN.md` and answers both attacks (section 8). Nothing has been started.
Every number is **measured** (a network was run), **counted** (programs, grids or tokens, or simple arithmetic on them), **read** (a report or log) or **guessed**. `P` = `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/plan` holds all code, data and logs. One file of 0.7 GB that only the making of the lists needs was deleted for space; `make_parts.py` writes it again in five minutes.

## In short

**The idea.** NEO writes a rule as six code numbers. So far those six numbers name one whole rule, so another rule can hardly use a piece of them. Here a rule is cut into two steps. Step 1 only decides **which cells** the rule is about and writes them down: chosen cells keep their colour, all others are "empty". Step 2 sees the picture and those cells and **does something** with them. Each half is practised alone, next to many different other halves. Then we ask for two halves that never stood together.

**One example** (question 940 of our test, part of each grid; 0 black, 3 green, 5 grey, a dot is "empty"). "Cells that stand alone in their colour" comes from ARC tasks `3618c87e` and `d89b689b`. "Draw a green frame around what was chosen" comes from `b27ca6d3`. No training question joins them.

```
 picture          step 1 writes     step 2 writes
 0 5 5 5 5 0      . . . . . .       0 5 5 5 5 0
 0 5 5 5 5 0      . . . . . .       0 3 3 3 5 0
 0 5 0 5 5 0      . . 0 . . .       0 3 0 3 5 0
 0 5 5 5 5 0      . . . . . .       0 3 3 3 5 0

 what shows step 1: another picture, only marked      what shows step 2: another rule that ends the same way
 7 9 4     . 9 4                                      5 5 1 8 8     . . 1 . .     5 3 1 3 8
 7 7 7     . . .                                      5 5 1 8 8     . . 1 . .     5 3 1 3 8
 7 3 7     . 3 .                                      5 5 1 5 8     . . 1 . .     5 3 1 3 8
```

**What it costs.** About 5.7 hours a run on a card of its own, about 74 GiB [counted from the finished run's log]. An answer needs two runs: this one, and the same rules asked in one go. The score will probably fall by 1 to 3 points [guessed].

**What it can show.** Where halves of real rules, practised apart, become programs that work beside partners never met, and where not: choices or acts, short or long halves, few or many partners. And whether writing the chosen cells down is the reason.

**What it cannot show.** That the model *found* the pieces: we cut them, from hand-written solutions. That codes are the reason: in a 20-minute trial a model without codes did as well, 48 against 46 of 250 [measured]; that needs a third run. That ARC's own tasks share more pieces: the base setting is too weak for it. Nor a better score.

**State.** Code, data, launcher and tests are ready. Not tested: a full-size batch on a real card. I would start the two-step run on the next free card and the control beside it or directly after.

## 1. Exact changes

New tree `mdlARC_neo_parts` = the installed `mdlARC_neo_bank` + `P/mdlarc_neo_parts.patch` + one table of 142 MB. Everything is behind switches. With them off the tree is the old one, number for number (section 3).

| file in `src` | what changes | changed lines |
|---|---|---|
| `common.py` | switches `MDLARC_NEO_PARTS` (off, list, told) and `MDLARC_NEO_PARTS_SHARE`; the token "empty" (14); a weight for each added sequence; two grids side by side in one pair | 74 |
| `tinytransformer.py` | the network is built with 14 tokens and then widened to 15, so all other weights start as in the finished run; weighted loss for the answer, the look-ahead heads and the early exits | 32 |
| `parts_practice.py` | new: draws the questions | 162 |
| `two_grids.py` | new: from the earlier patch that lets a step read a second grid | 102 |
| `build.py`, `train.py` | load the table once, record it in the checkpoint, refuse to resume under another setting | 29 |
| five others | positions and masks for the second grid | 34 |

**What a batch holds.** The finished run's 32 ordinary sequences and 12 single-operation questions, token for token the same. Added at the end:

| run | added questions | shown | asked |
|---|---|---|---|
| **two steps** (`list`) | 24, a third each | *choice*: 1 to 3 pictures with their marked cells | the marked cells of a new picture |
| | | *act*: 1 to 3 times picture, marked cells, answer, each after another choice | the answer to a new picture and its marked cells |
| | | *between*: one picture and answer of an unrelated rule, with its marked cells | the marked cells, given picture and answer |
| **in one go** (`told`) | 18, half each | three pairs of the rule itself | picture to answer |
| | | two pictures with the choice's marks and two triples of the act, the same kind of help as the two-step run gets | picture to answer |

- No question of the first run asks for two steps. Joining is only done by running one step after the other.
- Every question can be answered: all other halves that explain what is shown give the same answer on the asked picture. For *between*, no other marking before the same act gives that answer.
- **Weight.** The added questions make up 14% of the answers' loss, whatever their length. Ordinary tasks go from 81.5 to 70%, the single operations from 18.5 to 16% [counted]. The design would have pushed the ordinary tasks to 62%.

**What is told and must be said with every result:** where a rule is cut, which cells were chosen, and that the shown pairs of one question share a step. All from hand-written programs of the 400 training tasks. Not told: names or numbers of halves, or which codes to use.

## 2. Start commands (none was run)

```
E=/data/minjun_dev/toy-NEO/arc/external
P=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/plan
$P/install.sh $E/mdlARC_neo_parts                 # 290 MB; copies, patches, compares with the tested source
cd /home/minjun_dev/toy-NEO
patch scripts/arc/external/mdlarc_neo_program_run.sh < $P/launcher.patch
cp $P/mdlarc_neo_parts.patch scripts/arc/external/

# 1. two steps
PROGRAM_READ=all SPLICED=0.33 SPLICED_PLACE=off BANK=12 SOURCE=mdlARC_neo_parts PARTS=list TWO_GRIDS=24 PARTS_SHARE=0.14 \
  bash scripts/arc/external/mdlarc_neo_program_run.sh neo_on_arc_base_spliced_off_bank_choice_then_act_all6_s42 <GPU> base codes
# 2. control: the same rules in one go, told the same
PROGRAM_READ=all SPLICED=0.33 SPLICED_PLACE=off BANK=12 SOURCE=mdlARC_neo_parts PARTS=told TWO_GRIDS=18 PARTS_SHARE=0.14 \
  bash scripts/arc/external/mdlarc_neo_program_run.sh neo_on_arc_base_spliced_off_bank_choice_and_act_told_all6_s42 <GPU> base codes
# 3. later: two steps without a codebook
PROGRAM_READ=all SPLICED=0.33 SPLICED_PLACE=off BANK=12 SOURCE=mdlARC_neo_parts PARTS=list TWO_GRIDS=24 PARTS_SHARE=0.14 \
  bash scripts/arc/external/mdlarc_neo_program_run.sh neo_on_arc_base_spliced_off_bank_choice_then_act_all6_vectors_s42 <GPU> base vectors
```

The launcher asks for 75 GiB free and refuses a wrong name, switch or tree.

**In the first two epochs look at** the peak memory (expected about 75 GiB of 95) and the time (about 59 s an epoch on a card of its own). If memory passes 90 GiB, stop it and use `TWO_GRIDS=16` (control: 12).

**Measure** (also at epoch 100, with `tiny.epoch100.pt`). About 8 to 12 minutes a group, so about an hour for all six on a shared card [counted from smaller runs], under 5.5 GiB. Groups can be named one by one behind `700 250`:

```
CUDA_VISIBLE_DEVICES=<UUID> RUN=<run> SRC=$E/mdlARC_neo_parts/src $E/venv_mdl211/bin/python -B $P/measure_parts.py <checkpoint> <out.json>
bash scripts/arc/lists/run.sh <run> <GPU> measure_operations.py          # row 17
```

**Order and cards** [read at 10:34]. Card 3 becomes free first: its run is at epoch 300 of 330 and then needs about 15 minutes for the evaluation, so about 11:15. With one card, two steps first. Whether another planned run is more urgent is the main session's decision.

| cost | |
|---|---|
| tokens a batch | 51,215 → 69,985 (two steps), 70,142 (one go): +37%, equal between the two runs [counted, 40 batches] |
| time | 41 to 43 s an epoch in the finished run [read] → about 59 s; 5.4 h + 0.3 h evaluation [counted] |
| memory | 54 GiB [read] → about 74 GiB [counted]; the card cannot be shared |
| disk | 0.3 GB for the tree; /data has 62 GB free [read] |

## 3. Tests

| tested | result |
|---|---|
| switches off, against the installed tree: loader, one training step, gradients, evaluation prompts, decoding | identical, 3,579 tensors [measured] |
| switches on: the 1,760 old sequences of 40 batches | token for token the same; the new ones stand behind them [measured] |
| starting weights | the same, except the five tables that got one row [measured] |
| loss computed by hand, 86 : 14 | 3.262629 against 3.262628; the control equal to all printed digits [measured] |
| added questions at weight 0 | all four losses equal the installed tree's to 6 digits [measured] |
| evaluation decoding with the fifteenth token, finished run's weights, 48 prompts, no answers read | 48 of 48 the same answers as with fourteen [measured] |
| 6,000 questions drawn for each run | nothing kept back, marks only "empty" or the picture's own colour, 0.2 ms a question [counted] |
| install script and launcher | installs exactly the tested source; 8 dry cases right; the patch still fits today's repository [measured] |
| measuring tool | runs on finished models, 2.2 GiB [measured] |

**The project's own training check** (tiny model, stop and resume): passed for the control and for the run without a codebook. **For two steps it failed once and passed twice.** In the failure the fourth batch after resuming differed by 1.6% (1.372 against 1.394, allowed 0.5%). The first two were identical. Repeats of the same command also differ, so I think it is rounding on the card [guessed]. A resumed run of this kind should be noted as such.

**A fault that was there before me:** this check stops in its own comparison when all six codes are read at once and spliced sequences are on. The installed tree stops at the same line. I covered the setting in two halves.

**Not tested:** a full-size batch's memory and speed, the whole evaluation of a model with fifteen tokens, resuming at full size, `measure_operations.py` on such a model.

## 4. The halves and the test questions

All [counted], from the 380 training tasks outside the 20 that the outside plan keeps back.

| | choices | acts |
|---|---|---|
| different halves of at most 8 lines | 277 | 117 |
| different up to a turn or an exchange of colours | 252 | 103 |
| practised | 245 (224 up to turn and colour) | 100 (88) |
| kept out: new to the model | 24 (20) | 17 (15) |
| questions for each over the run | about 2,000 | about 5,100, and as many again in *between* |

- For comparison: the finished run gave each of its 22 kinds about 30,700 questions, 15 and 6 times as many. The design's "1,800 for each of 379" counted every colour and direction as an operation of its own.
- Halves are drawn, and kept back, by class. "Fill with red" and "fill with blue" count as one.
- **Joinings:** 29,403 usable, 2,232 kept back, 6,521 practised. 832 more give the demonstrations of one of 14 evaluation tasks and are never asked. Only demonstrations were compared, no answers.
- **Partners:** 30 classes of acts have 2 partner choices, 29 have 8, 29 have all (middle value 215). They get equal numbers of questions. For choices this is not varied, because a choice question never shows its partner.
- Eight choices that look only at the size of the grid are left out. So are 201,032 answers (15%) that depend on the order in which a set is walked.

**Test:** 4,200 questions, 700 in each of six groups, on 2,434 pictures never trained on.

| group | joinings | best possible: choice / act, where settled by what is shown | settled for both |
|---|---|---|---|
| practised | 134 | 99 / 99% | 483 |
| **never met**, act with all partners | 96 | 97 / 99% | 531 |
| never met, act with 8 partners | 106 | 98 / 99% | 489 |
| never met, act with 2 partners | 105 | 97 / 99% | 539 |
| new act, none that only paints | 133 | 97 / 100% | 517 |
| new choice, none whose marks a practised choice also gives | 115 | 99 / 98% | 590 |

"Best possible" is a reader that knows every half. Three pairs are always shown. Joinings that equal a whole training task or a practised single operation are left out (77 of 960 looked at). So are questions where a practised joining gives the same four pairs.

**Today** the finished run gets at most 3 of 250 when the halves are shown apart, and 2 to 6 of 150 from a rule's own pairs [measured; never met and new act]. It has no token for "empty", so the first number only says that we start from nothing.

**The trial's two-step model on the same test** gets 21 of 250 choices, 25 of 250 acts and 5 of 250 both in a row, group never met [measured]. It had practised 40 + 40 halves and got 44 and 52% on those. So practice on some halves hardly carries over to others, and this test is much wider than the trial's.

## 5. The new measurement: a fair comparison from a rule's own pairs

One attack could not say whether two steps read a rule's own pairs as well as one go, because only the two steps had been allowed to try several readings. The two forms in one go now had the same chance: read all three pairs or one of them, run each reading on the shown pairs, keep the one that reproduces most. 250 questions each [measured: two steps by the attack, the other two by me]:

| right of 250 | two steps | one go | one go, trained with the marks (the control) |
|---|---|---|---|
| pairing never met | 46 | 54 | 46 |
| new act | 25 | 35 | 31 |
| never met, only where all three shown pairs came out right | 15 of 19 | 21 of 32 | 20 of 25 |

- One go minus two steps: never met +3.2 points [−2.4, 8.8]; new act +4.0 [0.8, 7.7].
- **Two steps win only when other rules show the halves:** 51 against 29 of 250 for the control [measured by the attack]. From own pairs, which is all an ARC task gives, they do not.
- They solve different questions: 70 of 250 are right by one or the other. Asking one model both ways, and keeping what reproduces the shown pairs, is the natural next step.

## 6. Marks, fixed before the start

Whole answer right, one view, no vote, 700 questions a row (row 5: 250), 95% intervals over joinings. Rows 1 to 3 count only questions settled by what is shown. "Trial" is the 20-minute trial with 40 + 40 halves, not filtered this way. The marks are my choice, set below the best possible and above the trial. Between pass and fail means undecided.

| | trial | pass | fail |
|---|---|---|---|
| **The halves alone** | | | |
| 1. choice, three pairs shown | 110 of 250 | 70% | 45% |
| 2. act on the true marks, three triples shown | 131 of 250 | 75% | 50% |
| 2b. what stands between, where only one marking is possible | 34 to 45%, unfiltered | 65% | 40% |
| **Never met** | | | |
| 3. both steps in a row, shown by other rules, act with all partners | 51 of 250 | **50%** | 25% |
| 5. from the rule's own pairs, the reading kept that reproduces most; report also how often it is right when all three pairs came out | 46 of 250 | **40%** | 20% |
| **One new thing** | | | |
| 8. new act that does more than paint, true marks | 1 of 121 | 30% | 10% |
| 9. new choice; report how often a practised choice's marks come instead | 4 of 89 (28 of 89) | 20% | 8% |
| 10. known act beside a new choice, true marks | 106 of 250, row 2: 131 | within 8 points of row 2 | over 20 below |
| 11. whole rule from its own pairs, new act | 25 of 250 | 15% | 5% |
| **Codes** | | | |
| 13. one fixed program of a half works on 80% of other tasks' grids; report also how many different programs its pairs write | 8 of 38 choices, 9 of 40 acts; 7 to 8 different ones in 8 readings | 60% of halves | 30% |
| **What causes it** | | | |
| 19. row 3, two steps minus the control | +8.8 points [2.8, 15.5] | +10 or more, interval above 0 | interval includes 0 |
| 20. rows 3 and 13, codes minus no codebook | 46 against 48 of 250; 17 against 18 of 78 halves | interval above 0 | otherwise the codes get no credit |
| **Must not be lost** (today 82.5 / 100% and 56.12 points) | | | |
| 17. the 22 single operations / colour exchanges | | 75 / 95% | 65 / 90% |
| 18. score on the 400 evaluation tasks | | 52.2 or more | under 52.2 |

**Checks without a mark:** row 4 (never met against practised), row 6 (a wrong choice or act must give another answer), row 7 (marks from own pairs beside a new act; trial 357 of 750 against 334 practised). They show that the machine works, not that anything was learned.

**Dropped:** row 12, "act and colour never together". Every training task is shown in every colour.

**ARC's own tasks, rows 14 to 16:** reported here, decided only in the best setting. A list does **not** count if its marks are the changed cells or everything that is not ground, or if no second task uses its first step. Practised and kept-out halves are counted apart. Today [read]:

| | base setting | best setting |
|---|---|---|
| tasks written as lists of shared programs | 6, one seed, whole pictures only | not measured |
| tasks from two parts shared with other rules, by what the parts do | 0 to 5 in five models | **41** of 400 = 10.2% [7.5, 13.2]; 32 of them are "kind of act + colour" |

A later run in the best setting passes at 56 tasks and fails at 41 or fewer.

**What I expect** [guessed]: rows 1 and 2 near 60 and 70, row 3 near 40, row 9 fails, row 18 near 54.

**Look at epoch 100.** The design asked for 45 to 55% there. The finished run, which passed in the end, had only 42 to 57% at that point. So stop only if something is broken:
- the loss is not finite, or fewer than 100 codes are used evenly at epoch 10 (the finished runs had 395 to 408 [read]);
- colour exchanges are under 50% (the finished run had 89%);
- choice alone under 25% or act alone under 30%, or no better than with the wrong half shown.

## 7. What each outcome would mean

| outcome | meaning | then |
|---|---|---|
| 1, 2, 3 pass, 19 passes | halves of real rules can be joined freely when the chosen cells are written down | the third run, without a codebook, before any claim about codes; then the best setting |
| 1, 2, 3 pass, 19 fails | the data does it, the written step is not needed | keep the simpler one-go form |
| 1, 2 pass, 3 fails | errors in the marks spoil the second step | practise the act also on the model's own marks |
| 3 passes, 5 fails (**most likely** [guessed]) | halves join, but a rule cannot be read from its own pairs | ask both ways in one model; search among practised halves for a pair that reproduces the examples |
| 1 or 2 fails | halves are too big to be one step. Look at the result by number of lines | cut finer, at most 4 lines |
| only 8 or 9 fails | known halves are a closed list | more different halves, not more partners |
| 3 is as good with 2 partners as with all | many partners are not the pressure | drop the joinings; ask the halves of real programs alone |
| 3 passes, 13 fails | the halves work, but each has many programs | the lack is in how codes are chosen, not in the data |
| 20: no codebook does as well | nothing here is due to the codes | the next question is what makes a code worth sharing, not more of this data |
| 18 under 52.2 | too much was added | halve the share |

**Allowed sentence after a pass:** "Halves of rules that we cut and practised can be run one after the other beside partners they never met." **Not allowed:** that the model found the parts, that codes caused it, or that ARC tasks now share parts.

## 8. The faults of the attacks

### On meaning

| fault | changed? | |
|---|---|---|
| The codes are not needed: no codebook does as well | **yes** | third run without a codebook, row 20. Until then no sentence credits codes. It comes third because it does not help to decide between two steps and one go |
| A task's whole rule can hide in the first step ("mark what changes", then "paint red"; 59 tasks fit) | **yes** | such lists do not count in rows 14 to 16. In our own questions the marks are the changed cells in 7 to 23% and everything not ground in 0 to 14% [counted] |
| "Never met" is nearly the product of two steps | **partly** | true by construction, so row 4 has no mark any more. The attack wanted none for rows 3 and 6 either: done for 6, not for 3. Row 3 shows whether errors add up, and the control is compared on it |
| For 71% of kept-back questions a practised joining gives the same picture, marks and act | **partly** | questions where it gives the same *four pairs* are dropped. For a single picture this cannot be avoided: two choices often mark the same cells |
| "New act" is mostly painting (72 of 73 right) | **yes** | no kept-out act only paints; painting is also reported apart in the other groups |
| What ARC tasks share is small (3 lines against 18.5) | **no** | a fact about ARC, not a fault of the run. It is why no claim about ARC's own tasks is made |
| New halves have practised twins | **yes** | drawn by class. A new choice must be tellable from every other choice, and in its questions no practised choice may mark the same cells |
| Joinings kept back by name | **yes** | kept back by class: 2,232 |
| Row 12 is untrue | **yes** | dropped |
| Count practised halves apart, keep some shared ones out | **yes, weakly** | 6 classes of shared choices and 1 of shared acts are kept out. Only 10 and 2 could have been. 17 and 3 ARC tasks hang on them, too few for a firm result |
| Row 13 should ask what tasks *write* | **yes** | both are reported |
| Act and colour share one name | **no** | not touched by this run. Separate codes for act and colour are another study (section 20 of the design report). Here it stays a limit |
| 46 against 17 is unfair | **yes** | the control is told the same |
| The reported gap from own pairs mostly goes away where no other half fits | **yes** | measured again with equal chances (section 5): small, in favour of one go |
| A new choice is answered with a practised one's marks | **yes** | reported in row 9 |
| Some halves are nearly whole rules (33 acts, 24 choices) | **partly** | the 8 choices that look only at the size of the grid are out. The others stay, because with other partners they are real halves. Results are given by number of lines |
| "You found your own cuts again" | **yes** | the allowed sentence says so |

### On the run

| fault | changed? | |
|---|---|---|
| The stop check would kill a healthy run | **yes** | only breakage stops it |
| The control is unfair | **yes** | the control now gets the marks and is told which pairs show what. The untold form is dropped |
| Ordinary tasks do not keep their weight; dividing the loss does nothing | **yes, not fully** | the weight now sits on each added token: ordinary 70% instead of 62%. Keeping 82% would cut the single operations to 6.5%, and they are what worked |
| Practice for each half is overstated | **yes** | counted like for like in section 4. Fewer halves would mean more practice each, but a new choice needs many different ones |
| Only 11 of 22 kinds reach 75% when read fresh; "choose some objects" has 35% | **yes** | marks for the halves alone lowered from 75 / 80 to 70 / 75, with three pairs shown |
| A perfect reader reaches only 79 / 88% | **yes** | always three pairs, only settled questions: best possible 97 to 99% |
| 2b sits at the ceiling (77%) | **yes** | asked only where one marking is possible (859 of 2,100 never-met pairs) |
| Partners are fewer than stated (54, not 93) | **yes** | counted after all rules: 215 for acts "with all", because the full library is used |
| Few or many partners cannot be tested for choices | **yes** | varied for acts only |
| Row 4 cannot fail, row 7 is empty | **yes** | checks without a mark; row 7 uses marks written from own pairs |
| The 20 tasks are not "never in any question" | **yes** | now called "never cut": their whole rules are in the ordinary batches |
| Kept-back joinings equal whole tasks or practised operations | **yes** | left out. Not checked for turned or recoloured versions of a task |
| Sharing of codes comes from showing marks, not from two steps | **yes** | the control is shown them too, so row 19 no longer mixes the two. Equal code numbers are not a mark |
| How many shown pairs come out right tells when to trust the answer | **yes** | reported in row 5 |
| Expected loss of 1 to 3 points | **accepted** | I guess the same. A gate at 52.2, no promise |
| Time holds only on a card of its own | **yes** | stated; the launcher asks for 75 GiB |
| Many ARC demonstrations are larger than 150 cells | **no** | larger pictures would cost ordinary tokens. Report rows 14 to 16 for tasks with small and large demonstrations apart |
| Row 13's "today" is old | **yes** | 76% (328 of 430) |
| The tie from own pairs may flatter two steps (named by the attack itself) | **yes** | section 5: it did |

## 9. Open points

- **Before the start:** nobody has seen this batch on a real card. The first two epochs are the test.
- **Not written:** the tool for ARC's own tasks as lists with marked cells (rows 14 to 16). For row 13 there is a draft, `parts/attack_meaning/meaning.py`, which must be moved to the new table. Neither delays the start.
- **One seed.** A pass needs a second seed before it is a finding.
- **Can a new choice ever be read?** Twenty classes test it. After the trial I expect a fail.
- **Never touched here:** several new colours at once, where NEO loses most; 116 of 400 tasks that do not come apart this way; separate codes for act and colour.
- **One code for a step instead of six** was as good in the small world [read]. It is the first thing to try if row 13 fails.
- **A later version without hand-written solutions:** `DESIGN.md` section 13 still holds. The model's own marks would replace ours, kept only when both steps then reproduce the pairs.
