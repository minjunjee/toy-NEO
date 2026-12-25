# An act code and a colour beside it: design

Written before the code, 2026-12-25 07:50 KST. Every claim is marked (measured), (counted), (read) or (guessed). What the tests changed afterwards stands in the last sections.

## What changes, in one example

Task: "paint the shape yellow". Today NEO writes six codes, and one of them, say code 212, means "paint yellow"; "paint red" is another code. Now a place holds two things: a code ("paint") out of the
512 shared ones, and one of eleven choices, yellow here: the ten colours or "none". "Paint red" should then be the same code with red beside it.

Switches, both off by default: `MDLARC_NEO_ARGUMENT=colour`, `MDLARC_NEO_ARGUMENT_CARRY=<share>`. A third one, `MDLARC_NEO_ARGUMENT_PRICE`, is the small price of naming a colour.

## What I looked up first

- Input and output do NOT share colours: a colour's input embedding and its row in the output head have cosine 0.13 to 0.17, two different colours -0.03 to -0.05 (measured, 4 finished networks).
- The raw input embedding of a cell's colour is added again at the entry of EVERY layer with a learnt scale of 0.8 to 3.9 (measured). So in every looped layer a yellow cell carries the yellow input
  embedding. That is "the network's own symbol for yellow", and it is what the colour choice uses.
- Two colours' input embeddings have cosine 0.20 to 0.24, at most 0.29 (measured): easy to tell apart.
- The colour tables of the training views, base setting, epochs 7 and 150, 10,890 sequences, 31,017 demonstration pairs (counted): every table is one to one over the ten colours. Black IS renamed, in
  84.0% of the sequences. In 31 sequences (0.3%) the answer holds a colour that neither the demonstrations nor the question's input shows; the table leaves such a colour alone.
- How many colours a pair needs (counted, 20,497 pairs whose input and output have one size, colours the changed cells had before or get): 2 in 41.5%, 3 in 26.7%, 4 in 12.3%, 5 in 8.3%, 6 in 4.6%,
  more than 6 in 5.2%. Colours written alone: at most 6 in 97.7%. So six places with one colour each are enough for most pairs, not for all.

## Decisions

### 1. The choice out of eleven
The end state (at length 1 a dimension, as for the codes) goes through one matrix a place to a vector of 32 numbers, the question. Each colour's input embedding goes through ONE matrix, the same for all
ten, to a vector of 32 numbers, its key; "none" has a learnt key. All at length 1. The choice is the key with the largest cosine.
- One matrix for all colours, not a row a colour: what is learnt for "paint yellow" is then learnt for red, as far as the embeddings allow it.
- Forward the choice is hard (exactly one of eleven), so evaluation does what training did. Backward the gradient is that of the softmax over 5 x cosine (straight through).
- Why 5: a cosine is bounded, so with 5 the best choice reaches a probability of about 0.96 and the ten others keep some gradient; a wrong habit can be left again. With a free or large scale the
  softmax can shut (guessed; 5 and 10 are compared in the small run).
- No random draw. In the small world both forms (softmax then hard; drawn) found their colour in all 126 colour rules (read), and without a draw training and evaluation read alike.

### 2. How iteration t reads both
Today iteration t reads the vector code_t x write matrix, brought to length 1 a dimension. Now it reads (code_t x write matrix + the chosen colour's input embedding at length 1 a dimension), the sum
brought to length 1 a dimension. "None" adds nothing, so the vector is then exactly today's.
- Both parts start at the same size (the first has size 1.02 a dimension, measured), so neither drowns the other.
- One vector, not a second one to look up: the lookup of the executor has one key a demonstration; a second would touch the attention kernels and the decoding cache. The small world added as well.
- The embedding is the network's own weight, not a copy, and gets gradient from here too.
- Outside the loop the learnt blank stands as before, without a colour.

### 3. Losses
- The codebook's losses and the moving of unused codes stay as they are: the codes are chosen as before, they only have less to say.
- The choice of a colour has no loss of its own but the answer's, which reaches it straight through. Nobody tells it a right colour.
- Naming a colour costs 0.001 x (mean over the six places of the probability of naming one); "none" costs nothing. Why at all: a place that needs no colour ("flip") could name any colour, which the
  executor learns to ignore; the answer is right but two flips then have different programs. Why so little: a painted colour that is not known costs a sequence around 0.1 or more of the answers' loss
  (guessed from the share of painted cells), a hundred times the largest possible price. It is added to the codebook loss of the pair, so the ordinary, the added and the practice sequences each pay
  in the part of the loss they already have, and the number `code_loss` contains it.
- What stops "always a colour": the price. What stops "never": the bounded scale, which leaves the ten colours gradient, and with carrying the fact that nothing else can tell the colour.

### 4. The pressure: carrying a program between two recolourings
The question stays in the view the schedule gives it, token for token. Of a share of the sequences only the DEMONSTRATIONS are renamed once more, by a table drawn for this sequence.
Example: in the question's view the task paints yellow (4). The table sends 4 to 2 and 0 to 7. The programmer sees demonstrations that paint red (2) on orange (7) and picks 2. The executor must get 4: the
share a place gives colour c of the question's view is the share it gave table[c]. "None" stays "none". The codes are handed over as they are. So a code that means "paint red" is wrong for the
question, whose painted colour is not known from the code; only the choice is translated.
- Why not rename the question: the ordinary sequences, their targets and the normalisation of the loss stay those of today.
- All ten colours take part, black too, as in the network's own views. Only a colour that the answer alone shows (0.3% of the sequences) keeps its name, since nobody can pick what is not shown.
- The table is drawn from a seed of its own (task, pair asked, visit), so nothing else that is drawn changes.
- All demonstrations of a sequence get the SAME table. The programmer reads each pair alone and cannot notice; two pairs' choices can then be compared as they are.
- Added and practice sequences are treated the same, each with its own table.
- The share: 1. With less, the codes may keep naming colours for the sequences that are not carried, and half a pressure is what the small run has to justify, not what I assume. For the network nothing
  about evaluation is new: a programmer cannot see whether its view is also the question's.
- Turns and flips are the same on both sides. So a direction may still be hidden in the code. That is not solved here.

### 5. Several demonstrations
As today: every pair writes its own program, and in iteration t the executor looks up among the t-th vectors of ALL pairs side by side. Each pair keeps its own six codes and its own six colours; no vote.
Vectors that agree weigh together, a pair that does not show a colour can say "none" or name what it sees.

### 6. Evaluation
Demonstrations and question stand in the same view, there is no table, and nothing is told that was not told before. To be stated in any report: the network now HAS an alphabet of ten colours, and training
used how a view renames them. The views were there before; that the ten numbers are the thing a view renames is new knowledge given by hand.

### 7. What does not go together
The switch needs codes, one an iteration, written at the end from the end token alone. Refused: vectors without a codebook, READ=all, WRITE=each, PAST, CROSS_TAIL above 1; carrying also needs CODE_PASSES=split. It
works together with SPLICED, SPLICED_ADD and PRACTICE: where a program is put together from two readings, a code moves together with its colour.
The switch is part of the sequence format, so a network trained with it is refused without it. Share and price are written into the checkpoint and compared when a run is resumed.

### 8. The log line of the codebook gets
`none=` the share of "none" at each place; `same_colour=` how often two demonstrations of one task pick the same, of the couples in which at least one names a colour, at each place (their view is the same, so this is
the agreement after renaming); `colours=` how many different colours a program names, on average.

---
Everything above was written before the code and is unchanged. Below: written after the tests, 2026-12-25 10:57 KST.

## What was built

- `mdlARC_neo_argument/`: the tree (a copy of mdlARC_neo_added). Changed: common.py, neo_program.py, tinytransformer.py, train.py, build.py; new: carried_programs.py. As a patch: `mdlarc_neo_argument.patch`.
- `launcher/mdlarc_neo_program_run.patch`: applies to the launcher as it stands in the repository now (4c72970; it changed while I worked, the patch was made again). The name holds `_colour` exactly when ARGUMENT is set.
  I added one rule: it holds `_carried` exactly when ARGUMENT_CARRY is above 0, and the control has to say ARGUMENT_CARRY=0. 12 names tried with the part that starts a run cut off.
- `checks/`: train_check.py and program_check.py (the repository's two checks, extended), argument_check.py (new), learn.py (the small world), marks.py (the marks below, for old and new networks).

## Tests

Switch off against the old tree (measured, settings base, base with practice, RE-ARC with added sequences and practice):
- 120 real batches each: every token, position and layout the same; initial weights, random state and format name the same.
- On the CPU with a deterministic attention: all 1,110 outputs and gradients (363 + 366 + 381, three batches a setting) the same to the last digit. On the GPU all outputs are the same too, the gradients are not;
  there the old tree does not repeat its own either (worst relative difference 0.04 and 0.05 against itself, 0.07 and 0.19 new against old). The CPU test was added because of that 0.19.

Switch on (measured):
- Carried exactly. A network forced to copy (place t names the t-th colour of its pair's output) hands over the same vectors to the last digit from renamed and from unrenamed demonstrations, and the answers' logits
  are the same: 182 pairs (base), 409 pairs (RE-ARC with added and short sequences). With the table left out the logits move by up to 4.
- In 320 and 706 sequences the question and all else stay the same with carrying; at half the share 156 and 361 are renamed.
- Another colour at one place, by hand: the logits move by at least 0.9. "None" everywhere gives the vectors of the tree without the switch within 5e-7.
- With the way through the codes shut, the loss still reaches the end states of all pairs, through the choice alone.
- A plain loop over single pairs works out the same colours and vectors; dense, full, split, padded and token-by-token decoding agree, compiled as well.
- Training check, tiny network, real training function: passes for base and RE-ARC, carried, uncarried, half the share with practice and added sequences, and off. Resuming ends where the uninterrupted run ends, as closely as
  without the switch; another share or price is refused.

## The small world: "do act a in colour c", colours kept back

8 acts (paint the rectangle, background, border, top row, left column, corners; mirror; upside down), the tree's own network at width 128, 1,500 steps. In no trained QUESTION is colour 9 ever painted, and each act misses two more
colours. Percent; 1,680 questions for trained combinations, 480 for kept-back act and colour, 240 for colour 9, 1,680 pairs of tasks for the codes. All measured.

| | seeds | trained | act and colour kept back | colour 9 | codes that stay when only the colour changes | right after changing only the named colour by hand |
|---|---|---|---|---|---|---|
| codes alone (today) | 1 | 99.6 | 55.6 | 0 | 6.0 | - |
| colour beside, not carried | 2 | 99.8, 99.7 | 73.1, 63.7 | 0, 0 | 67.3, 47.4 | 99.9, 94.6 |
| colour beside, carried | 4 | 99.5 to 99.8 | 93.8, 98.3, 86.9, 93.8 | 65.8, 70.8, 87.1, 83.8 | 93.3, 91.8, 93.1, 92.6 | 99.9 to 100 |
| carried in half the sequences | 1 | 99.6 | 95.8 | 48.3 | 89.3 | 99.9 |

- So the argument alone does not empty the code, carrying does. The painted colour is named in 99.8 to 100% of the demonstrations in all runs, also without carrying: "the colour is named" does not yet show that the code is clean.
- To be fair to the control: with carrying the PROGRAMMER does see colour 9 painted, in the renamed demonstrations; the executor is never asked to paint it.
- Codes of one task with the colours of the other: right in 99.9 to 100% (carried).
- Scale 10 instead of 5: two seeds, one better and one worse (colour 9: 92.5 and 58.3). No difference shown; 5 stays, for the reason given above.
- Price 0 instead of 0.001: better on colour 9 in the first four comparisons, so I fixed a rule (0 becomes the default if it wins at both of two new seeds) and ran them: 77.9 against 87.1 and 12.1 against 83.8. The price stays. What it
  does: "none" stands at 18 to 26% of the places, at 1.5 to 2.6% without it.
- The small world is easy: one colour a task, six places. It shows that the mechanism works, not that ARC's score rises.

## The two runs I would start (base setting, seed 42, one GPU each)

First copy the tree to /data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_argument (140 MB) and apply the launcher patch. I did neither.

    SOURCE=mdlARC_neo_argument ARGUMENT=colour ARGUMENT_CARRY=1 bash mdlarc_neo_program_run.sh neo_on_arc_base_colour_carried_s42 <GPU> base codes
    SOURCE=mdlARC_neo_argument ARGUMENT=colour ARGUMENT_CARRY=0 bash mdlarc_neo_program_run.sh neo_on_arc_base_colour_s42 <GPU> base codes

If only one can run: the carried one.

## Marks, fixed before training

Today's values: the finished runs neo_on_arc_base_s42 / s43. Marks 2 to 5 with `checks/marks.py`: ARC's 400 training tasks (380 whose demonstrations fit), questions on grids those runs never trained on, 95% intervals over tasks.
The limits are mine (guessed), set before any run.

| | today, s42 / s43 | reached when |
|---|---|---|
| 1. score, 400 evaluation tasks | 50.5 (mean of both; read), without a codebook 56.6 (read) | 53.5 or more, again with seed 43, and the paired interval over tasks above 0; below 48.5 it does harm; between: open |
| 2. only the named colour changed by hand, of the questions right before: the answer comes out in the new colour, all other cells as before | not possible today. Reading demonstrations in the new colour: 82.5 [73.6, 89.5], n 120, 45 tasks / 85.4 [79.2, 90.9], n 157, 52 tasks (measured). Changing the colour's CODE: 56.2 / 62.5, n 96, other questions (read) | 80 or more, a third colour at most 5 |
| 3. act codes of the task with the colours read in the new colour | not possible today | 80 or more |
| 4a. the whole pair recoloured: codes that stay | 66.5 [63.0, 69.9] / 67.6 [64.1, 70.9], n 1,465 pairs (measured) | 85 or more, and 85% of the named colours follow |
| 4b. only the painted colour changes: codes that stay | 14.6 [11.1, 18.6] / 17.4 [14.1, 21.3], n 388 pairs, 87 tasks (measured) | 70 or more |
| 5. tasks whose codes 1-4, 1-5, all six are also another task's, of 380 | 179, 122, 78 / 164, 120, 65 (counted) | all six: 100 or more, and mark 1 not harmed, since codes that say less are shared more easily |

Does the pressure separate act and colour? Yes if 4b is at least 20 points higher in the carried run than in the control and the intervals do not touch.
One seed cannot show a gain of 3 points: with 400 tasks a paired interval is about 4 points to each side (guessed from 15% of tasks answered differently).

Checks that stop a run:
- Epoch 10: loss not finite, or fewer than 100 codes used evenly (today 405 / 416). The rule in force now.
- Epoch 50: `none=` 0.98 or more at all six places (it never names a colour), or the training loss above 0.105 (today 0.070 / 0.071).
- Epoch 100: training answers wholly right below 20% (today 29.3 / 29.1%), or, with marks.py on tiny.epoch100.pt, fewer than 60% of the pairs name the painted colour. The carried run also when fewer than 50% of the codes stay in 4b
  (today at epoch 100: 37.5 / 37.7; at 50: 28.2 / 27.3; both measured). Today the codes take the colour in late (37% at epoch 100, 15% at 330), so a good value at 100 proves nothing about the end.

## What can still go wrong, and what I did not check

- No ARC run was made: score, speed, memory and compiling at full size are open. The launcher asks for the same memory as before.
- With carrying the demonstrations are met in more recolourings than the 80 scheduled ones. A better score could come from that variety alone; the control does not separate the two.
- One colour a place. 5.2% of the pairs of one size need more than six old and new colours (counted); such rules may get worse.
- A turn or a direction can still hide in the code. The views keep turns the same on both sides.
- marks.py was run on old networks and on an untrained new one; there no question was right before, so marks 2 and 3 were computed by it for no question yet. Its hand-made programs equal the network's own within 5e-7.
- Other tools that call the program and expect four things back have to take a fifth when the switch is on.

## Failures on the way

- One of my GPU processes reached 6.33 GiB, above the 6 allowed (5.7 for the network and 0.6 for the driver), for a few minutes around 08:20 KST. The limit was then lowered; later ones stayed at 5.9 or below.
- A stray `cat` held my own queue for 12 minutes; the first small run was stopped at step 500 and started again with fewer steps.
- The extended checks failed three times through mistakes in the checks, not in the tree: a name used twice; the tiny constant in the length normalisation; asking the ordinary loss to reach pairs of added sequences.
- marks.py first kept 26 and 28 questions, then 2 tasks, before its filter was right.
- program_check.py stops at "no codebook without a near tie" with 64 codes, in the untouched tree as well; it is meant for 16.
