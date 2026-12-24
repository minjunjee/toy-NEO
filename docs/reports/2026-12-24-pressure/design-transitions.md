# A stream in which no pair returns (24 December)

Marks: [m] measured here, [r] read in the project's reports, [g] guess. "Never met" = an operation the task never had in training. "Turn" = rotation or flip, "exchange" = two colours swapped.

## Answer first

1. The stream does what its name says: it makes storing pairs useless, and the rules of the tasks get learned. In the real network, short further training on 32 tasks: new grids go from 51 to 58% with pairs that return, from 51 to 90% with fresh ones [m, one seed].
2. **It is not what decides whether a code carries on ARC.** I expected that stored answers ignore the code. My small world says so. The two finished ARC runs say the opposite: the code of a never met operation works on STORED pairs at least as well as on new grids of the same tasks (table below) [m]. That half of my idea is refuted.
3. What makes codes carry is how the operation is handed over. So the stream is a precondition, to be joined with "operations shown apart, programs side by side" (61.5% for exchanges [r]). It is not a pressure on the codes by itself.
4. The run for it is close to one the project has: `neo_on_arc_rearc_spliced_off_s42` started today (best setting, 9 h). Mine is the 4 hour version without returning pairs. Start it only for the questions the long run cannot answer (last section).

## Mechanism, one step after another

1. **Which tasks.** The 400 ARC-1 training tasks have a hand-written generator and a hand-written program (RE-ARC). 391 of them give enough grids [m]. The other 507 known tasks have none.
2. **Make the grids once.** 2,000 pairs a task. Keep a pair if the program confirms the answer, its cell count is within 25% of one of the task's own pairs, and it has the same commonest colours. Median 249 kept pairs a CPU second, about 9 CPU hours in all [m from 1,500 a task].
3. **Ask only made pairs.** 6 a task and epoch, 1,980 in 330 epochs, none twice (checked on the loader: 788,040 questions, 0 repeats) [m].
4. **Never ask an original pair of these tasks.** Original pairs are only shown, in half of the sequences; the other half shows made pairs. The official test pair is kept out of everything.
5. **Bring operations in, only here.** 53% of the made questions are changed as in the finished runs (apart 3/8, whole 3/8, alone 2/8). That is 23% of all sequences, the same as before [m]. Tasks whose pairs return get no operations.
6. **Pay for it.** The 507 other known tasks keep 69% of their sequences. The 400 evaluation tasks stay as they are.

**How much of the training:** made questions are 44% of the sequences. An epoch has 5,356 sequences instead of 5,445 and 0.91 to 0.97 of the tokens [m], so the run stays at about 4 hours.

**Where the grids come from, and what I left out**
- RE-ARC generators for the rules; the same grids and grids of other tasks for operations shown alone.
- Not RE-ARC's own files: 576 tokens a pair against 277 for ARC's pairs [m]. Matched ones have 275.
- Not random cells: in the small world the rules were not learned from them (12 to 13%), and beside returning pairs they changed nothing [m].
- Not the programs on grids of other tasks: only 50.5% of 16,000 trials change the grid at all [m], and the demonstrations do not tell what the rule does there.

**Worked example.** Task 00d62c1b: fill what a closed outline encloses with colour 4.
- Shown: two of its original pairs, as they are (10x10). Beside them one 6x6 grid of another task with colours 4 and 2 exchanged.
- Asked: a 5x6 grid that the generator just made, an outline of colour 5 around three empty cells. Right answer: those three cells are 2.
- The task's pairs write codes a1 to a6, the operation's pair writes b1 to b6. Iteration t reads a_t and b_t side by side.
- There is no stored answer to recall: this grid never came before and never comes again. No demonstration shows "fill, then exchange" either.

## Loss and tensors

Nothing new. Cross entropy on the answer after iteration 6, plus 0.3 of it after earlier iterations (not asked of joined sequences), plus the codebook loss. Codes: pairs x 6 x 32. Where a code is read: `code_place`, pairs x 7. Side by side is row [0,1,2,3,4,5,6] for every pair. First place is [0,0,1,2,3,4,5] for the task and [0,1,0,0,0,0,0] for the operation.

Code: 81 lines on a copy (`draft/stream.patch`), switches `MDLARC_NEO_STREAM=1` and `MDLARC_NEO_STREAM_KEEP=0.69`. Loader checked on CPU in both ways of handing over (`check_loader.py`, `check_loader_off.py`). No training step was run with it.

## What the model is told that it was not told before

- The hand-written generators and programs of 400 tasks, as data. The best setting already uses them; the base setting does not.
- As in the finished runs: which pairs show an operation. Not which operation, and no label on any code.

## Why not a separate skill for made grids

It could learn one. Made and original pairs can be told apart: AUC 0.92 with a size cap only, 0.81 with matched size and colours, tasks held out [m]. Three things work against it:
- The rule is the same, and in half of the questions the codes come from ORIGINAL pairs and must serve a made grid.
- The original pairs are never asked, so no stored answers grow beside the skill. In the small world 30% returning questions cut carrying from 16 and 64% to 9 and 26% (one seed) [m].
- It is measured: one original pair a task is held out. No run of the project has that yet [r].

The small world cannot show this point: its made grids come from the same source as the own pairs. It stays open until the ARC run.

## Small world

`stream.py`: 3x3 grids, 5 colours, 300 tasks, 4 own pairs each, 17 operations, three codes read one a step, 12,000 updates. Group A (31%) can get a stream, B (39%) and C (31%) never do. Share right for never met operations in group A, with one fixed code or program per operation, on questions whose plain answer is right. Two seeds, seed 0 / seed 1.

| the operation is handed over | 4 pairs return | every asked pair is new |
|---|---|---|
| its code 1 in first place | turns 2 / 1, exchanges 0 / 0 | turns **16 / 36**, exchanges **64 / 59** |
| programs side by side, the same sequences | turns 0 / 2, exchanges 2 / 8 | turns 1 / 1, exchanges **67 / 77** |
| not handed over, the demonstrations show it | not run | turns 0 / 0, exchanges 0 / 0 |

- Another operation's code gives 0 to 1% in first place. Side by side I did not ask that.
- Plain questions on new grids: 1 to 2% with returning pairs, 98 to 100% with the stream.
- With returning pairs the MET pairs work (exchanges 86 to 100%): the answer to "this pair with this operation" was stored.
- Pairs a task (seed 0, first place): 16 give 4% on new grids, 64 give 18%, 256 give 97% and carry 3 and 18%, no return gives 100% and 16 and 64%.
- Carrying comes last: at 9,000 of 12,000 updates the rules were at 91 to 96% and carrying at 0 to 1%.

**Failures, as they are**
- Names stay. The task explains 53 to 77% of the variance of the code vectors with the stream, 60 to 71% without. The operation becomes a shared code; the task's own rule stays a name.
- Only group A gains. B and C still store (own pairs 100%, new grids 5 to 13%), and the code in first place carries 1 to 3% there. Evaluation tasks are such tasks.
- With 1,307 tasks and the same number of updates the rules are not learned (14%), and nothing carries. A stream needs more questions a task than storing does.
- With ARC's random recolouring of whole sequences (seed 0): returning pairs already carry exchanges in 10 to 11%, and the stream does not get its rules learned in the same time (11%; 19% after three times the updates, with 8% of turns and 7% of exchanges carried).
- **The world exaggerates the damage of returning pairs.** Side by side they carry 2 to 8% there and 61.5% on ARC [r].

## The same question put to the real network

**Finished ARC runs, no training** (`stored.py`, 195 tasks with a generator, final checkpoints, one seed each). Own pairs = trained on. New = RE-ARC grids no larger than the task's largest own pair. Only questions whose plain answer is right, only tasks that have both sorts. The operation's pairs are read live. A never met operation is dropped where a symmetric answer makes it equal to a met one; without this rule the picture is the same.

| never met operation | stored own pairs | new grids | difference, 95% over tasks | another operation, own / new |
|---|---|---|---|---|
| side by side, exchanges (26 tasks) | 68.0 | 54.9 | -13.1 [-24.3, -0.4] | 0.7 / 0.0 |
| side by side, turns (124) | 24.2 | 14.0 | -10.2 [-14.3, -5.9] | 1.8 / 1.1 |
| first place, turns (117) | 24.0 | 14.8 | -9.2 [-13.2, -5.1] | 2.1 / 1.1 |
| first place, exchanges (24) | 8.8 | 8.6 | -0.2 [-7.5, 7.6] | 8.8 / 8.0 |

The network can fetch a stored answer and then change it as the code says. Limit: this compares pairs inside one model, not two trainings. Likely reason [g]: ARC's training shows every pair in all colourings and orientations, so a stored answer has to be recoloured and turned anyway.

**Short further training** (`real.py`, from epoch 150 of the first-place run, same 32 tasks, same mixture, 1,200 steps, one seed), asked on new grids:

| | start | pairs return | every asked pair new |
|---|---|---|---|
| plain question | 51.2 | 58.2 | **89.5** |
| never met turn, its code first (another's code) | 1.6 (0.8) | 3.6 (0.5) | **10.9** (2.6) |
| met turn | 2.3 (0.8) | 5.4 (0.5) | 12.7 (3.9) |
| never met exchange | 0.0 (0.0) | 7.6 (7.6) | 8.9 (10.1) |
| the same never met turns on the tasks' OWN pairs | 4.5 (0.6) | 16.6 (3.2) | 15.9 (1.9) |

- The stream teaches the rules within 1,200 steps; returning pairs do not.
- Never met turns carry three times as often on new grids, but on own pairs both arms are equal. So most of the gain is that the rule itself is now right [g].
- Exchanges do nothing with their code in first place, stream or not: the wrong code does as well.
- The fit agent's run with fresh pairs and 1,600 steps agrees: plain 90.8, never met turns 11.4 (3.1), exchanges 17.7 (15.2).

## How it could be cheated, and what closes it

| cheat | closed by |
|---|---|
| a separate skill for made grids | originals never asked, half of the demonstrations original, one original pair a task held out and asked at the end |
| the task's name still holds the whole rule | not closed by the stream (stream without handing over: 0%). Handing over closes it for the added operations only |
| storing where no stream flows | not closed: 507 known and 400 evaluation tasks have no generator |
| the answer to (task, operation) is stored | never met operations are kept back by task, and asked |
| the exchange is guessed from the colours, not read from the code | another operation's code must give at most 5% |
| tasks with few different small grids repeat | 24 tasks give under 24 matched pairs; they use the size cap only, or stay ordinary tasks |

## Smallest test

Done above: `stored.py` (5 minutes a run) and `real.py` (40 minutes an arm). They already say that the stream buys rules, not carrying.

## One ARC run of about 4 hours

`neo_on_arc_base_stream_spliced_off_s42`: base setting, 330 epochs, seed 42, `STREAM=1 STREAM_KEEP=0.69 SPLICED=0.53 SPLICED_PLACE=off`, 6 made pairs a task and epoch. Partner: the finished `neo_on_arc_base_spliced_off_s42` (the same kinds of sequences, 4 pairs a task). It is the run the collapse map asks for, with matched instead of only smaller pairs and with originals never asked.

**Wait first** for `neo_on_arc_rearc_spliced_off_s42` (1,000 pairs a task, each asked about 3 times, grid scaling). If its last-step reading is under 20% although its rules are learned, my run cannot rescue the codes. Then start it only to learn whether made grids teach ARC's own grids.

Marks, set now:

| question | today | pass | fail |
|---|---|---|---|
| 1. are the rules learned? new matched grids of the stream tasks | about 20 to 26 | 50% or more | under 35: too few questions a task; marks 2 and 3 then say nothing |
| 2. are ARC's own longer rules made of shared parts? last step changed by another code in place six | 3 of 36 | 20% or more, wrong code at most 5% | under 20% with mark 1 passed |
| 3. does learning rules push the shared part out? exchange in never met tasks, fixed codes | 61.5 | 47% or more, another's at most 5% | under 47% |
| 4. a separate skill? held-out original pairs against matched made grids of the same tasks | not known | at least three quarters of the made value | under half |
| 5. score | 52.5 | higher only if 3.5 points above the partner with the interval above 0, and two seeds | under 46.9: stop |

Turns are reported, not judged: four of the seven share all six codes [r].

My expectation [g]: 1 passes narrowly (1,980 questions a task; the best setting has 3,300 and reaches 69 to 71%), 3 passes, 4 lands between the marks, 2 fails, the score rises a few points.

## What refutes the idea

- **Already refuted on ARC:** that a stored answer ignores the code, my reason for expecting carrying from the stream.
- The rest falls if mark 1 passes and mark 2 stays under 20%: rules learned without stored pairs are still whole-task names, and a pressure on tasks or on new storage is needed, not one on transitions.
- It also falls if held-out originals reach less than half of the made grids: then the stream taught a skill for made grids.

## Limits

The real-network numbers are one seed a run. The side by side arm in the small world was first scored with the wrong hand-over (code 1 alone, 0%); the table has the corrected measure. The matched pools (9 CPU hours) are not made yet, only 24 samples a task.
