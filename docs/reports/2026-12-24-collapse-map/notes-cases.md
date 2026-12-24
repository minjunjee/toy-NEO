# Which cases collapse (24 December, 04:05 UTC = 13:05 KST)

400 ARC training tasks, asked with grids no run has seen. Everything is measured unless marked *read* or *guess*.

## Answer
1. **Base setting: the collapse is from trained pairs to new grids, at every depth and in every domain, and with or without NEO.** Own pairs 90.0% (NEO) and 99.7% (no NEO); new grids 12.9% and 25.1%. What is short there is grids per task (about 4 pairs a task). With about 1,000 RE-ARC pairs a task (and grid scaling, which the best setting adds too) the same kinds of models give 68.6% and 80.5%.
2. **Best setting: NEO does not collapse on new grids. It has not learned some rules even on the grids it was trained on.** Grids it was trained on 69.2%, new ones 68.6%. More grids of the same tasks would not help it.
3. **Depth and size do not explain what NEO loses.** Its gap to the model without NEO changes by -0.9±1.7 points for a doubling of the program's steps, others held. Domain does: recolouring by a property is 16±8 points above the mean domain's gap.
4. **Behind the domain stands what the rule must be told in every view: which colours, which directions.** Training permutes colours and turns grids, so a rule that names colours or directions is another one in each view and must pass through the program. With nothing to tell (167 tasks) NEO equals the model without NEO, 84.4 against 85.7. With 4 or more named colours: 9.8 against 77.7.
5. The six codes are the larger part of this loss, the narrow passage itself the smaller: on the 63 rules naming 2+ colours, NEO 33.9, one free vector 62.8, no NEO 76.5. (Codebook and one code an iteration are not separated here. In the base setting six free vectors without a codebook fit 76.4% of these rules' own pairs, NEO 52.6, no NEO 99.3.)

Point 4 was found AFTER seeing the domain table (on NEO+, loop+ and the base NEO). The other runs were asked later and show the same.

## How it was asked
- One upright view, the task's own colours, no vote. Right means every token is the most likely one after the true tokens before it (what greedy decoding would write).
- `new`: 24 grids a task, made with RE-ARC's generators, checked by its programs, in no training file. `file`: 16 grids a task from RE-ARC's files, unseen by base runs, trained on by best-setting runs. All own pairs are shown.
- `own`: each own pair with the others shown. `test`: the official test pair with the demonstrations only.
- **Own pairs AND official test pairs of these 400 tasks are in every run's training files with their answers.** Both columns measure fit, not generalisation.
- Checks: the known 13.6% comes back exactly on the same 6,080 questions; four cases looked at by eye (in the first three new grids of 08ed6ac7, which gives bars the colours 1 to 4 by height, NEO+ has 6 wrong tokens; 5 are the first cell of a new colour, each time another of the four).
- Names: `+` is the best setting; "loop" is Looped mdlARC without NEO; "one vector+" is neo_once_rearc. I added loop (base), one vector+, and second seeds of NEO and loop+.

## 1. Totals, % right, tasks weighted alike [95% over tasks]
| run | own (fit) | official test (fit) | file grids | new grids |
|---|---|---|---|---|
| NEO | 90.0 [87.4, 92.4] | 90.9 | 12.6 | 12.9 [11.0, 14.7] |
| NEO, seed 43 | 90.1 | 89.7 | 12.8 | 13.3 |
| each | 92.5 | 92.2 | 12.0 | 12.5 [10.8, 14.5] |
| all6 | 92.0 | 91.6 | 16.2 | 16.6 [14.5, 18.7] |
| vectors | 94.3 | 93.7 | 18.4 | 18.9 [16.7, 21.2] |
| loop | 99.7 | 99.8 | 24.6 | 25.1 [22.5, 27.7] |
| NEO+ | 65.3 [61.4, 69.0] | 63.1 | 69.2 | 68.6 [65.3, 72.0] |
| one vector+ | 78.6 | 77.8 | 77.2 | 77.0 [73.9, 80.1] |
| loop+ | 84.0 | 83.0 | 80.5 | 80.5 [77.7, 83.1] |
| loop+, seed 43 | 84.7 | 83.4 | 80.1 | 80.2 |

With three RE-ARC pairs shown instead of the own pairs, closer to training: NEO+ 70.7, loop+ 85.8. The gap grows from 11.9 to 15.0; the picture stays.

## 2. Domain (from the DSL functions; table of classes below), new grids
| domain | tasks | NEO | each | all6 | vectors | loop | NEO+ | loop+ | gap+ | gap+ where nothing is to be told (tasks) |
|---|---|---|---|---|---|---|---|---|---|---|
| recolouring by a property | 64 | 11.8 | 12.3 | 15.4 | 18.8 | 27.1 | 54.8 | 81.9 | 27.1 | -0.8 (21) |
| answer by counting or choosing | 11 | 9.8 | 13.3 | 18.2 | 17.4 | 20.5 | 58.3 | 71.6 | 13.3 | 8.9 (7) |
| moving and copying | 48 | 13.7 | 13.1 | 17.0 | 20.2 | 26.2 | 70.7 | 83.2 | 12.4 | 0.3 (24) |
| filling and framing | 85 | 18.8 | 18.7 | 25.7 | 28.5 | 40.4 | 78.7 | 89.8 | 11.1 | 7.4 (31) |
| tiling | 23 | 16.3 | 15.0 | 16.8 | 19.7 | 20.3 | 76.3 | 85.9 | 9.6 | -0.8 (5) |
| drawing lines | 34 | 6.5 | 6.0 | 8.7 | 11.3 | 18.4 | 68.3 | 77.6 | 9.3 | -1.3 (16) |
| cropping and splitting | 63 | 13.2 | 12.2 | 17.9 | 18.7 | 19.8 | 74.5 | 82.7 | 8.1 | 0.6 (27) |
| turning and mirroring | 53 | 7.0 | 5.7 | 7.0 | 9.4 | 12.8 | 57.5 | 63.7 | 6.2 | -1.0 (24) |
| scaling | 19 | 12.3 | 12.9 | 13.8 | 14.0 | 18.6 | 73.2 | 71.9 | -1.3 | -2.4 (12) |

Fit of the base NEO is 89 to 99% in every domain but recolouring, 74.6% (loop 99.6%).

## 3. Depth and size, new grids
| steps of the program | tasks | NEO | loop | NEO+ | loop+ | | tokens of the answer | tasks | NEO | loop | NEO+ | loop+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1-7 | 81 | 14.7 | 28.5 | 74.1 | 85.9 | | 2-135 | 100 | 13.9 | 21.5 | 66.0 | 75.5 |
| 8-13 | 80 | 15.4 | 32.9 | 62.7 | 81.7 | | 138-260 | 101 | 9.5 | 21.0 | 64.9 | 82.8 |
| 14-23 | 86 | 11.6 | 25.1 | 72.9 | 83.9 | | 261-342 | 99 | 12.7 | 27.4 | 67.7 | 82.4 |
| 24-39 | 78 | 12.5 | 18.4 | 63.7 | 76.0 | | 343-623 | 100 | 15.5 | 30.5 | 75.9 | 81.5 |
| 40-157 | 75 | 10.1 | 19.9 | 69.2 | 74.4 | | size stays / changes | 262 / 138 | 14.0 / 10.8 | 29.5 / 16.6 | 68.2 / 69.4 | 81.6 / 78.5 |

## 4. What a small regression separates (points on new grids, ±95%, a row a task)
Depth, size and domain go together less than feared: depth with size r = 0.07, depth with size change -0.11, domain explains 8% of depth. Only size and size change are tied (-0.68).

| answer | depth, a doubling | size, a doubling | size changes | recolouring against the mean domain | R2 | a colour the rule names (added) | a direction bit (added) | R2 then |
|---|---|---|---|---|---|---|---|---|
| NEO | -0.4±1.4 | -3.8±2.4 | -13.2±6.6 | -1.8±5.0 | 0.10 | -4.8±1.6 | -4.6±1.7 | 0.20 |
| loop | -2.0±1.7 | -6.1±2.3 | -25.6±7.8 | +0.2±6.3 | 0.21 | +0.3±3.1 | -3.7±3.2 | 0.23 |
| NEO+ | -1.5±2.5 | +1.0±3.1 | +2.1±12.6 | -14.1±9.8 | 0.10 | -13.8±2.9 | -16.4±3.2 | 0.44 |
| loop+ | -2.4±2.3 | +0.4±2.7 | +0.1±11.5 | +1.9±7.0 | 0.13 | -1.7±3.2 | -7.6±3.9 | 0.19 |
| loop+ minus NEO+ | -0.9±1.7 | -0.5±1.8 | -2.0±7.1 | +16.0±8.4 | 0.08 | +12.1±3.5 | +8.8±3.1 | 0.37 |

- Number of own pairs is held too. Inside one task, a doubling of the answer's size costs 3.7 points (NEO), 5.4 (loop), 1.2 (NEO+), 2.2 (loop+).
- With colours and directions added, recolouring still stands 9.7±6.9 above the mean gap. They explain part of it, not all.
- Inside the same cell of domain and depth, rules naming 2+ colours have a gap 35 points wider than the rest (62 tasks).

## 5. The ten cells where NEO is worst against the model without NEO, best setting, new grids
| domain | steps | tasks | NEO+ | loop+ | gap [95%] | same with loop+ seed 43 | rules naming 2+ colours | gap without those |
|---|---|---|---|---|---|---|---|---|
| recolouring by a property | 12-27 | 22 | 47.0 | 77.3 | 30.3 [12, 48] | 23.5 | 7 | 13.9 |
| recolouring by a property | 1-11 | 31 | 55.0 | 85.1 | 30.1 [20, 41] | 28.4 | 16 | 12.2 |
| drawing lines | 12-27 | 15 | 57.5 | 76.1 | 18.6 [4, 35] | 17.8 | 3 | 12.5 |
| moving and copying | 28+ | 15 | 60.0 | 74.7 | 14.7 [4, 27] | 17.5 | 2 | 10.9 |
| filling and framing | 12-27 | 34 | 72.9 | 87.1 | 14.2 [4, 26] | 15.6 | 7 | 3.9 |
| moving and copying | 1-11 | 14 | 61.9 | 75.6 | 13.7 [-4, 34] | 12.2 | 4 | 10.0 |
| tiling | 1-11 | 16 | 80.5 | 93.5 | 13.0 [4, 24] | 10.7 | 0 | 13.0 |
| cropping and splitting | 28+ | 24 | 66.7 | 78.8 | 12.2 [2, 23] | 15.6 | 2 | 9.1 |
| recolouring by a property | 28+ | 11 | 70.1 | 82.2 | 12.1 [-1, 28] | 16.7 | 1 | 5.8 |
| answer by counting or choosing | 1-11 | 7 | 61.9 | 72.6 | 10.7 [2, 21] | 3.6 | 0 | 10.7 |

Only the two recolouring cells at the top stand above the mean gap of 11.9, the first of them just. The order of the other eight is within noise. 24 cells have at least 4 tasks; the rest are left out.

Base setting, NEO against loop (mean gap 12.2): filling and framing 1-11 (25.6) and 12-27 (21.8), recolouring 1-11 (19.1), filling 28+ (15.7), drawing 12-27 (15.3), recolouring 12-27 (15.0), moving 12-27 (14.7), scaling 12-27 (14.6, 4 tasks), moving 1-11 (13.4), cropping 1-11 (11.1).

## 6. What the rule must be told in every view
Measured by running the hand-written programs on recoloured and turned grids (`arguments.py`). A colour is named when exchanging it changes the rule. Bits: the named colours and the direction together.

| new grids | tasks | NEO | each | all6 | vectors | loop | NEO+ | one vector+ | loop+ | share of the 11.9 points |
|---|---|---|---|---|---|---|---|---|---|---|
| 0-1 bits | 167 | 18.8 | 17.1 | 22.0 | 23.4 | 26.8 | 84.4 | 85.5 | 85.7 | 0.5 |
| 1-3.5 | 148 | 11.3 | 11.2 | 16.0 | 18.2 | 22.1 | 69.9 | 76.4 | 79.1 | 3.4 |
| 3.5-7 | 50 | 4.8 | 6.7 | 8.9 | 14.2 | 27.9 | 46.8 | 67.5 | 73.8 | 3.4 |
| 7-10 | 19 | 2.0 | 1.8 | 2.6 | 3.3 | 18.4 | 19.3 | 48.9 | 64.3 | } 4.6 |
| 10+ | 16 | 3.4 | 7.8 | 5.2 | 12.0 | 32.8 | 18.5 | 58.3 | 79.7 | } |

| colours the rule names | tasks | NEO | loop | NEO+ | one vector+ | loop+ | own pairs (fit): NEO | each | all6 | vectors | loop |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 231 | 15.6 | 23.2 | 76.7 | 79.8 | 82.0 | 97.8 | 98.0 | 98.1 | 98.1 | 99.9 |
| 1 | 106 | 12.2 | 27.4 | 71.6 | 79.5 | 79.7 | 95.3 | 94.2 | 94.9 | 96.7 | 99.6 |
| 2 | 40 | 4.8 | 24.7 | 42.7 | 63.0 | 73.3 | 69.3 | 88.2 | 80.7 | 89.6 | 99.4 |
| 3 | 12 | 4.5 | 34.7 | 26.7 | 69.1 | 86.1 | 32.9 | 54.2 | 48.1 | 59.6 | 100.0 |
| 4+ | 11 | 1.1 | 33.0 | 9.8 | 54.9 | 77.7 | 13.2 | 19.5 | 24.5 | 47.0 | 98.2 |

- So "fitting works" does not hold for NEO on these rules: the base NEO fits 97.1% of the pairs of the other 337 tasks and 52.6% of the pairs of the 63 tasks that name 2+ colours. Its loss of fit against loop is 9.6 points, 7.4 of them from these 63.
- In the answer's tokens (NEO+ against loop+): wrong at the first cell of a colour the input does not have, 27.8% against 6.1%; at other changed cells 1.3 against 1.2; at shape tokens 0.3 against 0.3. In 57% of NEO+'s errors at such a first cell it writes ANOTHER of this answer's own new colours: it often knows the colours, not which goes where.
- This place is the first error in 26% of NEO+'s wrong answers, so it is not the only one.
- NEO+ at most 10% and loop+ at least 50%, 19 tasks: 08ed6ac7 1f0c79e5 272f95fa 54d9e175 6773b310 6e02f1e3 7447852a 75b8110e 8d5021e8 913fb3ed 941d9a10 95990924 a9f96cdd aedd82e4 bbc9ae5d c0f76784 d06dbe63 d364b489 d90796e8.

*Guess:* the six codes spend their bits on the task's name (12 to 13 bits a program, *read* in ../../primitive/CONTEXT.md); four colours alone need 12.3 bits more. This fits the table but was not tested by changing the channel.

## 7. What is short, then
- Base: grids per task, for all models. Not depth. (*Read:* the older run with 4/16/64 examples a task, research log line 717, says the same.)
- Best: neither grids nor depth. Rules that name 2+ colours are 63 of 400 tasks, yet the model without NEO learns them from the same data, so what is short is first the way colours and directions pass to the executor.
- *Guess:* small "colour table" and "direction" arguments beside the code would reach most of the gap. The 9.7 points left for recolouring and the 7.4 for filling with nothing to tell need another reason.

## 8. Limits
- One seed of NEO+. The spread of a task's gap is 26.5 points between NEO+ and loop+, 11.2 between two seeds of loop+.
- One view without vote is not the evaluation score. Evaluation tasks were not touched: they have no hand-written programs.
- Steps are lines of RE-ARC's verifiers, which are longer than the rule needs. Depth as a person sees it may differ.
- The domain rule is automatic. On 24 tasks not used to make it I agreed with 20 by my own reading. Rules were fixed before any answer was read.
- Three tasks (9edfc990 b1948b0a e26a3af2) leave no free colour to exchange; their named colours are read from the program.
- Showing all own pairs is longer than most best-setting training contexts; see the check under table 1.

## Domain classes (domains.py)
One domain a task: the class with the largest sum over the program's distinct functions of log(400 / tasks using it), less the further from the result. The last three classes only choose; they name no domain. Then: "recolouring by a property" if the size stays, "answer by counting or choosing" if not. Left out as habits: a grid glued to an empty canvas, a turn that the last step undoes.

| class | tasks with it as domain | programs using it | functions |
|---|---|---|---|
| turning and mirroring | 53 | 104 | rot90 rot180 rot270 hmirror vmirror dmirror cmirror |
| scaling | 19 | 24 | upscale hupscale vupscale downscale |
| tiling | 23 | 32 | hconcat vconcat hperiod vperiod |
| cropping and splitting | 63 | 105 | crop subgrid trim compress tophalf bottomhalf lefthalf righthalf hsplit vsplit |
| moving and copying | 48 | 128 | shift move gravitate occurrences |
| drawing lines | 34 | 89 | connect shoot vfrontier hfrontier |
| filling and framing | 85 | 142 | box inbox outbox backdrop delta corners underfill underpaint neighbors dneighbors ineighbors |
| recolouring by a property | 64 | 104 | recolor replace switch |
| touching and position | - | 39 | adjacent bordering manhattan hmatching vmatching position |
| counting and comparing | - | 261 | size colorcount numcolors greater maximum minimum valmax valmin argmax argmin mostcommon leastcommon leastcolor order |
| object selection | - | 292 | objects partition fgpartition frontiers colorfilter sizefilter extract sfilter mfilter |

## Files and commands (all in this folder)
`rows.json` a row a task: domain, steps, sizes, named colours, turns, and [right, asked] for every run and kind. `cells.json` all cells. `tables.txt` every table (also fit by cell, all runs, program classes used at all). `colours.txt` errors by place. `answers/` every predicted token.

    P=/home/minjun_dev/toy-NEO/.venv/bin/python
    $P -B domains.py                      # tasks.json, domains.txt
    $P -B grids.py                        # grids.json, 2 minutes, 8 processes
    ./run.sh 2 neo_on_arc_base_s42 --check   # the known 13.6%
    ./run.sh 2 <run>                      # 5 to 7 minutes, 3.6 GiB, GPU 1 or 2, looks for 25 GiB free first
    ./run.sh 2 neo_on_arc_rearc_s42 --as-trained ; ./run.sh 2 loop_rearc_s42 --as-trained
    $P -B arguments.py                    # arguments.json, 15 seconds
    $P -B analyse.py ; $P -B colours.py > colours.txt ; $P -B analyse.py > tables.txt
    $P -B look.py neo_on_arc_rearc_s42 08ed6ac7 new 0     # one case by eye
Runs: neo_on_arc_base_s42, _s43, _each_s42, _all6_s42, _vectors_s42, neo_on_arc_rearc_s42, neo_once_rearc, loop_base_s42 (loopL-d384-exit-mid6-e330), loop_rearc_s42 (loopR-d384-exit-mid6-rearc-e330-b16), loop_rearc_s43.
